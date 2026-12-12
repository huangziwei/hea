//! The Python-facing factor object.
//!
//! `CholFactor` is `cholmod_factor` plus the two workspaces CHOLMOD keeps
//! beside it — `Common`'s `Iwork`/`Flag`/`Xwork` and `cholmod_solve2`'s `Y`.
//! Holding them on the object is not a convenience: `gmm` calls `factorize`
//! 742 times and `solve` 1486 times per GLMM fit against one symbolic
//! analysis, and rebuilding either workspace per call costs 1.06-1.18x every
//! time (see [`super::ws::Work`]). CHOLMOD keeps one `Common` across the whole
//! sequence for the same reason.
//!
//! `refactorize` takes only the values array, so the caller never rebuilds the
//! CSC pattern; `merPredD.update_xwts_and_decomp` rebuilds `M` on every
//! deviance evaluation with the same pattern and new numbers.

use std::borrow::Cow;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyValueError, PyZeroDivisionError};
use pyo3::prelude::*;

use super::amd::IntWidth;
use super::numeric::{self, Factor, Params};
use super::solve::{self, SolveWork, Sys};
use super::spinv;
use super::super_numeric::{self, SuperFactor, SuperWork};
use super::super_solve::{self, SuperSolveWork};
use super::super_symbolic;
use super::symbolic::{self, Method, Ordering, Sparse};
use super::ws::{self, Work};

fn parse_sys(s: &str) -> PyResult<Sys> {
    Ok(match s {
        "A" => Sys::A,
        "LDLt" => Sys::LDLt,
        "LD" => Sys::LD,
        "DLt" => Sys::DLt,
        "L" => Sys::L,
        "Lt" => Sys::Lt,
        "D" => Sys::D,
        "P" => Sys::P,
        "Pt" => Sys::Pt,
        other => {
            return Err(PyValueError::new_err(format!(
                "system must be one of 'A', 'LDLt', 'LD', 'DLt', 'L', 'Lt', \
                 'D', 'P', 'Pt', not {other:?}"
            )));
        }
    })
}

/// The `ordering=` argument every entry point in this crate takes.
///
/// `"best"` is `Common->nmethods == 0`, CHOLMOD's own default: try each of
/// [`symbolic::DEFAULT_METHODS`] and keep the one with the smallest nnz(L).
/// The other two pin a single method, which is what `sksparse`'s
/// `ordering_method=` does and what a parity test against a specific ordering
/// needs.
pub(super) fn parse_method(s: &str) -> PyResult<Method> {
    Ok(match s {
        "best" => Method::Default,
        "amd" => Method::Pinned(Ordering::Amd),
        "natural" => Method::Pinned(Ordering::Natural),
        "metis" => Method::Pinned(Ordering::Metis),
        other => {
            return Err(PyValueError::new_err(format!(
                "ordering must be 'best', 'amd', 'metis' or 'natural', not {other:?}"
            )));
        }
    })
}

pub(super) fn ordering_name(o: Ordering) -> &'static str {
    match o {
        Ordering::Amd => "amd",
        Ordering::Metis => "metis",
        Ordering::Natural => "natural",
        Ordering::Postordered => "postordered",
    }
}

/// `Common->supernodal` (`t_cholmod_defaults.c:42`).
pub(super) fn parse_supernodal(s: &str) -> PyResult<SuperMode> {
    Ok(match s {
        "auto" => SuperMode::Auto,
        "simplicial" => SuperMode::Simplicial,
        "supernodal" => SuperMode::Super,
        other => {
            return Err(PyValueError::new_err(format!(
                "supernodal must be 'auto', 'simplicial' or 'supernodal', not {other:?}"
            )));
        }
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SuperMode {
    Simplicial,
    Auto,
    Super,
}

/// `Common->supernodal_switch` (`t_cholmod_defaults.c:43`) — `CHOLMOD_AUTO`
/// takes the supernodal branch when `fl / lnz` reaches this
/// (`cholmod_analyze.c:887-891`).
const SUPERNODAL_SWITCH: f64 = 40.0;

enum Kind {
    Simplicial(Box<Simp>),
    Supernodal(Box<Super>),
}

struct Simp {
    l: Factor,
    params: Params,
    ywork: SolveWork,
}

struct Super {
    l: SuperFactor,
    cwork: SuperWork,
    ywork: SuperSolveWork,
}

fn pattern_is_contained(n: usize, ap: &[i64], ai: &[i64], bp: &[i64], bi: &[i64]) -> bool {
    for j in 0..n {
        let (mut q, qend) = (ap[j] as usize, ap[j + 1] as usize);
        for &row in &bi[bp[j] as usize..bp[j + 1] as usize] {
            while q < qend && ai[q] < row {
                q += 1;
            }
            if q == qend || ai[q] != row {
                return false;
            }
            q += 1;
        }
    }
    true
}

fn analyze_and_factorize(
    a: &Sparse,
    beta: f64,
    method: Method,
    mode: SuperMode,
    params: Params,
    r_blas: bool,
    work: &mut Work,
) -> Result<(Kind, f64), String> {
    let s = symbolic::analyze_sparse(a, method, IntWidth::I64, work).map_err(|e| e.to_string())?;

    /* supernodal analysis, if requested or if selected automatically
     * (`cholmod_analyze.c:882-902`) */
    let want_super = match mode {
        SuperMode::Simplicial => false,
        SuperMode::Super => true,
        SuperMode::Auto => s.lnz > 0.0 && (s.fl / s.lnz) >= SUPERNODAL_SWITCH,
    };

    if want_super {
        /* `permute_matrices` for the supernodal symbolic: `S` alone when `A` is
         * symmetric, and `S` with `F = A(p,:)'` when it is not
         * (`cholmod_analyze.c:894-898`). */
        let a2;
        let fpat: Option<Sparse>;
        let (ssym, fsym): (&Sparse, Option<&Sparse>) = if a.stype != 0 {
            a2 = symbolic::permute_sym(a, s.ordering, &s.perm, false, false, &mut work.all());
            fpat = None;
            (a2.as_ref().unwrap_or(a), None)
        } else if matches!(s.ordering, Ordering::Natural) {
            fpat = Some(symbolic::transpose_unsym(a, false, None));
            a2 = None;
            (a, fpat.as_ref())
        } else {
            fpat = Some(symbolic::transpose_unsym(a, false, Some(&s.perm)));
            a2 = Some(symbolic::transpose_unsym(
                fpat.as_ref().unwrap(),
                false,
                None,
            ));
            (a2.as_ref().unwrap(), fpat.as_ref())
        };
        let sym = super_symbolic::super_symbolic(
            ssym,
            fsym,
            &s.parent,
            &s.colcount,
            &super_symbolic::Relax::default(),
            work,
        )
        .map_err(|e| e.to_string())?;
        /* `a2` and `fpat` are the pattern-only `S` and `F` the supernodal
         * *symbolic* needs and nothing after it does: `super_factorize` builds
         * its own numeric pair. Rust would keep them to the end of the block,
         * so they would be live across the allocation of `L->x` — 0.4 GB
         * against 4.7 on a 3.4M-row system. */
        drop(a2);
        drop(fpat);
        /* `SuperFactor::new` consumes the analysis, so `Perm` and `ColCount`
         * move into `L` the way `Lperm = L->Perm` puts them there upstream, and
         * `parent`/`post` — the analysis's own scratch, which nothing numeric
         * reads — are freed here rather than at the end of the block. */
        let mut l = SuperFactor::new(s, sym);
        l.r_blas = r_blas;
        let mut cwork = SuperWork::new();
        super_numeric::super_factorize(a, beta, &mut l, work, &mut cwork)
            .map_err(|e| e.to_string())?;
        return Ok((
            Kind::Supernodal(Box::new(Super {
                l,
                cwork,
                ywork: SuperSolveWork::new(),
            })),
            0.0,
        ));
    }

    let mut l = Factor::from_symbolic(s);
    let fl = numeric::factorize(a, beta, &mut l, &params, work).map_err(|e| e.to_string())?;
    Ok((
        Kind::Simplicial(Box::new(Simp {
            l,
            params,
            ywork: SolveWork::new(),
        })),
        fl,
    ))
}

/// What [`CholFactor::factorize_unsym`] keeps between factorizations of one
/// fixed unsymmetric pattern: the placement of its two transposes.
#[derive(Default)]
pub(crate) struct UnsymCache {
    t: Option<symbolic::UnsymTranspose>,
}

#[pyclass(module = "hea._rs")]
pub struct CholFactor {
    ap: Vec<i64>,
    ai: Vec<i64>,
    stype: i32,
    nrow: usize,
    sorted: bool,
    kind: Kind,
    work: Work,
    fl: f64,
    method: Method,
    mode: SuperMode,
    params: Params,
    r_blas: bool,
}

impl CholFactor {
    fn build_simplicial(&mut self) -> PyResult<Option<Factor>> {
        let CholFactor {
            ap,
            ai,
            stype,
            nrow,
            sorted,
            kind,
            work,
            ..
        } = self;
        let Kind::Supernodal(k) = kind else {
            return Ok(None);
        };
        let mut f = Factor::from_supernodal(&k.l);
        /* resymbol wants tril (P A P') for a symmetric `A` — the `S` the
         * supernodal factorization was handed (`cholmod_factorize.c:275`) —
         * and `F = A(p,:)'` for `stype == 0`, where it prunes `LL' = FF'`. In
         * both cases only the pattern: `cholmod_resymbol_noperm` reads `A->p`
         * and `A->i` and never `A->x`, which is why the values are not kept
         * and this builds a `CHOLMOD_PATTERN` matrix. */
        let a = Sparse {
            nrow: *nrow,
            n: ap.len() - 1,
            p: Cow::Borrowed(ap),
            i: Cow::Borrowed(ai),
            x: Cow::Borrowed(&[]),
            numeric: false,
            stype: *stype,
            sorted: *sorted,
        };
        const PATTERN: bool = false;
        if *stype == 0 {
            /* `S = A(p,:)`, not `F`: resymbol queues the columns of its
             * argument by their smallest *row* index, so the argument is the
             * one whose rows index `L` — `nrow`-by-`ncol`, which is `F'`. */
            let fpat = symbolic::transpose_unsym(&a, PATTERN, Some(&f.perm));
            let spat = symbolic::transpose_unsym(&fpat, PATTERN, None);
            numeric::resymbol_noperm(&spat, true, &mut f, &mut work.all())
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        } else {
            let s = symbolic::permute_sym(&a, f.ordering, &f.perm, PATTERN, true, &mut work.all());
            numeric::resymbol_noperm(s.as_ref().unwrap_or(&a), true, &mut f, &mut work.all())
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        }
        Ok(Some(f))
    }

    fn selected(&mut self, py: Python<'_>) -> PyResult<(spinv::Selected, Vec<i64>)> {
        let (z, perm, _) = self.selected_with_phases(py)?;
        Ok((z, perm))
    }

    fn selected_with_phases(
        &mut self,
        _py: Python<'_>,
    ) -> PyResult<(spinv::Selected, Vec<i64>, spinv::Phases)> {
        let converted = self.build_simplicial()?;
        let params = match &self.kind {
            Kind::Simplicial(k) => k.params,
            /* `from_supernodal` produces a packed monotonic `LL'`, and the
             * defaults are what `change_factor` needs to take it to `LDL'`. */
            Kind::Supernodal(_) => Params::default(),
        };

        let mut owned;
        let l: &Factor = match (&converted, &self.kind) {
            (Some(f), _) => f,
            (None, Kind::Simplicial(k)) => &k.l,
            (None, Kind::Supernodal(_)) => unreachable!("build_simplicial converts the supernodal"),
        };
        let l = if l.is_ll {
            owned = l.clone();
            owned
                .change_factor(false, true, true, &params)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            &owned
        } else {
            l
        };

        let (z, _flops, ph) =
            spinv::selected_inverse(l).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((z, l.perm.clone(), ph))
    }
}

impl CholFactor {
    /// `cholmod_factorize_p (A, beta, NULL, 0, L)` against this factor's
    /// symbolic analysis, `A` of any `stype`; the numeric half of
    /// [`CholFactor::refactorize_from`] for callers inside the crate.
    pub(crate) fn factorize_matrix(&mut self, a: &Sparse<'_>, beta: f64) -> Result<(), String> {
        let CholFactor { kind, work, fl, .. } = self;
        match kind {
            Kind::Simplicial(k) => {
                *fl = numeric::factorize(a, beta, &mut k.l, &k.params, work)
                    .map_err(|e| e.to_string())?;
            }
            Kind::Supernodal(k) => {
                super_numeric::super_factorize(a, beta, &mut k.l, work, &mut k.cwork)
                    .map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    /// [`Self::factorize_matrix`] for an unsymmetric `A` whose pattern the
    /// caller keeps fixed between calls with the same `cache`: `S` and `F`
    /// are gathered through the cached placement, which is rebuilt when it
    /// was built for another shape, ordering or permutation.
    pub(crate) fn factorize_unsym(
        &mut self,
        a: &Sparse<'_>,
        beta: f64,
        cache: &mut UnsymCache,
    ) -> Result<(), String> {
        if a.stype != 0 {
            return self.factorize_matrix(a, beta);
        }
        let CholFactor { kind, work, fl, .. } = self;
        let (ordering, perm, n) = match kind {
            Kind::Simplicial(k) => (k.l.ordering, &k.l.perm, k.l.n),
            Kind::Supernodal(k) => (k.l.ordering, &k.l.perm, k.l.n),
        };
        if a.nrow != n {
            return Err("dimensions of A and L do not match".into());
        }
        if !cache.t.as_ref().is_some_and(|t| t.fits(a, ordering, perm)) {
            cache.t = Some(symbolic::UnsymTranspose::new(a, ordering, perm));
        }
        let t = cache.t.as_mut().expect("built above");
        t.fill(a);
        let (s, f) = t.operands(a);
        match kind {
            Kind::Simplicial(k) => {
                *fl = numeric::factorize_permuted(&s, Some(&f), beta, &mut k.l, &k.params, work)
                    .map_err(|e| e.to_string())?;
            }
            Kind::Supernodal(k) => {
                super_numeric::super_numeric(&s, Some(&f), beta, &mut k.l, work, &mut k.cwork)
                    .map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    /// `cholmod_solve (sys, L, B)` into `x`, `b` and `x` column-major
    /// `n`-by-`nrhs`.
    pub(crate) fn solve_into(
        &mut self,
        sys: Sys,
        b: &[f64],
        nrhs: usize,
        x: &mut [f64],
    ) -> Result<(), String> {
        match &mut self.kind {
            Kind::Simplicial(k) => solve::solve(sys, &k.l, b, nrhs, x, &mut k.ywork),
            Kind::Supernodal(k) => super_solve::super_solve(sys, &k.l, b, nrhs, x, &mut k.ywork),
        }
        .map_err(|e| e.to_string())
    }

    /// Matrix's `cholmod_factor_ldetA` (`cholmod-common.c`), the
    /// `M_chm_factor_ldetL2` lme4 reads: `log det(L L')` summed column by
    /// column, `2 log|d|` on a supernodal factor and `log(d*d)` on a
    /// simplicial `LL'` one (`log d` on an `LDL'`).
    pub(crate) fn ldet_a(&self) -> f64 {
        let mut ans = 0.0f64;
        match &self.kind {
            Kind::Simplicial(k) => {
                let l = &k.l;
                let ll = self.is_ll();
                for j in 0..l.n {
                    let d = l.x[l.p[j] as usize];
                    ans += (d * if ll { d } else { 1.0 }).ln();
                }
            }
            Kind::Supernodal(k) => {
                let l = &k.l;
                for t in 0..l.sym.nsuper {
                    let psx = l.sym.px[t] as usize;
                    let nrp1 = (l.sym.pi[t + 1] - l.sym.pi[t]) as usize + 1;
                    let nc = (l.sym.sup[t + 1] - l.sym.sup[t]) as usize;
                    for jj in 0..nc {
                        ans += 2.0 * l.x[psx + jj * nrp1].abs().ln();
                    }
                }
            }
        }
        ans
    }

    /// The order `n` of the factor.
    pub(crate) fn order_n(&self) -> usize {
        self.n()
    }

    /// The factor, when it is simplicial.
    pub(crate) fn simplicial(&self) -> Option<&Factor> {
        match &self.kind {
            Kind::Simplicial(k) => Some(&k.l),
            Kind::Supernodal(_) => None,
        }
    }

    /// The factor, when it is supernodal.
    pub(crate) fn supernodal(&self) -> Option<&SuperFactor> {
        match &self.kind {
            Kind::Supernodal(k) => Some(&k.l),
            Kind::Simplicial(_) => None,
        }
    }
}

#[pymethods]
impl CholFactor {
    /// `cholmod_analyze` followed by `cholmod_factorize_p`.
    ///
    /// `stype` selects the stored half the way `A->stype` does.
    ///
    /// `supernodal` is `Common->supernodal`: `"auto"` takes the supernodal
    /// branch when `fl / lnz >= 40` (`cholmod_analyze.c:887-891`), which is
    /// CHOLMOD's own default and 5-20x faster on the matrices that trip it.
    /// The supernodal factorization is `LL'` and only `LL'`, so `use_ll` is
    /// read by the simplicial path alone — pass `supernodal="simplicial"` to
    /// insist on an `LDL'`. The two forms disagree about which matrices are
    /// factorizable at all (`rowfac` fails an `LL'` on any non-positive pivot
    /// and an `LDL'` only on a zero one), so that is a real choice and not a
    /// presentational one.
    ///
    /// `r_blas` makes a supernodal factor issue its dense calls the way R's
    /// CHOLMOD does ([`SuperFactor::r_blas`]), for this factor and every
    /// refactorization and solve of it.
    #[new]
    #[pyo3(signature = (nrow, ncol, indptr, indices, data, stype, beta=0.0, ordering="best",
                        use_ll=false, supernodal="auto", r_blas=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        nrow: usize,
        ncol: usize,
        indptr: PyReadonlyArray1<'_, i64>,
        indices: PyReadonlyArray1<'_, i64>,
        data: PyReadonlyArray1<'_, f64>,
        stype: i32,
        beta: f64,
        ordering: &str,
        use_ll: bool,
        supernodal: &str,
        r_blas: bool,
    ) -> PyResult<CholFactor> {
        let indptr = indptr.as_slice()?;
        let indices = indices.as_slice()?;
        let data = data.as_slice()?;
        let method = parse_method(ordering)?;
        let mode = parse_supernodal(supernodal)?;
        let params = Params {
            final_ll: use_ll,
            ..Params::default()
        };

        py.allow_threads(|| -> Result<CholFactor, String> {
            let nz =
                ws::validate_csc_rect(nrow, ncol, indptr, indices).map_err(|e| e.to_string())?;
            if nz > data.len() {
                return Err(format!(
                    "data has length {}, expected at least indptr[ncol] = {nz}",
                    data.len()
                ));
            }
            let a = Sparse {
                nrow,
                n: ncol,
                p: Cow::Borrowed(&indptr[..ncol + 1]),
                i: Cow::Borrowed(&indices[..nz]),
                x: Cow::Borrowed(&data[..nz]),
                numeric: true,
                stype,
                sorted: ws::columns_are_sorted(ncol, indptr, indices),
            };
            let mut work = Work::new(nrow);
            let sorted = a.sorted;
            let (kind, fl) =
                analyze_and_factorize(&a, beta, method, mode, params, r_blas, &mut work)?;
            Ok(CholFactor {
                ap: indptr[..ncol + 1].to_vec(),
                ai: indices[..nz].to_vec(),
                stype,
                nrow,
                sorted,
                kind,
                work,
                fl,
                method,
                mode,
                params,
                r_blas,
            })
        })
        .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (indptr, indices, data, beta=0.0))]
    fn refactorize(
        &mut self,
        py: Python<'_>,
        indptr: PyReadonlyArray1<'_, i64>,
        indices: PyReadonlyArray1<'_, i64>,
        data: PyReadonlyArray1<'_, f64>,
        beta: f64,
    ) -> PyResult<()> {
        let (indptr, indices, data) = (indptr.as_slice()?, indices.as_slice()?, data.as_slice()?);
        let (method, mode, params, stype, r_blas) =
            (self.method, self.mode, self.params, self.stype, self.r_blas);
        let n = self.n();
        let ncol = self.ap.len() - 1;
        if indptr.len() != self.ap.len() {
            return Err(PyValueError::new_err(format!(
                "indptr has length {}, expected ncol + 1 = {}",
                indptr.len(),
                self.ap.len()
            )));
        }
        let nz = indptr[ncol] as usize;
        if nz > indices.len() || nz > data.len() {
            return Err(PyValueError::new_err(format!(
                "indptr[ncol] = {nz} is out of range for {} row indices and {} values",
                indices.len(),
                data.len()
            )));
        }
        let CholFactor {
            ap,
            ai,
            sorted,
            kind,
            work,
            fl,
            ..
        } = self;
        py.allow_threads(|| -> Result<(), String> {
            /* The pattern is usually the one already analyzed, and then this is
             * the value copy it looks like: the comparison is what lets both
             * `validate_csc` and `columns_are_sorted` — two O(nnz) sweeps — be
             * skipped, which is the whole point of holding the pattern. */
            let same = indptr == &ap[..] && indices[..nz] == ai[..];
            if !same {
                ws::validate_csc_rect(n, ncol, indptr, &indices[..nz])
                    .map_err(|e| e.to_string())?;
                *sorted = ws::columns_are_sorted(ncol, indptr, indices);
            }
            /* the matrix `cholmod_factorize (A, L, Common)` is handed: a view
             * onto the caller's three arrays, built fresh on every call and
             * kept by nobody */
            let a = Sparse {
                nrow: n,
                n: ncol,
                p: Cow::Borrowed(&indptr[..ncol + 1]),
                i: Cow::Borrowed(&indices[..nz]),
                x: Cow::Borrowed(&data[..nz]),
                numeric: true,
                stype,
                sorted: *sorted,
            };
            /* Only the supernodal analysis can fail to hold a wider `A`;
             * see `pattern_is_contained`. When it cannot, redo it — that is
             * `cholmod_analyze` + `cholmod_factorize` together, which is
             * what a caller would otherwise have to do by hand, and it is
             * bounded: a pattern can only grow up to the structural product
             * that produced it, so this fires a handful of times per fit at
             * worst and never in the steady state. */
            let reanalyze = !same
                && matches!(kind, Kind::Supernodal(_))
                && !pattern_is_contained(n, ap, ai, indptr, &indices[..nz]);
            if !same {
                ap.copy_from_slice(indptr);
                ai.clear();
                ai.extend_from_slice(&indices[..nz]);
            }
            if reanalyze {
                let (k, f) = analyze_and_factorize(&a, beta, method, mode, params, r_blas, work)?;
                *kind = k;
                *fl = f;
                return Ok(());
            }
            match kind {
                Kind::Simplicial(k) => {
                    *fl = numeric::factorize(&a, beta, &mut k.l, &k.params, work)
                        .map_err(|e| e.to_string())?;
                }
                Kind::Supernodal(k) => {
                    super_numeric::super_factorize(&a, beta, &mut k.l, work, &mut k.cwork)
                        .map_err(|e| e.to_string())?;
                }
            }
            Ok(())
        })
        .map_err(PyValueError::new_err)
    }

    /// `cholmod_factorize_p (A, beta, NULL, 0, L)` with an `A` that is not the
    /// matrix analyzed: its own `stype`, and for `stype == 0` its own column
    /// count. CHOLMOD takes the ordering and the supernodes from `L` and reads
    /// `stype` off `A` (`cholmod_factorize.c:201-250`), so the two need only
    /// agree on the pattern of what is factorized — `A` for a symmetric `A`,
    /// `A A'` for `stype == 0`. lme4's `merPredD` is the caller this serves: it
    /// analyzes the formed `LamtUt LamtUt'` with `stype` -1 once and
    /// factorizes `LamtUt` itself, `stype` 0 and `beta` 1, at every `theta`
    /// (`predModule.cpp:65`, `:158`).
    ///
    /// The analyzed pattern is kept as it was, since it is the one the
    /// symbolic factor describes.
    #[pyo3(signature = (nrow, ncol, indptr, indices, data, stype, beta=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn refactorize_from(
        &mut self,
        py: Python<'_>,
        nrow: usize,
        ncol: usize,
        indptr: PyReadonlyArray1<'_, i64>,
        indices: PyReadonlyArray1<'_, i64>,
        data: PyReadonlyArray1<'_, f64>,
        stype: i32,
        beta: f64,
    ) -> PyResult<()> {
        let (indptr, indices, data) = (indptr.as_slice()?, indices.as_slice()?, data.as_slice()?);
        let n = self.n();
        if nrow != n {
            return Err(PyValueError::new_err(format!(
                "A has {nrow} rows, expected n = {n}"
            )));
        }
        if stype != 0 && ncol != nrow {
            return Err(PyValueError::new_err(format!(
                "a symmetric A must be square, got {nrow} x {ncol}"
            )));
        }
        if indptr.len() != ncol + 1 {
            return Err(PyValueError::new_err(format!(
                "indptr has length {}, expected ncol + 1 = {}",
                indptr.len(),
                ncol + 1
            )));
        }
        py.allow_threads(|| -> Result<(), String> {
            let nz =
                ws::validate_csc_rect(nrow, ncol, indptr, indices).map_err(|e| e.to_string())?;
            if nz > data.len() {
                return Err(format!(
                    "data has length {}, expected at least indptr[ncol] = {nz}",
                    data.len()
                ));
            }
            let a = Sparse {
                nrow,
                n: ncol,
                p: Cow::Borrowed(indptr),
                i: Cow::Borrowed(&indices[..nz]),
                x: Cow::Borrowed(&data[..nz]),
                numeric: true,
                stype,
                sorted: ws::columns_are_sorted(ncol, indptr, indices),
            };
            self.factorize_matrix(&a, beta)
        })
        .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (b, nrhs=1, system="A"))]
    fn solve(
        &mut self,
        py: Python<'_>,
        b: PyReadonlyArray1<'_, f64>,
        nrhs: usize,
        system: &str,
    ) -> PyResult<Py<PyArray1<f64>>> {
        let b = b.as_slice()?;
        let sys = parse_sys(system)?;
        let n = self.n();
        if b.len() != n * nrhs {
            return Err(PyValueError::new_err(format!(
                "b has length {}, expected n*nrhs = {}",
                b.len(),
                n * nrhs
            )));
        }
        let mut x = vec![0.0f64; n * nrhs];
        let kind = &mut self.kind;
        py.allow_threads(|| match kind {
            Kind::Simplicial(k) => solve::solve(sys, &k.l, b, nrhs, &mut x, &mut k.ywork),
            Kind::Supernodal(k) => {
                super_solve::super_solve(sys, &k.l, b, nrhs, &mut x, &mut k.ywork)
            }
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(x.into_pyarray(py).unbind())
    }

    /// `cholmod_spsolve (CHOLMOD_L, L, B)` for the CSC `B` of `n` rows:
    /// `(indptr, indices, data)` of `L \ B`, exact zeros dropped. A
    /// supernodal factor raises: its solves take four columns through dense
    /// BLAS kernels, which [`solve`](Self::solve) on four-column blocks does.
    fn spsolve_l(
        &mut self,
        py: Python<'_>,
        indptr: PyReadonlyArray1<'_, i64>,
        indices: PyReadonlyArray1<'_, i64>,
        data: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<(Py<PyArray1<i64>>, Py<PyArray1<i64>>, Py<PyArray1<f64>>)> {
        let (bp, bi, bx) = (indptr.as_slice()?, indices.as_slice()?, data.as_slice()?);
        let l = match &self.kind {
            Kind::Simplicial(k) => &k.l,
            Kind::Supernodal(_) => {
                return Err(PyValueError::new_err("spsolve_l takes a simplicial factor"))
            }
        };
        let (xp, xi, xx) = py
            .allow_threads(|| solve::spsolve_l(l, bp, bi, bx))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((
            xp.into_pyarray(py).unbind(),
            xi.into_pyarray(py).unbind(),
            xx.into_pyarray(py).unbind(),
        ))
    }

    /// `L` as a packed CSC lower-triangular matrix: `(indptr, indices, data)`.
    ///
    /// `rowfac` leaves the columns unpacked — column `j` is
    /// `Li [Lp[j] .. Lp[j]+Lnz[j])`, not `Lp[j+1]` — so this compacts them,
    /// which is what `cholmod_pack_factor` does and what every consumer of a
    /// `scipy.sparse` matrix expects.
    ///
    /// A supernodal factor is converted first, and **pruned**: relaxed
    /// supernode amalgamation leaves entries that are not in `L`, and dropping
    /// them is what makes this return the same matrix whichever path ran.
    ///
    /// That is upstream's `Common->final_resymbol`, and it is a **deviation**,
    /// deliberately: CHOLMOD leaves the flag off by default, and applies it
    /// only when `cholmod_factorize_p` has just converted `L` to simplicial
    /// (`:275`). `scikit-sparse` never sets it and never resymbols — its `L()`
    /// is `change_factor` plus `cholmod_factor_to_sparse` — so it hands back the
    /// amalgamation's structural zeros and its `L` differs between the two
    /// paths. This is what that choice costs: [`CholFactor::ap`]/`ai`, because
    /// `resymbol_noperm` re-derives the pattern from `A`'s.
    fn factor_csc(
        &mut self,
        py: Python<'_>,
    ) -> PyResult<(Py<PyArray1<i64>>, Py<PyArray1<i64>>, Py<PyArray1<f64>>)> {
        let simplicial = self.build_simplicial()?;
        let l: &Factor = match (&simplicial, &self.kind) {
            (Some(f), _) => f,
            (None, Kind::Simplicial(k)) => &k.l,
            (None, Kind::Supernodal(_)) => unreachable!("build_simplicial converts the supernodal"),
        };

        let n = l.n;
        let nz: i64 = l.nz.iter().sum();
        let mut indptr = Vec::with_capacity(n + 1);
        let mut indices = Vec::with_capacity(nz as usize);
        let mut data = Vec::with_capacity(nz as usize);
        indptr.push(0i64);
        for j in 0..n {
            let p = l.p[j] as usize;
            let len = l.nz[j] as usize;
            indices.extend_from_slice(&l.i[p..p + len]);
            data.extend_from_slice(&l.x[p..p + len]);
            indptr.push(indices.len() as i64);
        }
        Ok((
            indptr.into_pyarray(py).unbind(),
            indices.into_pyarray(py).unbind(),
            data.into_pyarray(py).unbind(),
        ))
    }

    fn inv_diagonal(&mut self, py: Python<'_>) -> PyResult<Py<PyArray1<f64>>> {
        let (z, perm) = self.selected(py)?;
        let d = z.diagonal();
        /* L factors P A P', so entry i of the sweep is A's row perm[i]. */
        let mut out = vec![0.0f64; z.n];
        for i in 0..z.n {
            out[perm[i] as usize] = d[i];
        }
        Ok(out.into_pyarray(py).unbind())
    }

    fn selected_inverse_phases(&mut self, py: Python<'_>) -> PyResult<(u64, u64, u64)> {
        let (_, _, ph) = self.selected_with_phases(py)?;
        Ok((ph.scatter, ph.recurrence, ph.gather))
    }

    fn selected_inverse(
        &mut self,
        py: Python<'_>,
    ) -> PyResult<(Py<PyArray1<i64>>, Py<PyArray1<i64>>, Py<PyArray1<f64>>)> {
        let (z, perm) = self.selected(py)?;
        let n = z.n;
        let nnz = z.i.len();

        /* Count each unpermuted column, then fill and sort. `perm[i]` is the
         * row of A that the factor's row i came from, so an entry at (i, j)
         * lands at (perm[i], perm[j]). */
        let mut count = vec![0i64; n + 1];
        for j in 0..n {
            let pj = perm[j] as usize;
            count[pj + 1] += z.p[j + 1] - z.p[j];
        }
        for j in 0..n {
            count[j + 1] += count[j];
        }
        let mut next: Vec<i64> = count[..n].to_vec();
        let mut oi = vec![0i64; nnz];
        let mut ox = vec![0.0f64; nnz];
        for j in 0..n {
            let pj = perm[j] as usize;
            for q in z.p[j] as usize..z.p[j + 1] as usize {
                let slot = next[pj] as usize;
                oi[slot] = perm[z.i[q] as usize];
                ox[slot] = z.x[q];
                next[pj] += 1;
            }
        }
        /* Each column is a permuted set of rows and so is unsorted; scipy's
         * containers and every downstream `searchsorted` want it ascending. */
        let mut order: Vec<usize> = Vec::new();
        for j in 0..n {
            let (b, e) = (count[j] as usize, count[j + 1] as usize);
            order.clear();
            order.extend(b..e);
            order.sort_unstable_by_key(|&q| oi[q]);
            let rows: Vec<i64> = order.iter().map(|&q| oi[q]).collect();
            let vals: Vec<f64> = order.iter().map(|&q| ox[q]).collect();
            oi[b..e].copy_from_slice(&rows);
            ox[b..e].copy_from_slice(&vals);
        }

        Ok((
            count.into_pyarray(py).unbind(),
            oi.into_pyarray(py).unbind(),
            ox.into_pyarray(py).unbind(),
        ))
    }

    fn half_log_det(&self) -> PyResult<f64> {
        let n = self.n();
        if self.minor() < n {
            return Err(PyZeroDivisionError::new_err(format!(
                "matrix is not positive definite (leading minor {} is not)",
                self.minor() + 1
            )));
        }
        let mut s = 0.0f64;
        match &self.kind {
            Kind::Simplicial(k) => {
                let l = &k.l;
                for j in 0..n {
                    s += l.x[l.p[j] as usize].ln();
                }
            }
            Kind::Supernodal(k) => {
                let l = &k.l;
                /* the diagonal of supernode s is x [px[s] + jj*(nsrow+1)]:
                 * column jj of an nsrow-by-nscol column-major block */
                for t in 0..l.sym.nsuper {
                    let psx = l.sym.px[t] as usize;
                    let nsrow = (l.sym.pi[t + 1] - l.sym.pi[t]) as usize;
                    let nscol = (l.sym.sup[t + 1] - l.sym.sup[t]) as usize;
                    for jj in 0..nscol {
                        s += l.x[psx + jj * (nsrow + 1)].ln();
                    }
                }
            }
        }
        Ok(if self.is_ll() { s } else { 0.5 * s })
    }

    #[getter]
    fn perm(&self, py: Python<'_>) -> Py<PyArray1<i64>> {
        match &self.kind {
            Kind::Simplicial(k) => k.l.perm.clone(),
            Kind::Supernodal(k) => k.l.perm.clone(),
        }
        .into_pyarray(py)
        .unbind()
    }

    #[getter]
    fn n(&self) -> usize {
        match &self.kind {
            Kind::Simplicial(k) => k.l.n,
            Kind::Supernodal(k) => k.l.n,
        }
    }

    #[getter]
    fn ordering(&self) -> &'static str {
        ordering_name(match &self.kind {
            Kind::Simplicial(k) => k.l.ordering,
            Kind::Supernodal(k) => k.l.ordering,
        })
    }

    #[getter]
    fn minor(&self) -> usize {
        match &self.kind {
            Kind::Simplicial(k) => k.l.minor,
            Kind::Supernodal(k) => k.l.minor,
        }
    }

    #[getter]
    fn is_ll(&self) -> bool {
        match &self.kind {
            Kind::Simplicial(k) => k.l.is_ll,
            /* the supernodal factorization is LL' and nothing else */
            Kind::Supernodal(_) => true,
        }
    }

    #[getter]
    fn is_super(&self) -> bool {
        matches!(self.kind, Kind::Supernodal(_))
    }

    #[getter]
    fn rowfacfl(&self) -> f64 {
        self.fl
    }

    #[getter]
    fn nnz(&self) -> i64 {
        match &self.kind {
            Kind::Simplicial(k) => k.l.nz.iter().sum(),
            Kind::Supernodal(k) => k.l.colcount.iter().sum(),
        }
    }

    #[getter]
    fn xsize(&self) -> i64 {
        match &self.kind {
            Kind::Simplicial(k) => k.l.nzmax() as i64,
            Kind::Supernodal(k) => k.l.sym.xsize as i64,
        }
    }
}
