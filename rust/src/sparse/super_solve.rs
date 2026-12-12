//! Solving with a supernodal `LL'` factor — the dense-block counterpart of
//! [`super::solve`].
//!
//! Mechanical port of SuiteSparse 7.6.0:
//!
//!   * `CHOLMOD/Supernodal/t_cholmod_super_solve_worker.c` → [`lsolve`],
//!     [`ltsolve`]
//!   * `CHOLMOD/Supernodal/cholmod_super_solve.c`          → their argument
//!     checks
//!   * `CHOLMOD/Cholesky/cholmod_solve.c:656-724`          → [`super_solve`]
//!
//! **Scope.** `CHOLMOD_REAL` + `CHOLMOD_DOUBLE`, i.e. upstream's
//! `rd_cholmod_super_{l,lt}solve_worker`; the other three instantiations are
//! not built, as elsewhere in this module. A sparse right-hand side (`Bset`)
//! is out of scope here for the same reason it is in [`super::solve`] — and
//! upstream would not use these workers for it anyway, since it converts a
//! supernodal `L` to simplicial first (`cholmod_solve.c:316-330`).
//!
//! **The layout is not the simplicial one.** [`super::solve`] hands its kernels
//! a *transposed* block, `nrhs`-by-`n`, because that is what
//! `t_cholmod_lsolve_template.c` wants. These workers take `X` as it comes:
//! `n`-by-`nrhs`, column-major, leading dimension `d`. So the permutation
//! applies through `perm`/`iperm` rather than `ptrans`/`iptrans`.
//!
//! **Wide right-hand sides go through in column panels.** Upstream hands the
//! workers all `nrhs` columns at once. For a supernode a few columns wide with
//! many rows below its diagonal block, the gather, the `gemm` and the scatter
//! then each sweep `nsrow2` rows of every column of `Y` at stride `n`, and on
//! thousands of columns that traffic, not the arithmetic, sets the time.
//! [`super_solve`] instead cuts `Y` into panels of [`PANEL`] columns — the
//! last one up to `2·PANEL − 1` wide — and solves the panels in parallel,
//! each copied into a row-major block where a row's right-hand sides are one
//! contiguous run ([`lsolve_rows`], [`ltsolve_rows`]). There every update is
//! a stride-1 loop and the rows below a diagonal block are updated in place,
//! with no gather or scatter. Each element still takes the multiply-adds of
//! [`super::dense`]'s `trsm`/`gemm` kernels in their order, and those compute
//! every column independently of how many columns share the call, so on
//! hea's own kernels a panel is the whole call's result to the bit. A
//! supernode whose call `dense` would hand to the vendor BLAS (`MIN_FLOPS`,
//! counted at the panel's width) goes to it as the transposed product, so
//! which calls reach the vendor depends on `nrhs` through the panel widths
//! only, never on the number of threads. Under `blas-all` the solve keeps
//! upstream's single call, as that feature exists to check it.
//!
//! **Memory contract.** `Y` and `E` are [`SuperSolveWork`], owned by the
//! caller and grown never shrunk, for the reason [`super::solve`] gives:
//! `cholmod_solve2` takes them as handles (`cholmod_solve.c:669-679`) so that
//! a caller issuing many solves allocates once. A panelled solve allocates
//! its workers' row-major blocks per call instead, at most one panel's worth
//! of `Y` per worker; it runs only on calls large enough
//! ([`PANEL_MIN_FLOPS`]) that the allocation does not show.
//!
//! **`E` is the gather buffer.** A supernode's rows below its diagonal block
//! are scattered through `X`, so the off-diagonal update cannot be a strided
//! block operation. Upstream gathers those `nsrow2` rows into a dense
//! `nsrow2`-by-`nrhs` workspace `E`, updates it with one `gemv`/`gemm`, and —
//! in the forward solve — scatters it back. `ltsolve` only gathers: it reads
//! rows that are already solved and writes only its own columns.

use rayon::prelude::*;

use super::dense::{gemm_nn, gemm_tn, gemv_n, gemv_t, trsm_lln, trsm_llt, trsv_ln, trsv_lt};
use super::solve::{iperm, perm, SolveError, Sys};
use super::super_numeric::{numeric_pool, SuperFactor};
use super::symbolic::Ordering;
use super::ws::Ws;
use crate::nmath::util::rfma;

/// One of [`super::dense`]'s solve kernels, or under [`SuperFactor::r_blas`]
/// the same call to the vendor BLAS at any size (the two share a signature).
macro_rules! routed {
    ($l:expr, $f:ident($($arg:expr),* $(,)?)) => {{
        #[cfg(vendor_blas)]
        {
            if $l.r_blas {
                super::blas::$f($($arg),*)
            } else {
                $f($($arg),*)
            }
        }
        #[cfg(not(vendor_blas))]
        {
            $f($($arg),*)
        }
    }};
}

/// Columns per panel when [`super_solve`] splits a wide right-hand side.
const PANEL: usize = 32;

/// `2 · xsize · nrhs`, the solve's flops, below which a right-hand side at
/// least two panels wide still goes through in one call: under it the
/// panels' fork and join cost more than they save.
const PANEL_MIN_FLOPS: f64 = 4.0e6;

/// The two workspaces `cholmod_solve2` keeps across calls for a supernodal
/// factor: `Y`, which is `n`-by-`nrhs`, and `E`, which is
/// `nrhs`-by-`L->maxesize` (`cholmod_solve.c:669-679`).
///
/// Both are the caller's for the reason [`super::solve::SolveWork`] gives:
/// rebuilding them per call gives the cost back on every one of `gmm`'s 1486
/// solves per fit.
#[derive(Debug, Default)]
pub struct SuperSolveWork {
    y: Vec<f64>,
    e: Vec<f64>,
}

impl SuperSolveWork {
    pub fn new() -> SuperSolveWork {
        SuperSolveWork::default()
    }

    fn ensure(&mut self, ylen: usize, elen: usize) -> (&mut [f64], &mut [f64]) {
        if self.y.len() < ylen {
            self.y.resize(ylen, 0.0);
        }
        if self.e.len() < elen {
            self.e.resize(elen, 0.0);
        }
        (&mut self.y[..ylen], &mut self.e[..elen])
    }
}

/// `t_cholmod_super_solve_worker.c:20-303` (`cholmod_super_lsolve_worker`) — `X := L \ X`.
///
/// `x` is `n`-by-`nrhs` column-major with leading dimension `d`, overwritten in
/// place. `e` is scratch of at least `nrhs * maxesize` doubles; its contents
/// are undefined on entry and on exit.
///
/// The two `nrhs` branches are upstream's and are kept: they are not one
/// routine and its unrolling, they are `trsv`/`gemv` against `trsm`/`gemm`,
/// which sum the same solve in different orders. See [`super::dense`].
pub fn lsolve(l: &SuperFactor, x: &mut [f64], nrhs: usize, d: usize, e: &mut [f64]) {
    let sym = &l.sym;
    let (sup, pi, px, ls) = (&sym.sup, &sym.pi, &sym.px, &sym.s);
    let lx = &l.x;

    for s in 0..sym.nsuper {
        let k1 = sup[s] as usize;
        let psi = pi[s] as usize;
        let psx = px[s] as usize;
        let nsrow = pi[s + 1] as usize - psi;
        let nscol = sup[s + 1] as usize - k1;
        let nsrow2 = nsrow - nscol;
        let ps2 = psi + nscol;

        /* L1 is nscol-by-nscol lower triangular with a non-unit diagonal and
         * L2 is nsrow2-by-nscol, both with leading dimension nsrow; x1 is the
         * nscol rows of X this supernode owns; E is nsrow2-by-nrhs. */
        if nrhs == 1 {
            gather1(ls, ps2, nsrow2, x, e);
            routed!(l, trsv_ln(nscol, &lx[psx..], nsrow, &mut x[k1..]));
            if nsrow2 > 0 {
                /* E = E - L2*x1 */
                routed!(
                    l,
                    gemv_n(
                        nsrow2,
                        nscol,
                        &lx[psx + nscol..],
                        nsrow,
                        &x[k1..],
                        &mut e[..nsrow2],
                    )
                );
            }
            scatter1(ls, ps2, nsrow2, e, x);
        } else {
            gather(ls, ps2, nsrow2, nrhs, d, x, e);
            routed!(l, trsm_lln(nscol, nrhs, &lx[psx..], nsrow, &mut x[k1..], d));
            if nsrow2 > 0 {
                /* E = E - L2*x1 */
                routed!(
                    l,
                    gemm_nn(
                        nsrow2,
                        nrhs,
                        nscol,
                        &lx[psx + nscol..],
                        nsrow,
                        &x[k1..],
                        d,
                        &mut e[..nsrow2 * nrhs],
                        nsrow2,
                    )
                );
            }
            scatter(ls, ps2, nsrow2, nrhs, d, e, x);
        }
    }
}

/// `t_cholmod_super_solve_worker.c:309-580` (`cholmod_super_ltsolve_worker`) — `X := L' \ X`.
///
/// The back substitution: supernodes in reverse, and each one's off-diagonal
/// rows are *read* from `X` rather than written to it, so there is no scatter
/// step.
pub fn ltsolve(l: &SuperFactor, x: &mut [f64], nrhs: usize, d: usize, e: &mut [f64]) {
    let sym = &l.sym;
    let (sup, pi, px, ls) = (&sym.sup, &sym.pi, &sym.px, &sym.s);
    let lx = &l.x;

    for s in (0..sym.nsuper).rev() {
        let k1 = sup[s] as usize;
        let psi = pi[s] as usize;
        let psx = px[s] as usize;
        let nsrow = pi[s + 1] as usize - psi;
        let nscol = sup[s + 1] as usize - k1;
        let nsrow2 = nsrow - nscol;
        let ps2 = psi + nscol;

        if nrhs == 1 {
            gather1(ls, ps2, nsrow2, x, e);
            if nsrow2 > 0 {
                /* x1 = x1 - L2'*E */
                routed!(
                    l,
                    gemv_t(
                        nsrow2,
                        nscol,
                        &lx[psx + nscol..],
                        nsrow,
                        &e[..nsrow2],
                        &mut x[k1..],
                    )
                );
            }
            routed!(l, trsv_lt(nscol, &lx[psx..], nsrow, &mut x[k1..]));
        } else {
            gather(ls, ps2, nsrow2, nrhs, d, x, e);
            if nsrow2 > 0 {
                /* x1 = x1 - L2'*E */
                routed!(
                    l,
                    gemm_tn(
                        nscol,
                        nrhs,
                        nsrow2,
                        &lx[psx + nscol..],
                        nsrow,
                        &e[..nsrow2 * nrhs],
                        nsrow2,
                        &mut x[k1..],
                        d,
                    )
                );
            }
            routed!(l, trsm_llt(nscol, nrhs, &lx[psx..], nsrow, &mut x[k1..], d));
        }
    }
}

#[inline]
fn gather1(ls: &[i64], ps2: usize, nsrow2: usize, x: &[f64], e: &mut [f64]) {
    let (ls, x) = (Ws::new_ref(ls), Ws::new_ref(x));
    let e = Ws::new(e);
    for ii in 0..nsrow2 {
        e[ii] = x[ls[ps2 + ii]];
    }
}

#[inline]
fn scatter1(ls: &[i64], ps2: usize, nsrow2: usize, e: &[f64], x: &mut [f64]) {
    let (ls, e) = (Ws::new_ref(ls), Ws::new_ref(e));
    let x = Ws::new(x);
    for ii in 0..nsrow2 {
        x[ls[ps2 + ii]] = e[ii];
    }
}

/// `Ex [ii + j*nsrow2] = Xx [i + j*d]`.
///
/// **`j` is hoisted outside `ii`, where upstream nests it inside.** This is a
/// copy — no arithmetic, every destination written exactly once — so the order
/// cannot change a value, and the two nests differ only in what they ask of the
/// cache. Upstream's holds one row and walks the right-hand sides, which at
/// `d = n` puts consecutive reads `n` doubles apart: on a 48400-row system with
/// 32 right-hand sides that is a separate 387 KB stride per read, a line
/// touched per element on both sides, and the whole set revisited for every
/// row. Taking one right-hand side at a time makes the writes to `E`
/// contiguous and leaves the reads an *ascending* gather inside a single column
/// of `X`, since a supernode's row indices are sorted.
#[inline]
fn gather(ls: &[i64], ps2: usize, nsrow2: usize, nrhs: usize, d: usize, x: &[f64], e: &mut [f64]) {
    let (ls, x) = (Ws::new_ref(ls), Ws::new_ref(x));
    let e = Ws::new(e);
    for j in 0..nrhs {
        let (xo, eo) = (j * d, j * nsrow2);
        for ii in 0..nsrow2 {
            e[eo + ii] = x[xo + ls[ps2 + ii] as usize];
        }
    }
}

#[inline]
fn scatter(ls: &[i64], ps2: usize, nsrow2: usize, nrhs: usize, d: usize, e: &[f64], x: &mut [f64]) {
    let (ls, e) = (Ws::new_ref(ls), Ws::new_ref(e));
    let x = Ws::new(x);
    for j in 0..nrhs {
        let (xo, eo) = (j * d, j * nsrow2);
        for ii in 0..nsrow2 {
            x[xo + ls[ps2 + ii] as usize] = e[eo + ii];
        }
    }
}

/// `cholmod_solve.c:656-724` — the supernodal arm of `cholmod_solve2`.
///
/// `b` is `n`-by-`nrhs` column-major with leading dimension `n`, and `x`
/// receives the solution in the same layout; they may not alias.
///
/// `sys` values that name `D` are the identity here, because a supernodal
/// factor is always `LL'`: upstream reaches them through the same branch and
/// none of its three `if`s fire, leaving `X = P' P B`.
pub fn super_solve(
    sys: Sys,
    l: &SuperFactor,
    b: &[f64],
    nrhs: usize,
    x: &mut [f64],
    work: &mut SuperSolveWork,
) -> Result<(), SolveError> {
    let n = l.n;
    if !l.numeric {
        return Err(SolveError::Invalid("L is symbolic: factorize it first"));
    }
    if b.len() < n * nrhs || x.len() < n * nrhs {
        return Err(SolveError::Invalid("dimensions of L and B do not match"));
    }
    if nrhs == 0 || n == 0 {
        return Ok(());
    }

    /* cholmod_solve.c:262-267 — Perm is the identity for every system that does
     * not apply it, and for a factor that was not permuted */
    let perm_ = match sys {
        Sys::P | Sys::Pt | Sys::A if l.ordering != Ordering::Natural => Some(&l.perm[..]),
        _ => None,
    };

    match sys {
        Sys::P => perm(b, perm_, 0, nrhs, n, nrhs, x),
        Sys::Pt => iperm(b, perm_, 0, nrhs, n, nrhs, x),
        _ => {
            let npanel = panel_count(l, nrhs);
            let elen = if npanel > 1 { 0 } else { nrhs * l.sym.maxesize };
            let (y, e) = work.ensure(n * nrhs, elen);
            perm(b, perm_, 0, nrhs, n, nrhs, y); /* Y = P*B */
            if npanel > 1 {
                solve_panels(sys, l, y, nrhs, npanel);
            } else {
                solve_y(sys, l, y, nrhs, e);
            }
            iperm(y, perm_, 0, nrhs, n, nrhs, x); /* X = P'*Y */
        }
    }
    Ok(())
}

/// The `L`/`L'` part of `cholmod_solve.c:695-709` on `Y`, which is
/// `n`-by-`nrhs` at leading dimension `n`.
fn solve_y(sys: Sys, l: &SuperFactor, y: &mut [f64], nrhs: usize, e: &mut [f64]) {
    let n = l.n;
    match sys {
        Sys::A | Sys::LDLt => {
            lsolve(l, y, nrhs, n, e);
            ltsolve(l, y, nrhs, n, e);
        }
        Sys::L | Sys::LD => lsolve(l, y, nrhs, n, e),
        Sys::Lt | Sys::DLt => ltsolve(l, y, nrhs, n, e),
        /* D on an LL' factor is the identity */
        _ => {}
    }
}

/// How many column panels [`super_solve`] cuts an `nrhs`-wide `Y` into: 1
/// below two panels' width or [`PANEL_MIN_FLOPS`], under `blas-all`, and
/// under [`SuperFactor::r_blas`].
fn panel_count(l: &SuperFactor, nrhs: usize) -> usize {
    let flops = 2.0 * l.sym.xsize as f64 * nrhs as f64;
    if cfg!(feature = "blas-all") || l.r_blas || nrhs < 2 * PANEL || flops < PANEL_MIN_FLOPS {
        1
    } else {
        nrhs / PANEL
    }
}

/// [`solve_y`] on `npanel` column panels of `y`, [`PANEL`] columns each but
/// the last, which takes the remainder too. Each panel is contiguous in the
/// column-major `Y`; a worker copies it into a row-major block, solves it
/// there ([`lsolve_rows`], [`ltsolve_rows`]) and copies it back.
fn solve_panels(sys: Sys, l: &SuperFactor, y: &mut [f64], nrhs: usize, npanel: usize) {
    let n = l.n;
    let mut panels: Vec<(&mut [f64], usize)> = Vec::with_capacity(npanel);
    let mut rest = y;
    for p in 0..npanel {
        let w = if p + 1 == npanel {
            nrhs - p * PANEL
        } else {
            PANEL
        };
        let (head, tail) = rest.split_at_mut(n * w);
        panels.push((head, w));
        rest = tail;
    }
    let run = || {
        panels
            .into_par_iter()
            .for_each_init(RowWork::default, |rw, (yp, w)| {
                solve_rows(sys, l, yp, w, rw)
            });
    };
    match numeric_pool() {
        Some(pool) => pool.install(run),
        None => run(),
    }
}

/// A panel worker's scratch, grown to the widest panel it is handed: the
/// row-major block `t` (`n`-by-`w`, row `r` at `t[r*w..]`), the gathered rows
/// `e` a vendor `gemm` reads or writes (`w`-by-`nsrow2`, column-major), and
/// the back substitution's accumulator `acc`.
#[derive(Default)]
struct RowWork {
    t: Vec<f64>,
    e: Vec<f64>,
    acc: Vec<f64>,
}

fn grown(v: &mut Vec<f64>, len: usize) -> &mut [f64] {
    if v.len() < len {
        v.resize(len, 0.0);
    }
    &mut v[..len]
}

/// [`solve_y`] on one panel `yp`, `n`-by-`w` column-major, through a
/// row-major copy.
fn solve_rows(sys: Sys, l: &SuperFactor, yp: &mut [f64], w: usize, rw: &mut RowWork) {
    let n = l.n;
    let t = grown(&mut rw.t, n * w);
    let e = grown(&mut rw.e, w * l.sym.maxesize);
    let acc = grown(&mut rw.acc, w);
    for (jj, col) in yp.chunks_exact(n).enumerate() {
        for (r, &v) in col.iter().enumerate() {
            t[r * w + jj] = v;
        }
    }
    match sys {
        Sys::A | Sys::LDLt => {
            lsolve_rows(l, t, w, e);
            ltsolve_rows(l, t, w, e, acc);
        }
        Sys::L | Sys::LD => lsolve_rows(l, t, w, e),
        Sys::Lt | Sys::DLt => ltsolve_rows(l, t, w, e, acc),
        _ => {}
    }
    for (jj, col) in yp.chunks_exact_mut(n).enumerate() {
        for (r, v) in col.iter_mut().enumerate() {
            *v = t[r * w + jj];
        }
    }
}

/// Whether the vendor BLAS takes a call of `flops`, as [`super::dense`]
/// decides it.
#[inline]
fn vendor(flops: f64) -> bool {
    #[cfg(vendor_blas)]
    {
        super::blas::worth_it(flops)
    }
    #[cfg(not(vendor_blas))]
    {
        let _ = flops;
        false
    }
}

/// [`lsolve`] at `nrhs = w` on the row-major block `t`.
///
/// Row `r` of `t` holds the `w` right-hand sides of row `r` of `X`, so the
/// supernode's diagonal rows `x1` are `X1'` stored column-major (`w`-by-`nscol`
/// at leading dimension `w`), and each off-diagonal row is one contiguous run.
/// Where [`super::dense`] keeps a call, every element takes the same
/// multiply-adds in the same order as in [`trsm_lln`] and [`gemm_nn`]: the
/// diagonal block's forward substitution by rows, and each row below it
/// updated in place, `c ← rfma(-x1[l], L2[ii,l], c)` for `l` ascending, which
/// is what the gather, `gemm_nn` and scatter do to it. Where it hands the call
/// to the vendor, the same product is the transposed one:
/// `X1' := X1' L1^{-T}` and `E' := E' - X1' L2'`.
fn lsolve_rows(l: &SuperFactor, t: &mut [f64], w: usize, e: &mut [f64]) {
    let sym = &l.sym;
    let (sup, pi, px, ls) = (&sym.sup, &sym.pi, &sym.px, &sym.s);
    let lx = &l.x;
    for s in 0..sym.nsuper {
        let k1 = sup[s] as usize;
        let psi = pi[s] as usize;
        let psx = px[s] as usize;
        let nsrow = pi[s + 1] as usize - psi;
        let nscol = sup[s + 1] as usize - k1;
        let nsrow2 = nsrow - nscol;
        let ps2 = psi + nscol;

        if vendor((nscol as f64).powi(2) * w as f64) {
            #[cfg(vendor_blas)]
            super::blas::trsm_rlc(
                w,
                nscol,
                &lx[psx..],
                nsrow,
                &mut t[k1 * w..(k1 + nscol) * w],
                w,
            );
        } else {
            for k in 0..nscol {
                let akk = lx[psx + k + k * nsrow];
                let (head, tail) = t.split_at_mut((k1 + k + 1) * w);
                let xk = &mut head[(k1 + k) * w..];
                for v in xk.iter_mut() {
                    *v /= akk;
                }
                for i in k + 1..nscol {
                    let aik = lx[psx + i + k * nsrow];
                    let xi = &mut tail[(i - k - 1) * w..(i - k) * w];
                    for (v, &tk) in xi.iter_mut().zip(xk.iter()) {
                        *v = rfma(-tk, aik, *v);
                    }
                }
            }
        }
        if nsrow2 == 0 {
            continue;
        }
        let rows = &ls[ps2..ps2 + nsrow2];
        if vendor(2.0 * nsrow2 as f64 * w as f64 * nscol as f64) {
            let e = &mut e[..w * nsrow2];
            for (ec, &r) in e.chunks_exact_mut(w).zip(rows) {
                let r = r as usize;
                ec.copy_from_slice(&t[r * w..(r + 1) * w]);
            }
            #[cfg(vendor_blas)]
            super::blas::gemm_nt_sub(
                w,
                nsrow2,
                nscol,
                &t[k1 * w..(k1 + nscol) * w],
                w,
                &lx[psx + nscol..],
                nsrow,
                e,
                w,
            );
            for (ec, &r) in e.chunks_exact(w).zip(rows) {
                let r = r as usize;
                t[r * w..(r + 1) * w].copy_from_slice(ec);
            }
        } else {
            for (ii, &r) in rows.iter().enumerate() {
                /* a row below the diagonal block, so past x1's rows */
                let (lo, hi) = t.split_at_mut(r as usize * w);
                let x1 = &lo[k1 * w..(k1 + nscol) * w];
                let xr = &mut hi[..w];
                for (c, x1c) in x1.chunks_exact(w).enumerate() {
                    let a = lx[psx + nscol + ii + c * nsrow];
                    for (v, &tc) in xr.iter_mut().zip(x1c) {
                        *v = rfma(-tc, a, *v);
                    }
                }
            }
        }
    }
}

/// [`ltsolve`] at `nrhs = w` on the row-major block `t`, as [`lsolve_rows`]
/// is [`lsolve`]: on [`super::dense`]'s kernels each element of `x1` takes
/// [`gemm_tn`]'s dot product from zero over the rows below, ascending, then
/// [`trsm_llt`]'s back substitution; on the vendor's, `X1' := X1' - E' L2`
/// and `X1' := X1' L1^{-1}`.
fn ltsolve_rows(l: &SuperFactor, t: &mut [f64], w: usize, e: &mut [f64], acc: &mut [f64]) {
    let sym = &l.sym;
    let (sup, pi, px, ls) = (&sym.sup, &sym.pi, &sym.px, &sym.s);
    let lx = &l.x;
    for s in (0..sym.nsuper).rev() {
        let k1 = sup[s] as usize;
        let psi = pi[s] as usize;
        let psx = px[s] as usize;
        let nsrow = pi[s + 1] as usize - psi;
        let nscol = sup[s + 1] as usize - k1;
        let nsrow2 = nsrow - nscol;
        let ps2 = psi + nscol;
        let rows = &ls[ps2..ps2 + nsrow2];

        if nsrow2 > 0 && vendor(2.0 * nscol as f64 * w as f64 * nsrow2 as f64) {
            let e = &mut e[..w * nsrow2];
            for (ec, &r) in e.chunks_exact_mut(w).zip(rows) {
                let r = r as usize;
                ec.copy_from_slice(&t[r * w..(r + 1) * w]);
            }
            #[cfg(vendor_blas)]
            super::blas::gemm_nn(
                w,
                nscol,
                nsrow2,
                e,
                w,
                &lx[psx + nscol..],
                nsrow,
                &mut t[k1 * w..(k1 + nscol) * w],
                w,
            );
        } else if nsrow2 > 0 {
            for i in 0..nscol {
                acc.fill(0.0);
                for (c, &r) in rows.iter().enumerate() {
                    let r = r as usize;
                    let a = lx[psx + nscol + c + i * nsrow];
                    for (v, &x) in acc.iter_mut().zip(&t[r * w..(r + 1) * w]) {
                        *v = rfma(a, x, *v);
                    }
                }
                for (x, &v) in t[(k1 + i) * w..(k1 + i + 1) * w].iter_mut().zip(acc.iter()) {
                    *x -= v;
                }
            }
        }

        if vendor((nscol as f64).powi(2) * w as f64) {
            #[cfg(vendor_blas)]
            super::blas::trsm_rln(
                w,
                nscol,
                &lx[psx..],
                nsrow,
                &mut t[k1 * w..(k1 + nscol) * w],
                w,
            );
        } else {
            for i in (0..nscol).rev() {
                let (head, tail) = t.split_at_mut((k1 + i + 1) * w);
                let xi = &mut head[(k1 + i) * w..];
                for k in i + 1..nscol {
                    let aki = lx[psx + k + i * nsrow];
                    for (v, &xk) in xi.iter_mut().zip(&tail[(k - i - 1) * w..(k - i) * w]) {
                        *v = rfma(-aki, xk, *v);
                    }
                }
                let aii = lx[psx + i + i * nsrow];
                for v in xi.iter_mut() {
                    *v /= aii;
                }
            }
        }
    }
}

/* ========================================================================= */
/* === tests =============================================================== */
/* ========================================================================= */

#[cfg(test)]
mod tests {
    use super::super::amd::IntWidth;
    use super::super::super_numeric::{super_factorize, SuperWork};
    use super::super::super_symbolic::{super_symbolic, Relax};
    use super::super::symbolic::{analyze_sparse, permute_sym, Method, Sparse};
    use super::super::testcorpus::{corpus, spd_triangle};
    use super::super::ws::{columns_are_sorted, Work};
    use super::*;

    fn factor(
        n: usize,
        edges: &[(usize, usize)],
        ordering: Ordering,
    ) -> (SuperFactor, Sparse<'static>) {
        let (p, i, v) = spd_triangle(n, edges, false);
        let a = Sparse {
            nrow: n,
            n,
            p: p.clone().into(),
            i: i.clone().into(),
            x: v.clone().into(),
            numeric: true,
            stype: 1,
            sorted: columns_are_sorted(n, &p, &i),
        };
        let mut w = Work::new(n);
        let s = analyze_sparse(&a, Method::Pinned(ordering), IntWidth::I64, &mut w).unwrap();
        let a2 = permute_sym(&a, s.ordering, &s.perm, false, false, &mut w.all());
        let sym = super_symbolic(
            a2.as_ref().unwrap_or(&a),
            None,
            &s.parent,
            &s.colcount,
            &Relax::default(),
            &mut w,
        )
        .unwrap();
        let mut l = SuperFactor::new(s, sym);
        let mut cw = SuperWork::new();
        super_factorize(&a, 0.0, &mut l, &mut w, &mut cw).unwrap();
        (l, a)
    }

    fn matvec(a: &Sparse, x: &[f64], nrhs: usize) -> Vec<f64> {
        let n = a.n;
        let mut out = vec![0.0; n * nrhs];
        for j in 0..n {
            for q in a.p[j] as usize..a.p[j + 1] as usize {
                let r = a.i[q] as usize;
                for c in 0..nrhs {
                    out[j + c * n] += a.x[q] * x[r + c * n];
                    if r != j {
                        out[r + c * n] += a.x[q] * x[j + c * n];
                    }
                }
            }
        }
        out
    }

    #[test]
    fn the_solve_reproduces_the_right_hand_side() {
        for (name, n, edges) in corpus() {
            for ordering in [Ordering::Amd, Ordering::Natural] {
                let (l, a) = factor(n, &edges, ordering);
                if l.sym.nsuper == 0 {
                    continue;
                }
                let mut work = SuperSolveWork::new();
                for nrhs in 1..=5usize {
                    let b: Vec<f64> = (0..n * nrhs)
                        .map(|k| ((k * 37 % 19) as f64 - 9.0) / 4.0)
                        .collect();
                    let mut x = vec![0.0; n * nrhs];
                    super_solve(Sys::A, &l, &b, nrhs, &mut x, &mut work).unwrap();
                    let r = matvec(&a, &x, nrhs);
                    for k in 0..n * nrhs {
                        assert!(
                            (r[k] - b[k]).abs() < 1e-8,
                            "{name} {ordering:?} nrhs={nrhs} entry {k}: {} vs {}",
                            r[k],
                            b[k]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_two_halves_compose_into_the_whole_solve() {
        for (name, n, edges) in corpus() {
            let (l, _) = factor(n, &edges, Ordering::Amd);
            if l.sym.nsuper == 0 {
                continue;
            }
            let mut work = SuperSolveWork::new();
            for nrhs in [1usize, 3] {
                let b: Vec<f64> = (0..n * nrhs).map(|k| (k % 7) as f64 - 3.0).collect();
                let mut whole = vec![0.0; n * nrhs];
                super_solve(Sys::A, &l, &b, nrhs, &mut whole, &mut work).unwrap();

                /* P, then L, then L', then P' — the pieces cholmod_solve's
                 * supernodal arm is made of */
                let mut t = vec![0.0; n * nrhs];
                super_solve(Sys::P, &l, &b, nrhs, &mut t, &mut work).unwrap();
                let mut u = vec![0.0; n * nrhs];
                super_solve(Sys::L, &l, &t, nrhs, &mut u, &mut work).unwrap();
                super_solve(Sys::Lt, &l, &u, nrhs, &mut t, &mut work).unwrap();
                super_solve(Sys::Pt, &l, &t, nrhs, &mut u, &mut work).unwrap();

                assert_eq!(whole, u, "{name} nrhs={nrhs}");
            }
        }
    }

    /// Whether a `w`-wide solve with `l` hands any call to the vendor BLAS.
    fn reaches_vendor(l: &SuperFactor, w: usize) -> bool {
        let sym = &l.sym;
        (0..sym.nsuper).any(|s| {
            let nscol = (sym.sup[s + 1] - sym.sup[s]) as usize;
            let nsrow2 = (sym.pi[s + 1] - sym.pi[s]) as usize - nscol;
            vendor((nscol as f64).powi(2) * w as f64)
                || vendor(2.0 * nsrow2 as f64 * w as f64 * nscol as f64)
        })
    }

    #[test]
    fn a_row_major_panel_is_the_column_major_solve() {
        let systems = [
            Sys::A,
            Sys::L,
            Sys::Lt,
            Sys::LD,
            Sys::DLt,
            Sys::LDLt,
            Sys::D,
        ];
        let mut exact_cases = 0;
        for (name, n, edges) in corpus() {
            for ordering in [Ordering::Amd, Ordering::Natural] {
                let (l, _) = factor(n, &edges, ordering);
                if l.sym.nsuper == 0 {
                    continue;
                }
                let mut rw = RowWork::default();
                for w in [2usize, 3, 4, 5, 7, 32, 63] {
                    let b: Vec<f64> = (0..n * w)
                        .map(|k| ((k * 37 % 19) as f64 - 9.0) / 4.0)
                        .collect();
                    let exact = !reaches_vendor(&l, w);
                    exact_cases += usize::from(exact);
                    for sys in systems {
                        let mut col = b.clone();
                        let mut e = vec![0.0; w * l.sym.maxesize];
                        solve_y(sys, &l, &mut col, w, &mut e);
                        let mut row = b.clone();
                        solve_rows(sys, &l, &mut row, w, &mut rw);
                        if exact {
                            assert_eq!(col, row, "{name} {ordering:?} w={w} {sys:?}");
                        } else {
                            for k in 0..n * w {
                                assert!(
                                    (col[k] - row[k]).abs() <= 1e-10 * (1.0 + col[k].abs()),
                                    "{name} {ordering:?} w={w} {sys:?} entry {k}: {} vs {}",
                                    col[k],
                                    row[k]
                                );
                            }
                        }
                    }
                }
            }
        }
        /* `blas-all` hands every call to the vendor */
        assert!(
            cfg!(feature = "blas-all") || exact_cases > 0,
            "every case reached the vendor BLAS"
        );
    }

    #[test]
    fn a_wide_solve_in_panels_is_the_narrow_solves() {
        if cfg!(feature = "blas-all") {
            /* upstream's single call, never panels */
            return;
        }
        let (nrhs, step) = (900usize, 5usize);
        let (mut panelled, mut exact_cases) = (0, 0);
        for (name, n, edges) in corpus() {
            let (l, _) = factor(n, &edges, Ordering::Amd);
            if l.sym.nsuper == 0 || panel_count(&l, nrhs) < 2 {
                continue;
            }
            panelled += 1;
            let mut work = SuperSolveWork::new();
            let b: Vec<f64> = (0..n * nrhs)
                .map(|k| ((k * 53 % 23) as f64 - 11.0) / 8.0)
                .collect();
            for sys in [Sys::A, Sys::L, Sys::Lt] {
                let mut wide = vec![0.0; n * nrhs];
                super_solve(sys, &l, &b, nrhs, &mut wide, &mut work).unwrap();
                let mut narrow = vec![0.0; n * nrhs];
                for j in (0..nrhs).step_by(step) {
                    let (lo, hi) = (j * n, (j + step) * n);
                    super_solve(sys, &l, &b[lo..hi], step, &mut narrow[lo..hi], &mut work).unwrap();
                }
                let exact = !reaches_vendor(&l, step)
                    && !reaches_vendor(&l, PANEL)
                    && !reaches_vendor(&l, nrhs - (nrhs / PANEL - 1) * PANEL);
                exact_cases += usize::from(exact);
                if exact {
                    assert_eq!(wide, narrow, "{name} {sys:?}");
                } else {
                    for k in 0..n * nrhs {
                        assert!(
                            (wide[k] - narrow[k]).abs() <= 1e-10 * (1.0 + wide[k].abs()),
                            "{name} {sys:?} entry {k}"
                        );
                    }
                }
            }
        }
        assert!(panelled > 0, "no corpus factor took the panel path");
        assert!(
            exact_cases > 0,
            "every panelled solve reached the vendor BLAS"
        );
    }

    #[test]
    fn panels_are_never_one_column_wide() {
        let c = corpus();
        let (_, n, edges) = &c[6];
        let (l, _) = factor(*n, edges, Ordering::Amd);
        for nrhs in [1usize, 2, 63, 64, 65, 95, 96, 97, 1000] {
            let np = panel_count(&l, nrhs);
            if np > 1 {
                let last = nrhs - (np - 1) * PANEL;
                assert!(
                    (PANEL..2 * PANEL).contains(&last),
                    "nrhs={nrhs} last={last}"
                );
            }
        }
        assert_eq!(panel_count(&l, 2 * PANEL - 1), 1);
    }

    #[test]
    fn d_is_the_identity_for_a_supernodal_factor() {
        let c = corpus();
        let (_, n, edges) = &c[3];
        let (l, _) = factor(*n, edges, Ordering::Amd);
        let n = *n;
        let b: Vec<f64> = (0..n).map(|k| (k % 5) as f64).collect();
        let mut x = vec![0.0; n];
        let mut work = SuperSolveWork::new();
        super_solve(Sys::D, &l, &b, 1, &mut x, &mut work).unwrap();
        assert_eq!(x, b);
    }

    #[test]
    fn a_symbolic_factor_cannot_be_solved_with() {
        let c = corpus();
        let (_, n, edges) = &c[3];
        let (mut l, _) = factor(*n, edges, Ordering::Amd);
        l.numeric = false;
        let mut work = SuperSolveWork::new();
        let e = super_solve(Sys::A, &l, &[0.0; 1], 1, &mut [0.0; 1], &mut work);
        assert!(matches!(e, Err(SolveError::Invalid(_))));
    }
}
