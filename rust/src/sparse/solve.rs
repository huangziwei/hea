//! Solving with the factor — `cholmod_solve`'s dispatch and the simplicial
//! triangular kernels.
//!
//! Mechanical port of SuiteSparse 7.6.0:
//!
//!   * `CHOLMOD/Cholesky/cholmod_solve.c`               → [`solve`] (its `solve2` body)
//!   * `CHOLMOD/Cholesky/t_cholmod_solve_worker.c`      → [`simplicial_solver`], [`dsolve`]
//!   * `CHOLMOD/Cholesky/t_cholmod_lsolve_template.c`   → [`lsolve`]
//!   * `CHOLMOD/Cholesky/t_cholmod_ltsolve_template.c`  → [`ltsolve`]
//!   * `CHOLMOD/Cholesky/t_cholmod_psolve_worker.c`     → [`perm`], [`iperm`], [`ptrans`], [`iptrans`]
//!
//! **Scope.** `CHOLMOD_REAL` + `CHOLMOD_DOUBLE`, simplicial `LL'` or `LDL'`,
//! and `Bset == NULL`. Upstream compiles the two solve templates six times
//! (`{real, complex, zomplex} x {double, single}`, `cholmod_solve.c:70-87`),
//! each of those three times over (`LL` / `LD` / unit diagonal,
//! `t_cholmod_solve_worker.c:20-40`); this builds the three real-double forms,
//! the same way [`super::numeric`] builds one of the twelve `rowfac`
//! instantiations. The supernodal branch (`cholmod_solve.c:656-724`) belongs
//! with the supernodal factorization and is not here. `Bset` reaches only
//! `cholmod_solve2`, which no consumer calls, and it is the only thing that
//! makes `Yset` non-`NULL` for a real factor — so the `Yset` path in both
//! templates (`t_cholmod_lsolve_template.c:800-841`) is unreachable here and is
//! not ported.
//!
//! **Memory contract.** `Y` is [`SolveWork`], owned by the caller and grown
//! never shrunk — `cholmod_solve2`'s contract, not `cholmod_solve`'s, which
//! allocates and frees it per call (`cholmod_solve.c:115-116`). That is the
//! whole point of `solve2` and it is why `gmm`'s 1486 solves per fit pay for
//! the workspace once.
//!
//! **`Y` is the transpose of the right-hand side.** `cholmod_solve` blocks the
//! columns of `B` four at a time and hands the kernels `Y`, an `nk`-by-`n`
//! array with `nk` in `1..=4` — so consecutive right-hand sides are *adjacent*
//! in memory and the scatter `X [Li [p]] -= ...` touches one cache line for all
//! of them. `nk` is a compile-time constant in the C, which instantiates each
//! kernel four times; here it is a `const` generic, for the reason the port's
//! pre-flight gives: an instantiation structure is part of the source, not an
//! implementation detail, and the four bodies also differ in *summation order*
//! (`t_cholmod_lsolve_template.c:126,164` accumulate 2 and 3 products before
//! subtracting), so collapsing them would move results.

use std::ops::Range;

use super::numeric::{mulsub, Factor};
use super::ws::Ws;
use crate::nmath::util::rfma;

/// The system to solve — `cholmod.h`'s `CHOLMOD_A` … `CHOLMOD_Pt`
/// (`cholmod_solve.c:14-22`). `D` is the identity for an `LL'` factor, so
/// `LD`/`L` and `DLt`/`Lt` name the same solve there.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Sys {
    A,
    LDLt,
    LD,
    DLt,
    L,
    Lt,
    D,
    P,
    Pt,
}

#[derive(Debug)]
pub enum SolveError {
    Invalid(&'static str),
}

impl core::fmt::Display for SolveError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            SolveError::Invalid(m) => write!(f, "{m}"),
        }
    }
}

/* ========================================================================= */
/* === the three forms each template is compiled in ======================== */
/* ========================================================================= */

const LL: u8 = 0;
const LD: u8 = 1;
const UNIT: u8 = 2;

/// `switch (Y->nrow) { case 1: ... case 4: }`
/// (`t_cholmod_lsolve_template.c:789-795`), with the rank a `const` generic.
macro_rules! by_rank {
    ($f:ident, $form:expr, $l:expr, $x:expr, $nk:expr) => {
        match $nk {
            1 => $f::<1, { $form }>($l, $x),
            2 => $f::<2, { $form }>($l, $x),
            3 => $f::<3, { $form }>($l, $x),
            _ => $f::<4, { $form }>($l, $x),
        }
    };
}

/* ========================================================================= */
/* === Lx=b, LDx=b ========================================================= */
/* ========================================================================= */

/// The number of columns, one to three, of the chain `lsolve` takes at column
/// `j`: `j` and the columns after it that have `j`'s pattern below them
/// (`t_cholmod_lsolve_template.c`'s "find a chain of supernodes").
#[inline(always)]
fn lchain_len(l: &Factor, j: usize) -> usize {
    let li = Ws::new_ref(&l.i);
    let (lp, lnz) = (Ws::new_ref(&l.p), Ws::new_ref(&l.nz));
    let p = lp[j];
    let nzj = lnz[j];
    if nzj < 4 || nzj != lnz[j + 1] + 1 || li[p + 1] != (j + 1) as i64 {
        1
    } else if nzj != lnz[j + 2] + 2 || li[p + 2] != (j + 2) as i64 {
        2
    } else {
        3
    }
}

/// `lsolve`'s step over the chain of `LEN` columns starting at column `j`.
#[inline(always)]
fn lchain<const NRHS: usize, const FORM: u8, const LEN: usize>(
    l: &Factor,
    x: &mut Ws<f64>,
    j: usize,
) {
    let (lx, li) = (Ws::new_ref(&l.x), Ws::new_ref(&l.i));
    let (lp, lnz) = (Ws::new_ref(&l.p), Ws::new_ref(&l.nz));

    /* get the start, end, and length of column j */
    let p = lp[j];
    let nzj = lnz[j];
    let pend = p + nzj;

    if LEN == 1 {
        /* ---- solve with a single column of L ---- */
        let mut y = [0.0f64; NRHS];
        for c in 0..NRHS {
            y[c] = x[j * NRHS + c];
            match FORM {
                LL => {
                    y[c] /= lx[p];
                    x[j * NRHS + c] = y[c];
                }
                LD => x[j * NRHS + c] = y[c] / lx[p],
                _ => {}
            }
        }
        for q in p + 1..pend {
            let i = li[q] as usize;
            for c in 0..NRHS {
                x[i * NRHS + c] = mulsub(x[i * NRHS + c], lx[q], y[c]);
            }
        }
    } else if LEN == 2 {
        /* ---- solve with a supernode of two columns of L ---- */
        let mut y = [[0.0f64; NRHS]; 2];
        let q0 = lp[j + 1];
        for c in 0..NRHS {
            y[0][c] = x[j * NRHS + c];
            match FORM {
                LL => {
                    y[0][c] /= lx[p];
                    y[1][c] = mulsub(x[(j + 1) * NRHS + c], lx[p + 1], y[0][c]) / lx[q0];
                    x[j * NRHS + c] = y[0][c];
                    x[(j + 1) * NRHS + c] = y[1][c];
                }
                LD => {
                    y[1][c] = mulsub(x[(j + 1) * NRHS + c], lx[p + 1], y[0][c]);
                    x[j * NRHS + c] = y[0][c] / lx[p];
                    x[(j + 1) * NRHS + c] = y[1][c] / lx[q0];
                }
                _ => {
                    y[1][c] = mulsub(x[(j + 1) * NRHS + c], lx[p + 1], y[0][c]);
                    x[(j + 1) * NRHS + c] = y[1][c];
                }
            }
        }
        let (mut p, mut q) = (p + 2, q0 + 1);
        while p < pend {
            let i = li[p] as usize;
            let (l0, l1) = (lx[p], lx[q]);
            for c in 0..NRHS {
                x[i * NRHS + c] -= rfma(l0, y[0][c], l1 * y[1][c]);
            }
            p += 1;
            q += 1;
        }
    } else {
        /* ---- solve with a supernode of three columns of L ---- */
        let mut y = [[0.0f64; NRHS]; 3];
        let q0 = lp[j + 1];
        let r0 = lp[j + 2];
        for c in 0..NRHS {
            y[0][c] = x[j * NRHS + c];
            let (x1, x2) = (x[(j + 1) * NRHS + c], x[(j + 2) * NRHS + c]);
            match FORM {
                LL => {
                    y[0][c] /= lx[p];
                    y[1][c] = mulsub(x1, lx[p + 1], y[0][c]) / lx[q0];
                    y[2][c] = mulsub(mulsub(x2, lx[p + 2], y[0][c]), lx[q0 + 1], y[1][c]) / lx[r0];
                    x[j * NRHS + c] = y[0][c];
                    x[(j + 1) * NRHS + c] = y[1][c];
                    x[(j + 2) * NRHS + c] = y[2][c];
                }
                LD => {
                    y[1][c] = mulsub(x1, lx[p + 1], y[0][c]);
                    y[2][c] = mulsub(mulsub(x2, lx[p + 2], y[0][c]), lx[q0 + 1], y[1][c]);
                    x[j * NRHS + c] = y[0][c] / lx[p];
                    x[(j + 1) * NRHS + c] = y[1][c] / lx[q0];
                    x[(j + 2) * NRHS + c] = y[2][c] / lx[r0];
                }
                _ => {
                    y[1][c] = mulsub(x1, lx[p + 1], y[0][c]);
                    y[2][c] = mulsub(mulsub(x2, lx[p + 2], y[0][c]), lx[q0 + 1], y[1][c]);
                    x[(j + 1) * NRHS + c] = y[1][c];
                    x[(j + 2) * NRHS + c] = y[2][c];
                }
            }
        }
        let (mut p, mut q, mut r) = (p + 3, q0 + 2, r0 + 1);
        while p < pend {
            let i = li[p] as usize;
            let (l0, l1, l2) = (lx[p], lx[q], lx[r]);
            for c in 0..NRHS {
                x[i * NRHS + c] -= rfma(l2, y[2][c], rfma(l0, y[0][c], l1 * y[1][c]));
            }
            p += 1;
            q += 1;
            r += 1;
        }
    }
}

/// [`lchain`] for a chain of `len` columns; returns `len`.
#[inline(always)]
fn lchain_dispatch<const NRHS: usize, const FORM: u8>(
    l: &Factor,
    x: &mut Ws<f64>,
    j: usize,
    len: usize,
) -> usize {
    match len {
        1 => lchain::<NRHS, FORM, 1>(l, x, j),
        2 => lchain::<NRHS, FORM, 2>(l, x, j),
        _ => lchain::<NRHS, FORM, 3>(l, x, j),
    }
    len
}

fn lsolve<const NRHS: usize, const FORM: u8>(l: &Factor, x: &mut [f64]) {
    let n = l.n;
    let x = Ws::new(x);

    let mut j = 0usize;
    while j < n {
        /* find a chain of supernodes (up to j, j+1, and j+2) */
        j += lchain_dispatch::<NRHS, FORM>(l, x, j, lchain_len(l, j));
    }
}

/* ========================================================================= */
/* === L'x=b, DL'x=b ======================================================= */
/* ========================================================================= */

/// The number of columns, one to three, of the chain `ltsolve` takes at column
/// `j` going down: `j` and the columns before it whose pattern below them is
/// `j`'s (`t_cholmod_ltsolve_template.c`'s "find a chain of supernodes").
/// `four` is a solve of four right-hand sides at once, where a chain has at
/// most two columns: `LSOLVE(4)`'s missing third branch (`:656`), not a
/// shortcut, since rank 4 takes the two-column arm unconditionally upstream.
#[inline(always)]
fn ltchain_len(l: &Factor, j: i64, four: bool) -> usize {
    let li = Ws::new_ref(&l.i);
    let (lp, lnz) = (Ws::new_ref(&l.p), Ws::new_ref(&l.nz));
    let nzj = lnz[j];
    if j < 4 || nzj != lnz[j - 1] - 1 || li[lp[j - 1] + 1] != j {
        1
    } else if four || nzj != lnz[j - 2] - 2 || li[lp[j - 2] + 2] != j {
        2
    } else {
        3
    }
}

/// `ltsolve`'s step over the chain of `LEN` columns ending at column `j`.
#[inline(always)]
fn ltchain<const NRHS: usize, const FORM: u8, const LEN: usize>(
    l: &Factor,
    x: &mut Ws<f64>,
    j: i64,
) {
    let (lx, li) = (Ws::new_ref(&l.x), Ws::new_ref(&l.i));
    let (lp, lnz) = (Ws::new_ref(&l.p), Ws::new_ref(&l.nz));

    /* get the start, end, and length of column j */
    let p = lp[j];
    let nzj = lnz[j];
    let pend = p + nzj;

    if LEN == 1 {
        /* ---- solve with a single column of L ---- */
        let mut y = [0.0f64; NRHS];
        let d = lx[p];
        for c in 0..NRHS {
            y[c] = x[j * NRHS as i64 + c as i64];
            if FORM == LD {
                y[c] /= d;
            }
        }
        for q in p + 1..pend {
            let i = li[q];
            for c in 0..NRHS {
                y[c] = mulsub(y[c], lx[q], x[i * NRHS as i64 + c as i64]);
            }
        }
        for c in 0..NRHS {
            x[j * NRHS as i64 + c as i64] = if FORM == LL { y[c] / d } else { y[c] };
        }
    } else if LEN == 2 {
        /* ---- solve with a supernode of two columns of L ---- */
        let mut y = [[0.0f64; NRHS]; 2];
        let q0 = lp[j - 1];
        let d = [lx[p], lx[q0]];
        let t = lx[q0 + 1];
        for c in 0..NRHS {
            let (x0, x1) = (
                x[j * NRHS as i64 + c as i64],
                x[(j - 1) * NRHS as i64 + c as i64],
            );
            if FORM == LD {
                y[0][c] = x0 / d[0];
                y[1][c] = x1 / d[1];
            } else {
                y[0][c] = x0;
                y[1][c] = x1;
            }
        }
        let (mut p, mut q) = (p + 1, q0 + 2);
        while p < pend {
            let i = li[p];
            let (l0, l1) = (lx[p], lx[q]);
            for c in 0..NRHS {
                let xi = x[i * NRHS as i64 + c as i64];
                y[0][c] = mulsub(y[0][c], l0, xi);
                y[1][c] = mulsub(y[1][c], l1, xi);
            }
            p += 1;
            q += 1;
        }
        for c in 0..NRHS {
            if FORM == LL {
                y[0][c] /= d[0];
                y[1][c] = mulsub(y[1][c], t, y[0][c]) / d[1];
            } else {
                y[1][c] = mulsub(y[1][c], t, y[0][c]);
            }
            x[j * NRHS as i64 + c as i64] = y[0][c];
            x[(j - 1) * NRHS as i64 + c as i64] = y[1][c];
        }
    } else {
        /* ---- solve with a supernode of three columns of L ---- */
        let mut y = [[0.0f64; NRHS]; 3];
        let q0 = lp[j - 1];
        let r0 = lp[j - 2];
        let d = [lx[p], lx[q0], lx[r0]];
        let t = [lx[q0 + 1], lx[r0 + 1], lx[r0 + 2]];
        for c in 0..NRHS {
            let (x0, x1, x2) = (
                x[j * NRHS as i64 + c as i64],
                x[(j - 1) * NRHS as i64 + c as i64],
                x[(j - 2) * NRHS as i64 + c as i64],
            );
            if FORM == LD {
                y[0][c] = x0 / d[0];
                y[1][c] = x1 / d[1];
                y[2][c] = x2 / d[2];
            } else {
                y[0][c] = x0;
                y[1][c] = x1;
                y[2][c] = x2;
            }
        }
        let (mut p, mut q, mut r) = (p + 1, q0 + 2, r0 + 3);
        while p < pend {
            let i = li[p];
            let (l0, l1, l2) = (lx[p], lx[q], lx[r]);
            for c in 0..NRHS {
                let xi = x[i * NRHS as i64 + c as i64];
                y[0][c] = mulsub(y[0][c], l0, xi);
                y[1][c] = mulsub(y[1][c], l1, xi);
                y[2][c] = mulsub(y[2][c], l2, xi);
            }
            p += 1;
            q += 1;
            r += 1;
        }
        for c in 0..NRHS {
            if FORM == LL {
                y[0][c] /= d[0];
                y[1][c] = mulsub(y[1][c], t[0], y[0][c]) / d[1];
                y[2][c] = mulsub(mulsub(y[2][c], t[2], y[0][c]), t[1], y[1][c]) / d[2];
            } else {
                y[1][c] = mulsub(y[1][c], t[0], y[0][c]);
                y[2][c] -= rfma(t[2], y[0][c], t[1] * y[1][c]);
            }
            x[(j - 2) * NRHS as i64 + c as i64] = y[2][c];
            x[(j - 1) * NRHS as i64 + c as i64] = y[1][c];
            x[j * NRHS as i64 + c as i64] = y[0][c];
        }
    }
}

/// [`ltchain`] for a chain of `len` columns; returns `len`.
#[inline(always)]
fn ltchain_dispatch<const NRHS: usize, const FORM: u8>(
    l: &Factor,
    x: &mut Ws<f64>,
    j: i64,
    len: usize,
) -> usize {
    match len {
        1 => ltchain::<NRHS, FORM, 1>(l, x, j),
        2 => ltchain::<NRHS, FORM, 2>(l, x, j),
        _ => ltchain::<NRHS, FORM, 3>(l, x, j),
    }
    len
}

fn ltsolve<const NRHS: usize, const FORM: u8>(l: &Factor, x: &mut [f64]) {
    let n = l.n as i64;
    let x = Ws::new(x);

    let mut j = n - 1;
    while j >= 0 {
        /* find a chain of supernodes (up to j, j-1, and j-2) */
        j -= ltchain_dispatch::<NRHS, FORM>(l, x, j, ltchain_len(l, j, NRHS == 4)) as i64;
    }
}

/* ========================================================================= */
/* === Dx=b ================================================================ */
/* ========================================================================= */

/// `t_cholmod_solve_worker.c:52-109` — solve `Dx=b` for an `LDL'` factor,
/// where `D(k,k)` is `L(k,k)` and the unit diagonal of `L` is implicit.
fn dsolve(l: &Factor, x: &mut [f64], nrhs: usize) {
    let lx = Ws::new_ref(&l.x);
    let lp = Ws::new_ref(&l.p);
    let x = Ws::new(x);
    for k in 0..l.n {
        let d = lx[lp[k]];
        for p in k * nrhs..(k + 1) * nrhs {
            x[p] /= d;
        }
    }
}

/* ========================================================================= */
/* === the simplicial dispatch ============================================= */
/* ========================================================================= */

/// `t_cholmod_solve_worker.c:124-187` — pick the kernels for `sys` and the
/// factor's form. `x` holds the (already permuted, already transposed)
/// right-hand side on input and the solution on output.
fn simplicial_solver(sys: Sys, l: &Factor, x: &mut [f64], nk: usize) {
    if l.is_ll {
        /* The factorization is LL' */
        match sys {
            Sys::A | Sys::LDLt => {
                by_rank!(lsolve, LL, l, x, nk);
                by_rank!(ltsolve, LL, l, x, nk);
            }
            Sys::L | Sys::LD => by_rank!(lsolve, LL, l, x, nk),
            Sys::Lt | Sys::DLt => by_rank!(ltsolve, LL, l, x, nk),
            /* Dx=b returns silently for an LL' factor: D is the identity */
            _ => {}
        }
    } else {
        /* The factorization is LDL' */
        match sys {
            Sys::A | Sys::LDLt => {
                by_rank!(lsolve, UNIT, l, x, nk);
                by_rank!(ltsolve, LD, l, x, nk);
            }
            Sys::LD => by_rank!(lsolve, LD, l, x, nk),
            Sys::L => by_rank!(lsolve, UNIT, l, x, nk),
            Sys::Lt => by_rank!(ltsolve, UNIT, l, x, nk),
            Sys::DLt => by_rank!(ltsolve, LD, l, x, nk),
            Sys::D => dsolve(l, x, nk),
            _ => {}
        }
    }
}

/* ========================================================================= */
/* === the permutation apply =============================================== */
/* ========================================================================= */

/// `t_cholmod_psolve_worker.c:40-99` — `Y = B (P (1:n), k1:k2-1)`.
///
/// `perm` is `None` for the identity, which is what `cholmod_solve` passes
/// whenever `L->ordering == CHOLMOD_NATURAL` (`cholmod_solve.c:262-267`).
pub(super) fn perm(
    b: &[f64],
    p: Option<&[i64]>,
    k1: usize,
    ncols: usize,
    n: usize,
    nrhs: usize,
    y: &mut [f64],
) {
    let k2 = (k1 + ncols).min(nrhs);
    let (b, y) = (Ws::new_ref(b), Ws::new(y));
    for j in k1..k2 {
        let (dj, j2) = (n * j, n * (j - k1));
        for k in 0..n {
            y[k + j2] = b[pk(p, k) + dj];
        }
    }
}

/// `t_cholmod_psolve_worker.c:251-305` — `X (P (1:n), k1:k2-1) = Y`.
pub(super) fn iperm(
    y: &[f64],
    p: Option<&[i64]>,
    k1: usize,
    ncols: usize,
    n: usize,
    nrhs: usize,
    x: &mut [f64],
) {
    let k2 = (k1 + ncols).min(nrhs);
    let (y, x) = (Ws::new_ref(y), Ws::new(x));
    for j in k1..k2 {
        let (dj, j2) = (n * j, n * (j - k1));
        for k in 0..n {
            x[pk(p, k) + dj] = y[k + j2];
        }
    }
}

/// `t_cholmod_psolve_worker.c:443-503` — `Y = B (P (1:n), k1:k2-1)'`, the
/// array transpose that puts the block's right-hand sides next to each other.
/// Returns `nk`, the number of columns actually taken, which is what the
/// kernels see as `Y->nrow`.
fn ptrans(
    b: &[f64],
    p: Option<&[i64]>,
    k1: usize,
    ncols: usize,
    n: usize,
    nrhs: usize,
    y: &mut [f64],
) -> usize {
    let k2 = (k1 + ncols).min(nrhs);
    let nk = k2 - k1;
    let (b, y) = (Ws::new_ref(b), Ws::new(y));
    for j in k1..k2 {
        let (dj, j2) = (n * j, j - k1);
        for k in 0..n {
            y[j2 + k * nk] = b[pk(p, k) + dj];
        }
    }
    nk
}

/// `t_cholmod_psolve_worker.c:670-726` — `X (P (1:n), k1:k2-1) = Y'`.
fn iptrans(
    y: &[f64],
    p: Option<&[i64]>,
    k1: usize,
    ncols: usize,
    n: usize,
    nrhs: usize,
    x: &mut [f64],
) {
    let k2 = (k1 + ncols).min(nrhs);
    let nk = k2 - k1;
    let (y, x) = (Ws::new_ref(y), Ws::new(x));
    for j in k1..k2 {
        let (dj, j2) = (n * j, j - k1);
        for k in 0..n {
            x[pk(p, k) + dj] = y[j2 + k * nk];
        }
    }
}

/// `cholmod_solve.c:64` — `#define P(k) ((Perm == NULL) ? (k) : Perm [k])`.
#[inline(always)]
fn pk(p: Option<&[i64]>, k: usize) -> usize {
    match p {
        None => k,
        Some(p) => Ws::new_ref(p)[k] as usize,
    }
}

/* ========================================================================= */
/* === cholmod_solve ======================================================= */
/* ========================================================================= */

/// The workspace `cholmod_solve2` keeps across calls in `*Y_Handle`
/// (`cholmod_solve.c:757`), grown by `cholmod_ensure_dense`.
///
/// It belongs to the caller rather than to [`solve`] for the reason the port's
/// pre-flight gives about `Common->Iwork`: `gmm` issues 1486 solves per GLMM
/// fit, and a workspace rebuilt per call gives that cost back on every one.
#[derive(Default)]
pub struct SolveWork {
    y: Vec<f64>,
}

impl SolveWork {
    pub fn new() -> SolveWork {
        SolveWork::default()
    }

    fn ensure(&mut self, len: usize) -> &mut [f64] {
        if self.y.len() < len {
            self.y.resize(len, 0.0);
        }
        &mut self.y[..len]
    }
}

/// `cholmod_solve2`'s body for a dense `B` and a simplicial `L`
/// (`cholmod_solve.c:182-830`).
///
/// `b` is `n`-by-`nrhs` in column-major order with leading dimension `n`, and
/// `x` receives the solution in the same layout. They may not alias.
pub fn solve(
    sys: Sys,
    l: &Factor,
    b: &[f64],
    nrhs: usize,
    x: &mut [f64],
    work: &mut SolveWork,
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

    /* Perm is NULL — the identity — for every system that does not apply it,
     * and for a factor that was not permuted (cholmod_solve.c:262-267) */
    let perm_ = match sys {
        Sys::P | Sys::Pt | Sys::A if l.ordering != super::symbolic::Ordering::Natural => {
            Some(&l.perm[..])
        }
        _ => None,
    };

    match sys {
        Sys::P => {
            /* x = P*b */
            perm(b, perm_, 0, nrhs, n, nrhs, x);
        }
        Sys::Pt => {
            /* x = P'*b */
            iperm(b, perm_, 0, nrhs, n, nrhs, x);
        }
        _ => {
            /* solve using a simplicial LL' or LDL' factorization, up to four
             * columns of B at a time (cholmod_solve.c:732-825) */
            const NCOLS: usize = 4;
            let nr = NCOLS.max(nrhs);
            let y = work.ensure(nr * n);
            for k1 in (0..nrhs).step_by(NCOLS) {
                let nk = ptrans(b, perm_, k1, NCOLS, n, nrhs, y);
                simplicial_solver(sys, l, &mut y[..nk * n], nk);
                iptrans(y, perm_, k1, NCOLS, n, nrhs, x);
            }
        }
    }
    Ok(())
}

/* ========================================================================= */
/* === the solve on a reach ================================================ */
/* ========================================================================= */

/// No elimination-tree parent: the column is a root.
const NONE: usize = usize::MAX;

/// [`solve`]'s `Ax=b` for right-hand sides that are zero outside a few rows,
/// with `x` wanted only on a few rows.
///
/// After the fill-reducing permutation, the forward solve leaves every row
/// outside the elimination-tree ancestors of `b`'s rows at zero, and the
/// backward solve finds `x` on a row from that row's ancestors alone
/// (`struct(L(:,j))` lies on the path from `j` to its root). So both sweeps
/// need only the chains that meet the ancestors of the rows named to
/// [`ReachSolve::set_rows`], taken in [`solve`]'s order through the same chain
/// steps. A chain is never split: a chain's rounding is not that of its
/// columns taken one at a time, so one that meets the ancestors is run whole.
/// Every operation skipped adds or subtracts an exact zero, so each nonzero of
/// the result has the bits [`solve`] gives it; an exact zero can come out with
/// the other sign.
///
/// A right-hand side is solved on its own, through the rank-1 chain steps with
/// the chains of the rank [`solve`] would take it at: those differ only in
/// that a block of four right-hand sides has no three-column chains in
/// `ltsolve`, and each right-hand side of a block is computed independently of
/// the others.
pub struct ReachSolve<'a> {
    l: &'a Factor,
    /// the position of each original row after the permutation
    pinv: Vec<usize>,
    /// the elimination-tree parent of each column, [`NONE`] at a root
    parent: Vec<usize>,
    /// the first column of the `lsolve` chain holding each column; that
    /// chain's length, at its first column
    lhead: Vec<usize>,
    llen: Vec<u8>,
    /// the last column of the `ltsolve` chain holding each column, and that
    /// chain's length at its last column: `[0]` for a rank below four, `[1]`
    /// for rank four
    lthead: [Vec<usize>; 2],
    ltlen: [Vec<u8>; 2],
    mark: Vec<bool>,
    /// the ancestors of the rows named, ascending
    reach: Vec<usize>,
    /// the chains that meet them, in the order each sweep takes them
    lchains: Vec<usize>,
    ltchains: [Vec<usize>; 2],
    /// `x`, zero between solves
    x: Vec<f64>,
}

impl<'a> ReachSolve<'a> {
    pub fn new(l: &'a Factor) -> Result<ReachSolve<'a>, SolveError> {
        if !l.numeric {
            return Err(SolveError::Invalid("L is symbolic: factorize it first"));
        }
        let n = l.n;
        let mut pinv = vec![0usize; n];
        if l.ordering == super::symbolic::Ordering::Natural {
            for (k, v) in pinv.iter_mut().enumerate() {
                *v = k;
            }
        } else {
            for k in 0..n {
                pinv[l.perm[k] as usize] = k;
            }
        }
        let mut parent = vec![NONE; n];
        for (j, pj) in parent.iter_mut().enumerate() {
            let p = l.p[j] as usize;
            let pend = p + l.nz[j] as usize;
            for &i in &l.i[p + 1..pend] {
                *pj = (*pj).min(i as usize);
            }
        }
        let mut lhead = vec![0usize; n];
        let mut llen = vec![0u8; n];
        let mut j = 0usize;
        while j < n {
            let len = lchain_len(l, j);
            llen[j] = len as u8;
            lhead[j..j + len].fill(j);
            j += len;
        }
        let mut lthead = [vec![0usize; n], vec![0usize; n]];
        let mut ltlen = [vec![0u8; n], vec![0u8; n]];
        for (c, four) in [false, true].into_iter().enumerate() {
            let mut j = n as i64 - 1;
            while j >= 0 {
                let len = ltchain_len(l, j, four);
                let ju = j as usize;
                ltlen[c][ju] = len as u8;
                lthead[c][ju + 1 - len..=ju].fill(ju);
                j -= len as i64;
            }
        }
        Ok(ReachSolve {
            l,
            pinv,
            parent,
            lhead,
            llen,
            lthead,
            ltlen,
            mark: vec![false; n],
            reach: Vec::new(),
            lchains: Vec::new(),
            ltchains: [Vec::new(), Vec::new()],
            x: vec![0.0; n],
        })
    }

    /// Names the rows the next solves touch: every row a right-hand side is
    /// nonzero on and every row `x` is read at must be among them.
    pub fn set_rows(&mut self, rows: &[usize]) {
        let ReachSolve {
            pinv,
            parent,
            lhead,
            lthead,
            mark,
            reach,
            lchains,
            ltchains,
            ..
        } = self;
        reach.clear();
        for &r in rows {
            let mut k = pinv[r];
            while k != NONE && !mark[k] {
                mark[k] = true;
                reach.push(k);
                k = parent[k];
            }
        }
        reach.sort_unstable();
        for &k in reach.iter() {
            mark[k] = false;
        }
        lchains.clear();
        for &k in reach.iter() {
            if lchains.last() != Some(&lhead[k]) {
                lchains.push(lhead[k]);
            }
        }
        for (chains, head) in ltchains.iter_mut().zip(lthead.iter()) {
            chains.clear();
            for &k in reach.iter() {
                if chains.last() != Some(&head[k]) {
                    chains.push(head[k]);
                }
            }
            chains.reverse();
        }
    }

    /// `x = A⁻¹ b` for the `b` with values `bx` at the original rows `bi`,
    /// read at the original rows `read` into `out`. `four` says the right-hand
    /// side is one of a block of four that [`solve`] takes together.
    pub fn solve_a(&mut self, bi: &[i64], bx: &[f64], four: bool, read: &[usize], out: &mut [f64]) {
        let ReachSolve {
            l,
            pinv,
            llen,
            ltlen,
            lchains,
            ltchains,
            x,
            ..
        } = self;
        let l: &Factor = l;
        let x = Ws::new(x);
        for (&r, &v) in bi.iter().zip(bx) {
            x[pinv[r as usize]] = v;
        }
        let c = four as usize;
        if l.is_ll {
            for &h in lchains.iter() {
                lchain_dispatch::<1, LL>(l, x, h, llen[h] as usize);
            }
            for &h in ltchains[c].iter() {
                ltchain_dispatch::<1, LL>(l, x, h as i64, ltlen[c][h] as usize);
            }
        } else {
            for &h in lchains.iter() {
                lchain_dispatch::<1, UNIT>(l, x, h, llen[h] as usize);
            }
            for &h in ltchains[c].iter() {
                ltchain_dispatch::<1, LD>(l, x, h as i64, ltlen[c][h] as usize);
            }
        }
        for (o, &r) in out.iter_mut().zip(read) {
            *o = x[pinv[r]];
        }
        for &h in lchains.iter() {
            for t in 0..llen[h] as usize {
                x[h + t] = 0.0;
            }
        }
        for &h in ltchains[c].iter() {
            for t in 0..ltlen[c][h] as usize {
                x[h - t] = 0.0;
            }
        }
    }
}

/// `cholmod_spsolve (CHOLMOD_L, L, B)` for a simplicial `L`: `X = L \ B`,
/// with no permutation, for the sparse `B` of `n` rows held as CSC
/// (`bp`, `bi`, `bx`), returned as CSC with each column's nonzeros in
/// ascending row order and its exact zeros dropped
/// (`t_cholmod_spsolve_worker.c`). `cholmod_spsolve` scatters four columns
/// into a dense block, solves it whole and gathers the block back; here each
/// column runs on the reach of its rows, which [`ReachSolve`] shows leaves
/// every nonzero with the block solve's bits, since `lsolve` takes the same
/// chains at every rank and each right-hand side of a block independently.
/// A row stored twice in a column takes the later value, as the scatter's
/// assignment does. The columns are independent, so when their reaches can
/// add up to enough work, runs of them are solved on the pool's threads,
/// each with its own workspace.
#[allow(clippy::type_complexity)]
pub fn spsolve_l(
    l: &Factor,
    bp: &[i64],
    bi: &[i64],
    bx: &[f64],
) -> Result<(Vec<i64>, Vec<i64>, Vec<f64>), SolveError> {
    use rayon::prelude::*;

    let rs = ReachSolve::new(l)?;
    let n = l.n;
    let ncol = bp.len().saturating_sub(1);
    if bi.len() != bx.len() || bp.last().is_some_and(|&e| e as usize > bi.len()) {
        return Err(SolveError::Invalid("B's arrays do not agree"));
    }
    if bi.iter().any(|&i| i < 0 || i as usize >= n) {
        return Err(SolveError::Invalid("a row of B is outside L"));
    }
    /* a column's reach is at most its deepest row's path to the root: run
     * in parallel only when those paths add up to enough work */
    let mut depth = vec![1u64; n];
    for k in (0..n).rev() {
        if rs.parent[k] != NONE {
            depth[k] = depth[rs.parent[k]] + 1;
        }
    }
    let work: u64 = (0..ncol)
        .map(|c| {
            bi[bp[c] as usize..bp[c + 1] as usize]
                .iter()
                .map(|&r| depth[r as usize])
                .max()
                .unwrap_or(0)
        })
        .sum();
    let nrun = if work >= 1 << 16 {
        (rayon::current_num_threads() * 4).min(ncol / 32).max(1)
    } else {
        1
    };
    let edges: Vec<usize> = (0..=nrun).map(|r| r * ncol / nrun).collect();
    let runs: Vec<(Vec<i64>, Vec<i64>, Vec<f64>)> = (0..nrun)
        .into_par_iter()
        .map(|r| spsolve_l_run(&rs, bp, bi, bx, edges[r]..edges[r + 1]))
        .collect();
    let nnz: usize = runs.iter().map(|(_, i, _)| i.len()).sum();
    let mut xp = Vec::with_capacity(ncol + 1);
    let mut xi = Vec::with_capacity(nnz);
    let mut xx = Vec::with_capacity(nnz);
    xp.push(0i64);
    for (cp, ci, cx) in runs {
        let base = xi.len() as i64;
        xp.extend(cp.iter().map(|&e| base + e));
        xi.extend_from_slice(&ci);
        xx.extend_from_slice(&cx);
    }
    Ok((xp, xi, xx))
}

/// [`spsolve_l`] on the columns `cols` of `B`: each column's end offset in
/// the run's own arrays, then its rows and values.
fn spsolve_l_run(
    rs: &ReachSolve<'_>,
    bp: &[i64],
    bi: &[i64],
    bx: &[f64],
    cols: Range<usize>,
) -> (Vec<i64>, Vec<i64>, Vec<f64>) {
    let l = rs.l;
    let n = l.n;
    let (parent, lhead, llen) = (&rs.parent, &rs.lhead, &rs.llen);
    let mut mark = vec![false; n];
    let mut reach = Vec::new();
    let mut lchains = Vec::new();
    let mut x = vec![0.0f64; n];
    let mut xp = Vec::with_capacity(cols.len());
    let mut xi = Vec::new();
    let mut xx = Vec::new();
    for c in cols {
        let (q0, q1) = (bp[c] as usize, bp[c + 1] as usize);
        reach.clear();
        for &r in &bi[q0..q1] {
            let mut k = r as usize;
            while k != NONE && !mark[k] {
                mark[k] = true;
                reach.push(k);
                k = parent[k];
            }
        }
        reach.sort_unstable();
        for &k in reach.iter() {
            mark[k] = false;
        }
        lchains.clear();
        for &k in reach.iter() {
            if lchains.last() != Some(&lhead[k]) {
                lchains.push(lhead[k]);
            }
        }
        let xw = Ws::new(&mut x);
        for (&r, &v) in bi[q0..q1].iter().zip(&bx[q0..q1]) {
            xw[r] = v;
        }
        if l.is_ll {
            for &h in lchains.iter() {
                lchain_dispatch::<1, LL>(l, xw, h, llen[h] as usize);
            }
        } else {
            for &h in lchains.iter() {
                lchain_dispatch::<1, UNIT>(l, xw, h, llen[h] as usize);
            }
        }
        for &k in reach.iter() {
            let v = xw[k];
            if v != 0.0 {
                xi.push(k as i64);
                xx.push(v);
            }
        }
        for &h in lchains.iter() {
            for t in 0..llen[h] as usize {
                xw[h + t] = 0.0;
            }
        }
        xp.push(xi.len() as i64);
    }
    (xp, xi, xx)
}

/* ========================================================================= */
/* === tests =============================================================== */
/* ========================================================================= */

#[cfg(test)]
mod tests {
    use super::super::symbolic::{analyze_sparse, Method, Ordering, Sparse};
    use super::super::testcorpus::spd_triangle;
    use super::super::ws::{columns_are_sorted, Work};
    use super::super::{numeric, testcorpus};
    use super::*;

    fn factor(n: usize, edges: &[(usize, usize)], ll: bool) -> Factor {
        factor_by(n, edges, ll, Ordering::Amd)
    }

    fn factor_by(n: usize, edges: &[(usize, usize)], ll: bool, ord: Ordering) -> Factor {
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
        let mut work = Work::new(n);
        let s = analyze_sparse(
            &a,
            Method::Pinned(ord),
            super::super::amd::IntWidth::I64,
            &mut work,
        )
        .unwrap();
        let mut l = Factor::from_symbolic(s);
        let params = numeric::Params {
            final_ll: ll,
            ..numeric::Params::default()
        };
        let mut w = Work::new(n);
        numeric::factorize(&a, 0.0, &mut l, &params, &mut w).unwrap();
        l
    }

    fn matvec(n: usize, p: &[i64], i: &[i64], v: &[f64], x: &[f64], nrhs: usize) -> Vec<f64> {
        let mut out = vec![0.0; n * nrhs];
        for j in 0..n {
            for q in p[j] as usize..p[j + 1] as usize {
                let r = i[q] as usize;
                for c in 0..nrhs {
                    out[j + c * n] += v[q] * x[r + c * n];
                    if r != j {
                        out[r + c * n] += v[q] * x[j + c * n];
                    }
                }
            }
        }
        out
    }

    fn rhs(n: usize, nrhs: usize) -> Vec<f64> {
        let mut b = vec![0.0; n * nrhs];
        let mut s = 0x2545_f491_4f6c_dd1du64;
        for v in b.iter_mut() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *v = (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
        }
        b
    }

    #[test]
    fn solving_reproduces_the_right_hand_side() {
        for (name, n, edges) in testcorpus::corpus() {
            for ll in [false, true] {
                let (p, i, v) = spd_triangle(n, &edges, false);
                let l = factor(n, &edges, ll);
                for nrhs in 1..=9 {
                    let b = rhs(n, nrhs);
                    let mut x = vec![0.0; n * nrhs];
                    let mut w = SolveWork::new();
                    solve(Sys::A, &l, &b, nrhs, &mut x, &mut w).unwrap();
                    let ax = matvec(n, &p, &i, &v, &x, nrhs);
                    let err = ax
                        .iter()
                        .zip(&b)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f64, f64::max);
                    assert!(err < 1e-9, "{name} ll={ll} nrhs={nrhs}: residual {err:e}");
                }
            }
        }
    }

    #[test]
    fn the_pieces_compose_into_the_whole_solve() {
        for (name, n, edges) in testcorpus::corpus() {
            for ll in [false, true] {
                let l = factor(n, &edges, ll);
                for nrhs in [1usize, 3, 5] {
                    let b = rhs(n, nrhs);
                    let mut want = vec![0.0; n * nrhs];
                    let mut w = SolveWork::new();
                    solve(Sys::A, &l, &b, nrhs, &mut want, &mut w).unwrap();

                    /* x = P' (L' \ (D \ (L \ (P b)))) */
                    let mut t = vec![0.0; n * nrhs];
                    let mut u = vec![0.0; n * nrhs];
                    solve(Sys::P, &l, &b, nrhs, &mut t, &mut w).unwrap();
                    solve(Sys::L, &l, &t, nrhs, &mut u, &mut w).unwrap();
                    solve(Sys::D, &l, &u, nrhs, &mut t, &mut w).unwrap();
                    if l.is_ll {
                        t.copy_from_slice(&u);
                    }
                    solve(Sys::Lt, &l, &t, nrhs, &mut u, &mut w).unwrap();
                    solve(Sys::Pt, &l, &u, nrhs, &mut t, &mut w).unwrap();
                    assert_eq!(t, want, "{name} ll={ll} nrhs={nrhs}");
                }
            }
        }
    }

    /// Each column of `b` zero outside a few rows: `k` rows per column drawn
    /// from a window, so the rows of one column are near each other in the
    /// original order as a random-effects level's are.
    fn sparse_rhs(n: usize, nrhs: usize, k: usize, seed: u64) -> Vec<f64> {
        let mut rng = testcorpus::Lcg(seed);
        let mut b = vec![0.0; n * nrhs];
        let w = (4 * k).min(n);
        for c in 0..nrhs {
            let lo = rng.below(n - w + 1);
            for _ in 0..k {
                let r = lo + rng.below(w);
                b[r + c * n] = (rng.next_u32() as f64 / u32::MAX as f64) - 0.5;
            }
        }
        b
    }

    /// Copies of a six-column gadget whose factor under the natural ordering
    /// has a two-column `lsolve` chain, which the corpus's fill-reducing
    /// orderings never produce: cliques on `{x, y, z, b}` and `{w, z, c}`, so
    /// `x` and `y` share their pattern below `y` while `z`, the parent of both
    /// `y` and `w`, carries the extra row `c`.
    fn two_chain_gadgets(copies: usize) -> (usize, Vec<(usize, usize)>) {
        let mut e = Vec::new();
        for g in 0..copies {
            let [x, y, w, z, b, c] = [0, 1, 2, 3, 4, 5].map(|k| 6 * g + k);
            for (u, v) in [
                (x, y),
                (x, z),
                (x, b),
                (y, z),
                (y, b),
                (z, b),
                (w, z),
                (w, c),
                (z, c),
            ] {
                e.push((u, v));
            }
            if g > 0 {
                e.push((c - 6, c));
            }
        }
        (6 * copies, e)
    }

    #[test]
    fn the_reach_solve_is_the_solve_on_the_rows_read() {
        /* chains of each length met, in lsolve and in ltsolve below and at rank four */
        let mut seen = [[false; 4]; 3];
        let mut cases: Vec<(&str, usize, Vec<(usize, usize)>, Ordering)> = testcorpus::corpus()
            .into_iter()
            .map(|(name, n, e)| (name, n, e, Ordering::Amd))
            .collect();
        let (gn, ge) = two_chain_gadgets(7);
        cases.push(("two-chain gadgets", gn, ge.clone(), Ordering::Natural));
        cases.push(("two-chain gadgets, amd", gn, ge, Ordering::Amd));
        for (name, n, edges, ord) in cases {
            if n == 0 {
                continue;
            }
            for ll in [false, true] {
                let l = factor_by(n, &edges, ll, ord);
                let mut rs = ReachSolve::new(&l).unwrap();
                for j in 0..n {
                    for (k, len) in [rs.llen[j], rs.ltlen[0][j], rs.ltlen[1][j]]
                        .into_iter()
                        .enumerate()
                    {
                        if len > 0 {
                            seen[k][len as usize] = true;
                        }
                    }
                }
                for (t, nrhs) in [1usize, 2, 3, 4, 5, 6, 8].into_iter().enumerate() {
                    for k in [1usize, 2, 5] {
                        let b = sparse_rhs(n, nrhs, k, 0x51 + t as u64 * 7 + k as u64);
                        let mut want = vec![0.0; n * nrhs];
                        let mut w = SolveWork::new();
                        solve(Sys::A, &l, &b, nrhs, &mut want, &mut w).unwrap();
                        /* the rows of b, and as many again read elsewhere */
                        let mut rows: Vec<usize> = (0..n * nrhs)
                            .filter(|&q| b[q] != 0.0)
                            .map(|q| q % n)
                            .collect();
                        let mut rng = testcorpus::Lcg(0x77 + t as u64);
                        for _ in 0..rows.len().max(1) {
                            rows.push(rng.below(n));
                        }
                        rows.sort_unstable();
                        rows.dedup();
                        rs.set_rows(&rows);
                        let mut out = vec![0.0; rows.len()];
                        for c in 0..nrhs {
                            let col = &b[c * n..(c + 1) * n];
                            let bi: Vec<i64> = (0..n)
                                .filter(|&r| col[r] != 0.0)
                                .map(|r| r as i64)
                                .collect();
                            let bx: Vec<f64> = bi.iter().map(|&r| col[r as usize]).collect();
                            let four = nrhs - (c / 4) * 4 >= 4;
                            rs.solve_a(&bi, &bx, four, &rows, &mut out);
                            for (&r, &o) in rows.iter().zip(&out) {
                                let x = want[r + c * n];
                                assert!(
                                    o == x,
                                    "{name} ll={ll} nrhs={nrhs} k={k} column {c} row {r}: {o:e} != {x:e}"
                                );
                            }
                        }
                        assert!(rs.x.iter().all(|&v| v == 0.0), "{name}: x not cleared");
                    }
                }
            }
        }
        assert_eq!(
            seen,
            [
                [false, true, true, true],
                [false, true, true, true],
                [false, true, true, false]
            ]
        );
    }

    #[test]
    fn the_sparse_l_solve_is_the_block_solve_without_its_zeros() {
        let mut cases: Vec<(&str, usize, Vec<(usize, usize)>, Ordering)> = testcorpus::corpus()
            .into_iter()
            .map(|(name, n, e)| (name, n, e, Ordering::Amd))
            .collect();
        let (gn, ge) = two_chain_gadgets(7);
        cases.push(("two-chain gadgets", gn, ge.clone(), Ordering::Natural));
        cases.push(("two-chain gadgets, amd", gn, ge, Ordering::Amd));
        for (name, n, edges, ord) in cases {
            if n == 0 {
                continue;
            }
            for ll in [false, true] {
                let l = factor_by(n, &edges, ll, ord);
                for (t, nrhs) in [1usize, 3, 4, 6, 9].into_iter().enumerate() {
                    for k in [1usize, 2, 5] {
                        let b = sparse_rhs(n, nrhs, k, 0x93 + t as u64 * 5 + k as u64);
                        let mut want = vec![0.0; n * nrhs];
                        let mut w = SolveWork::new();
                        for k1 in (0..nrhs).step_by(4) {
                            let nk = 4.min(nrhs - k1);
                            solve(
                                Sys::L,
                                &l,
                                &b[k1 * n..(k1 + nk) * n],
                                nk,
                                &mut want[k1 * n..(k1 + nk) * n],
                                &mut w,
                            )
                            .unwrap();
                        }
                        let mut bp = vec![0i64];
                        let (mut bi, mut bx) = (Vec::new(), Vec::new());
                        for c in 0..nrhs {
                            for r in 0..n {
                                if b[r + c * n] != 0.0 {
                                    bi.push(r as i64);
                                    bx.push(b[r + c * n]);
                                }
                            }
                            bp.push(bi.len() as i64);
                        }
                        let (xp, xi, xx) = spsolve_l(&l, &bp, &bi, &bx).unwrap();
                        for c in 0..nrhs {
                            let got: Vec<(i64, u64)> = (xp[c] as usize..xp[c + 1] as usize)
                                .map(|q| (xi[q], xx[q].to_bits()))
                                .collect();
                            let exp: Vec<(i64, u64)> = (0..n)
                                .filter(|&r| want[r + c * n] != 0.0)
                                .map(|r| (r as i64, want[r + c * n].to_bits()))
                                .collect();
                            assert_eq!(got, exp, "{name} ll={ll} nrhs={nrhs} k={k} column {c}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_permutation_solves_are_inverses() {
        for (name, n, edges) in testcorpus::corpus() {
            let l = factor(n, &edges, false);
            let b = rhs(n, 3);
            let mut t = vec![0.0; n * 3];
            let mut u = vec![0.0; n * 3];
            let mut w = SolveWork::new();
            solve(Sys::P, &l, &b, 3, &mut t, &mut w).unwrap();
            solve(Sys::Pt, &l, &t, 3, &mut u, &mut w).unwrap();
            assert_eq!(u, b, "{name}");
        }
    }

    #[test]
    fn a_symbolic_factor_is_rejected() {
        let (p, i, x) = spd_triangle(4, &[(0, 1), (1, 2), (2, 3)], false);
        let a = Sparse {
            nrow: 4,
            n: 4,
            p: p.clone().into(),
            i: i.clone().into(),
            x: x.into(),
            numeric: true,
            stype: 1,
            sorted: columns_are_sorted(4, &p, &i),
        };
        let s = analyze_sparse(
            &a,
            Method::Pinned(Ordering::Amd),
            super::super::amd::IntWidth::I64,
            &mut Work::new(4),
        )
        .unwrap();
        let l = Factor::from_symbolic(s);
        let mut w = SolveWork::new();
        assert!(solve(Sys::A, &l, &[0.0; 4], 1, &mut [0.0; 4], &mut w).is_err());
    }
}
