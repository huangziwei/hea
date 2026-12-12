//! quantreg's `rqfnb` (rqfnb.f, quantreg 6.1, GPL >= 2): Portnoy and
//! Koenker's Frisch-Newton interior point method for a regression quantile,
//! `lpfnb`'s primal-dual predictor-corrector iterations on the bounded dual
//! `max c'x  s.t.  A x = b, 0 <= x <= u`.
//!
//! `stepy` forms `A diag(d) A'` as the `n` rank-one `DSYR('U')` updates R's
//! BLAS makes (Accelerate fuses each entry: `fma(alpha*x(i), x(j), a(i,j))`),
//! as one pass over the observations, then factors it with R's LAPACK
//! `DPOTRF` and solves with two `DTRSM`s (`DPOSV`, `DPOTRS`). The other BLAS
//! calls go to the vendor library, on work vectors laid out where R's
//! `.Fortran` puts them, since `ddot` rounds by its operands' addresses.
//! Products R's arm64 build of quantreg contracts into multiply-adds are
//! [`rfma`]; `dmin1`/`dmax1` are `fminnm`/`fmaxnm`, which `f64::min` and
//! `f64::max` compile to there.

use crate::lapack::blas::{daxpy, dcopy, ddot, dgemv, dswap, dtrsm};
use crate::lapack::chol::dpotrf_u;
use crate::nmath::util::rfma;
use crate::ralign::RVec;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

const BIG: f64 = 1.0e20;
const MAXIT: i32 = 500;

/// What `rq.fit.fnb` reads back: `wp[1:p]`, `nit` and `info`.
pub struct Rqfnb {
    pub y: Vec<f64>,
    pub nit: [i32; 3],
    pub info: i32,
}

/// Tile rows and columns of `stepy`'s accumulation of `A diag(d) A'`.
const TR: usize = 8;
const TC: usize = 4;
/// Bytes of `t(x)` per block of observations: a block stays in the level-1
/// cache while every tile passes over it.
const OBS_BLOCK_BYTES: usize = 64 * 1024;
/// Zeros past `t(x)`, which the last observation's tiles read beyond `p`.
const A_PAD: usize = TR;

/// One `R x TC` tile (rows `r0..`, columns `c0..`) of the scratch `scr`
/// (leading dimension `ld`) advanced over the observations `i0..i1`: each
/// entry's chain `fma(d[i]*a[r,i], a[c,i], .)` in observation order, the
/// rounding of `n` `DSYR('U')` calls. Rows or columns past `p` read the next
/// column (or the padding) into entries that are never kept.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn tile<const R: usize>(
    a: &[f64],
    d: &[f64],
    p: usize,
    i0: usize,
    i1: usize,
    r0: usize,
    c0: usize,
    scr: &mut [f64],
    ld: usize,
) {
    let mut acc = [[0.0f64; R]; TC];
    for (cc, col) in acc.iter_mut().enumerate() {
        let o = (c0 + cc) * ld + r0;
        col.copy_from_slice(&scr[o..o + R]);
    }
    for i in i0..i1 {
        let base = i * p;
        let di = d[i];
        let rows: &[f64; R] = a[base + r0..base + r0 + R].try_into().unwrap();
        let cols: &[f64; TC] = a[base + c0..base + c0 + TC].try_into().unwrap();
        let mut ax = [0.0f64; R];
        for r in 0..R {
            ax[r] = di * rows[r];
        }
        for cc in 0..TC {
            let xc = cols[cc];
            for r in 0..R {
                acc[cc][r] = rfma(ax[r], xc, acc[cc][r]);
            }
        }
    }
    for (cc, col) in acc.iter().enumerate() {
        let o = (c0 + cc) * ld + r0;
        scr[o..o + R].copy_from_slice(col);
    }
}

/// `stepy(n, p, a, d, b, ada, info)`: `ada = A diag(d) A'` in its upper
/// triangle, then `DPOSV('U')` on `b`, leaving the factor in `ada`. `a`
/// holds `t(x)` followed by [`A_PAD`] zeros.
unsafe fn stepy(
    n: usize,
    p: usize,
    a: &[f64],
    d: &[f64],
    b: *mut f64,
    ada: &mut [f64],
    scr: &mut [f64],
) -> i32 {
    let ld = p.div_ceil(2) * 2;
    scr.fill(0.0);
    let nb = (OBS_BLOCK_BYTES / 8 / p.max(1)).max(16);
    let mut i0 = 0;
    while i0 < n {
        let i1 = (i0 + nb).min(n);
        for c0 in (0..p).step_by(TC) {
            let rows = (c0 + TC).min(p);
            let mut r0 = 0;
            while r0 < rows {
                let rem = rows - r0;
                let r = if rem >= TR { TR } else { rem.div_ceil(2) * 2 };
                match r {
                    8 => tile::<8>(a, d, p, i0, i1, r0, c0, scr, ld),
                    6 => tile::<6>(a, d, p, i0, i1, r0, c0, scr, ld),
                    4 => tile::<4>(a, d, p, i0, i1, r0, c0, scr, ld),
                    _ => tile::<2>(a, d, p, i0, i1, r0, c0, scr, ld),
                }
                r0 += r;
            }
        }
        i0 = i1;
    }
    ada.fill(0.0);
    for c in 0..p {
        ada[c * p..c * p + c + 1].copy_from_slice(&scr[c * ld..c * ld + c + 1]);
    }
    let pi = p as i32;
    let info = dpotrf_u(pi, ada.as_mut_ptr(), pi);
    if info != 0 {
        return info;
    }
    dpotrs(p, ada, b);
    0
}

/// `DPOTRS('U', p, 1, ada, p, b, p, info)`.
unsafe fn dpotrs(p: usize, ada: &[f64], b: *mut f64) {
    let pi = p as i32;
    dtrsm(b'L', b'U', b'T', b'N', pi, 1, 1.0, ada.as_ptr(), pi, b, pi);
    dtrsm(b'L', b'U', b'N', b'N', pi, 1, 1.0, ada.as_ptr(), pi, b, pi);
}

/// Lanes of the step-length minima: `fminnm` is commutative and
/// associative, NaNs included, so split minima equal the Fortran's running
/// one.
const L: usize = 4;
/// Elements per chunk of the elementwise passes, and the length from which
/// the chunks run on the thread pool; each element is independent of the
/// others and the minima fold in any order.
const CHUNK: usize = 1 << 14;
const PAR_N: usize = 1 << 16;

/// The step length's candidates of one element: `-x/dx` when `dx < 0` or
/// `-s/ds` when `ds < 0` (primal; `ds = -dx`, so at most one holds), and
/// `-z/dz`, `-w/dw` (dual), else `big`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn candidates(x: f64, s: f64, z: f64, w: f64, dx: f64, ds: f64, dz: f64, dw: f64) -> (f64, f64) {
    let neg = dx < 0.0;
    let cp = if neg || ds < 0.0 {
        (if neg { -x } else { -s }) / (if neg { dx } else { ds })
    } else {
        BIG
    };
    let cz = if dz < 0.0 { -z / dz } else { BIG };
    let cw = if dw < 0.0 { -w / dw } else { BIG };
    (cp, cz.min(cw))
}

/// Runs `f` over chunks of the four vectors `v1..v4` (each handed its
/// offset), on the thread pool from [`PAR_N`] elements, and folds the
/// chunks' minima.
fn over_chunks4<F>(
    v1: &mut [f64],
    v2: &mut [f64],
    v3: &mut [f64],
    v4: &mut [f64],
    f: F,
) -> (f64, f64)
where
    F: Fn(usize, &mut [f64], &mut [f64], &mut [f64], &mut [f64]) -> (f64, f64) + Sync + Send,
{
    if v1.len() >= PAR_N {
        v1.par_chunks_mut(CHUNK)
            .zip(v2.par_chunks_mut(CHUNK))
            .zip(v3.par_chunks_mut(CHUNK))
            .zip(v4.par_chunks_mut(CHUNK))
            .enumerate()
            .map(|(k, (((a, b), c), e))| f(k * CHUNK, a, b, c, e))
            .reduce(|| (BIG, BIG), |p, q| (p.0.min(q.0), p.1.min(q.1)))
    } else {
        f(0, v1, v2, v3, v4)
    }
}

/// `d = 1/(z/x + w/s)`, `ds = z - w`, `dz = d ds`.
fn scaling(
    x: &[f64],
    s: &[f64],
    z: &[f64],
    w: &[f64],
    d: &mut [f64],
    ds: &mut [f64],
    dz: &mut [f64],
) {
    let body = |o: usize, d: &mut [f64], ds: &mut [f64], dz: &mut [f64]| {
        let m = d.len();
        let (x, s, z, w) = (&x[o..o + m], &s[o..o + m], &z[o..o + m], &w[o..o + m]);
        for j in 0..m {
            let dj = 1.0 / (z[j] / x[j] + w[j] / s[j]);
            let dsj = z[j] - w[j];
            d[j] = dj;
            ds[j] = dsj;
            dz[j] = dj * dsj;
        }
    };
    if d.len() >= PAR_N {
        d.par_chunks_mut(CHUNK)
            .zip(ds.par_chunks_mut(CHUNK))
            .zip(dz.par_chunks_mut(CHUNK))
            .enumerate()
            .for_each(|(k, ((a, b), c))| body(k * CHUNK, a, b, c));
    } else {
        body(0, d, ds, dz);
    }
}

/// The affine-scaling directions of one element from `d` and `ds = A'dy -
/// (z - w)`: `dx = d ds`, `ds = -dx`, `dz`, `dw`, and its step candidates.
#[inline(always)]
fn affine_one(d: f64, x: f64, s: f64, z: f64, w: f64, ds: f64) -> ([f64; 4], (f64, f64)) {
    let dx = d * ds;
    let ds = -dx;
    let dz = -z * (dx / x + 1.0);
    let dw = -w * (ds / s + 1.0);
    ([dx, ds, dz, dw], candidates(x, s, z, w, dx, ds, dz, dw))
}

/// The affine-scaling directions `dx`, `ds`, `dz`, `dw` ([`affine_one`])
/// and the largest steps keeping `x`, `s` and `z`, `w` non-negative (from
/// `big`).
#[allow(clippy::too_many_arguments)]
fn affine_directions(
    d: &[f64],
    x: &[f64],
    s: &[f64],
    z: &[f64],
    w: &[f64],
    dx: &mut [f64],
    ds: &mut [f64],
    dz: &mut [f64],
    dw: &mut [f64],
) -> (f64, f64) {
    over_chunks4(dx, ds, dz, dw, |o, dx, ds, dz, dw| {
        let m = dx.len();
        let (d, x, s, z, w) = (
            &d[o..o + m],
            &x[o..o + m],
            &s[o..o + m],
            &z[o..o + m],
            &w[o..o + m],
        );
        let (ds, dz, dw) = (&mut ds[..m], &mut dz[..m], &mut dw[..m]);
        let (mut mp, mut md) = ([BIG; L], [BIG; L]);
        let full = m - m % L;
        for j0 in (0..full).step_by(L) {
            for k in 0..L {
                let j = j0 + k;
                let (v, (cp, cd)) = affine_one(d[j], x[j], s[j], z[j], w[j], ds[j]);
                dx[j] = v[0];
                ds[j] = v[1];
                dz[j] = v[2];
                dw[j] = v[3];
                mp[k] = mp[k].min(cp);
                md[k] = md[k].min(cd);
            }
        }
        for j in full..m {
            let (v, (cp, cd)) = affine_one(d[j], x[j], s[j], z[j], w[j], ds[j]);
            dx[j] = v[0];
            ds[j] = v[1];
            dz[j] = v[2];
            dw[j] = v[3];
            mp[0] = mp[0].min(cp);
            md[0] = md[0].min(cd);
        }
        fold_lanes(mp, md)
    })
}

/// The two minima's lanes folded.
#[inline(always)]
fn fold_lanes(mp: [f64; L], md: [f64; L]) -> (f64, f64) {
    (
        mp.iter().fold(BIG, |a, &v| a.min(v)),
        md.iter().fold(BIG, |a, &v| a.min(v)),
    )
}

/// The corrector's right-hand side `dr = d (mu (1/s - 1/x) + dx dz/x -
/// ds dw/s)`, its first product fused as R's build contracts it.
#[allow(clippy::too_many_arguments)]
fn corrector_rhs(
    mu: f64,
    d: &[f64],
    x: &[f64],
    s: &[f64],
    dx: &[f64],
    ds: &[f64],
    dz: &[f64],
    dw: &[f64],
    dr: &mut [f64],
) {
    let body = |o: usize, dr: &mut [f64]| {
        let m = dr.len();
        let (d, x, s) = (&d[o..o + m], &x[o..o + m], &s[o..o + m]);
        let (dx, ds, dz, dw) = (&dx[o..o + m], &ds[o..o + m], &dz[o..o + m], &dw[o..o + m]);
        for j in 0..m {
            let q = rfma(1.0 / s[j] - 1.0 / x[j], mu, dx[j] * dz[j] / x[j]);
            dr[j] = d[j] * (q - ds[j] * dw[j] / s[j]);
        }
    };
    if dr.len() >= PAR_N {
        dr.par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(|(k, c)| body(k * CHUNK, c));
    } else {
        body(0, dr);
    }
}

/// The corrector's directions of one element from `u = A'dy` and `dr`,
/// `dz`, `dw` with the previous directions' products fused into their
/// numerators as R's build contracts them, and its step candidates.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn corrector_one(
    mu: f64,
    d: f64,
    u: f64,
    dr: f64,
    x: f64,
    s: f64,
    z: f64,
    w: f64,
    old: [f64; 4],
) -> ([f64; 4], (f64, f64)) {
    let dx = rfma(d, (u - z) + w, -dr);
    let dz = rfma(-old[0], old[2], rfma(-z, dx, mu)) / x - z;
    let dw = rfma(-old[1], old[3], rfma(w, dx, mu)) / s - w;
    ([dx, -dx, dz, dw], candidates(x, s, z, w, dx, -dx, dz, dw))
}

/// The corrector's directions ([`corrector_one`]) and the largest steps
/// (from `big`).
#[allow(clippy::too_many_arguments)]
fn corrector_directions(
    mu: f64,
    d: &[f64],
    u: &[f64],
    dr: &[f64],
    x: &[f64],
    s: &[f64],
    z: &[f64],
    w: &[f64],
    dx: &mut [f64],
    ds: &mut [f64],
    dz: &mut [f64],
    dw: &mut [f64],
) -> (f64, f64) {
    over_chunks4(dx, ds, dz, dw, |o, dx, ds, dz, dw| {
        let m = dx.len();
        let (d, u, dr) = (&d[o..o + m], &u[o..o + m], &dr[o..o + m]);
        let (x, s, z, w) = (&x[o..o + m], &s[o..o + m], &z[o..o + m], &w[o..o + m]);
        let (ds, dz, dw) = (&mut ds[..m], &mut dz[..m], &mut dw[..m]);
        let (mut mp, mut md) = ([BIG; L], [BIG; L]);
        let full = m - m % L;
        let mut one = |j: usize, k: usize| {
            let old = [dx[j], ds[j], dz[j], dw[j]];
            let (v, (cp, cd)) = corrector_one(mu, d[j], u[j], dr[j], x[j], s[j], z[j], w[j], old);
            dx[j] = v[0];
            ds[j] = v[1];
            dz[j] = v[2];
            dw[j] = v[3];
            mp[k] = mp[k].min(cp);
            md[k] = md[k].min(cd);
        };
        for j0 in (0..full).step_by(L) {
            for k in 0..L {
                one(j0 + k, k);
            }
        }
        for j in full..m {
            one(j, 0);
        }
        fold_lanes(mp, md)
    })
}

/// `.Fortran("rqfnb", n, p, a = t(x), c = -y, rhs, d = rep(1, n),
/// u = rep(1, n), beta, eps, wn, wp, nit, info)` with `wn[1:n] = x0`:
/// `at` holds `t(x)` column-major (`x` row by row).
#[allow(clippy::too_many_arguments)]
pub fn rqfnb(
    at: &[f64],
    c_in: &[f64],
    rhs: &[f64],
    n: usize,
    p: usize,
    x0: f64,
    beta: f64,
    eps: f64,
) -> Rqfnb {
    let mut a = RVec::zeros(n * p + A_PAD);
    a[..n * p].copy_from_slice(at);
    let mut scr = vec![0.0f64; p.div_ceil(2) * 2 * p.div_ceil(TC) * TC];
    let c = RVec::from_slice(c_in);
    let b = RVec::from_slice(rhs);
    let mut d = RVec::zeros(n);
    let mut u = RVec::zeros(n);
    u.fill(1.0);
    let mut wn = RVec::zeros(10 * n);
    wn[..n].fill(x0);
    let mut wp = RVec::zeros((p + 3) * p);
    let mut nit = [0i32, 0, n as i32];
    let (ni, pi) = (n as i32, p as i32);

    let (x, rest) = wn.split_at_mut(n);
    let (s, rest) = rest.split_at_mut(n);
    let (z, rest) = rest.split_at_mut(n);
    let (w, rest) = rest.split_at_mut(n);
    let (dx, rest) = rest.split_at_mut(n);
    let (ds, rest) = rest.split_at_mut(n);
    let (dz, rest) = rest.split_at_mut(n);
    let (dw, rest) = rest.split_at_mut(n);
    let dr = &mut rest[..n];
    let (y, rest) = wp.split_at_mut(p);
    let (dy, rest) = rest.split_at_mut(p);
    let (rhsw, ada) = rest.split_at_mut(p);
    let ada = &mut ada[..p * p];

    let done = |y: &[f64], nit: [i32; 3], info: i32| Rqfnb {
        y: y.to_vec(),
        nit,
        info,
    };

    unsafe {
        dgemv(
            b'N',
            pi,
            ni,
            1.0,
            a.as_ptr(),
            pi,
            c.as_ptr(),
            1,
            0.0,
            y.as_mut_ptr(),
            1,
        );
        d.fill(1.0);
        let info = stepy(n, p, &a, &d, y.as_mut_ptr(), ada, &mut scr);
        if info != 0 {
            return done(y, nit, info);
        }
        dcopy(ni, c.as_ptr(), 1, s.as_mut_ptr(), 1);
        dgemv(
            b'T',
            pi,
            ni,
            -1.0,
            a.as_ptr(),
            pi,
            y.as_ptr(),
            1,
            1.0,
            s.as_mut_ptr(),
            1,
        );
        for i in 0..n {
            if s[i].abs() < eps {
                z[i] = s[i].max(0.0) + eps;
                w[i] = (-s[i]).max(0.0) + eps;
            } else {
                z[i] = s[i].max(0.0);
                w[i] = (-s[i]).max(0.0);
            }
            s[i] = u[i] - x[i];
        }
        let mut gap =
            ddot(ni, z.as_ptr(), 1, x.as_ptr(), 1) + ddot(ni, w.as_ptr(), 1, s.as_ptr(), 1);
        while gap > eps && nit[0] < MAXIT {
            nit[0] += 1;
            scaling(x, s, z, w, &mut d, ds, dz);
            dcopy(pi, b.as_ptr(), 1, dy.as_mut_ptr(), 1);
            dgemv(
                b'N',
                pi,
                ni,
                -1.0,
                a.as_ptr(),
                pi,
                x.as_ptr(),
                1,
                1.0,
                dy.as_mut_ptr(),
                1,
            );
            dgemv(
                b'N',
                pi,
                ni,
                1.0,
                a.as_ptr(),
                pi,
                dz.as_ptr(),
                1,
                1.0,
                dy.as_mut_ptr(),
                1,
            );
            dcopy(pi, dy.as_ptr(), 1, rhsw.as_mut_ptr(), 1);
            let info = stepy(n, p, &a, &d, dy.as_mut_ptr(), ada, &mut scr);
            if info != 0 {
                return done(y, nit, info);
            }
            dgemv(
                b'T',
                pi,
                ni,
                1.0,
                a.as_ptr(),
                pi,
                dy.as_ptr(),
                1,
                -1.0,
                ds.as_mut_ptr(),
                1,
            );
            let (mut deltap, mut deltad) =
                affine_directions(d.as_slice(), x, s, z, w, dx, ds, dz, dw);
            deltap = (beta * deltap).min(1.0);
            deltad = (beta * deltad).min(1.0);
            if deltap.min(deltad) < 1.0 {
                nit[1] += 1;
                let mut mu =
                    ddot(ni, x.as_ptr(), 1, z.as_ptr(), 1) + ddot(ni, s.as_ptr(), 1, w.as_ptr(), 1);
                let mut g = rfma(ddot(ni, dx.as_ptr(), 1, z.as_ptr(), 1), deltap, mu);
                g = rfma(ddot(ni, dz.as_ptr(), 1, x.as_ptr(), 1), deltad, g);
                let dpd = deltap * deltad;
                g = rfma(dpd, ddot(ni, dz.as_ptr(), 1, dx.as_ptr(), 1), g);
                g = rfma(ddot(ni, ds.as_ptr(), 1, w.as_ptr(), 1), deltap, g);
                g = rfma(ddot(ni, dw.as_ptr(), 1, s.as_ptr(), 1), deltad, g);
                g = rfma(dpd, ddot(ni, ds.as_ptr(), 1, dw.as_ptr(), 1), g);
                let t = g / mu;
                mu = (t * t * t * mu) / ((2 * ni) as f64);
                corrector_rhs(mu, &d, x, s, dx, ds, dz, dw, dr);
                dswap(pi, rhsw.as_mut_ptr(), 1, dy.as_mut_ptr(), 1);
                dgemv(
                    b'N',
                    pi,
                    ni,
                    1.0,
                    a.as_ptr(),
                    pi,
                    dr.as_ptr(),
                    1,
                    1.0,
                    dy.as_mut_ptr(),
                    1,
                );
                dpotrs(p, ada, dy.as_mut_ptr());
                dgemv(
                    b'T',
                    pi,
                    ni,
                    1.0,
                    a.as_ptr(),
                    pi,
                    dy.as_ptr(),
                    1,
                    0.0,
                    u.as_mut_ptr(),
                    1,
                );
                (deltap, deltad) = corrector_directions(
                    mu,
                    d.as_slice(),
                    u.as_slice(),
                    dr,
                    x,
                    s,
                    z,
                    w,
                    dx,
                    ds,
                    dz,
                    dw,
                );
                deltap = (beta * deltap).min(1.0);
                deltad = (beta * deltad).min(1.0);
            }
            daxpy(ni, deltap, dx.as_ptr(), 1, x.as_mut_ptr(), 1);
            daxpy(ni, deltap, ds.as_ptr(), 1, s.as_mut_ptr(), 1);
            daxpy(pi, deltad, dy.as_ptr(), 1, y.as_mut_ptr(), 1);
            daxpy(ni, deltad, dz.as_ptr(), 1, z.as_mut_ptr(), 1);
            daxpy(ni, deltad, dw.as_ptr(), 1, w.as_mut_ptr(), 1);
            gap = ddot(ni, z.as_ptr(), 1, x.as_ptr(), 1) + ddot(ni, w.as_ptr(), 1, s.as_ptr(), 1);
        }
        daxpy(ni, -1.0, w.as_ptr(), 1, z.as_mut_ptr(), 1);
        dswap(ni, z.as_mut_ptr(), 1, x.as_mut_ptr(), 1);
    }
    done(y, nit, 0)
}

type RqfnbPy<'py> = (Bound<'py, PyArray1<f64>>, Vec<i32>, i32);

/// `rqfnb_impl`: [`rqfnb`]; `wp[1:p]`, `nit` and `info`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn rqfnb_impl<'py>(
    py: Python<'py>,
    at: PyReadonlyArray1<'py, f64>,
    c: PyReadonlyArray1<'py, f64>,
    rhs: PyReadonlyArray1<'py, f64>,
    n: usize,
    p: usize,
    x0: f64,
    beta: f64,
    eps: f64,
) -> PyResult<RqfnbPy<'py>> {
    let av: Vec<f64> = at.as_array().iter().copied().collect();
    let cv: Vec<f64> = c.as_array().iter().copied().collect();
    let rv: Vec<f64> = rhs.as_array().iter().copied().collect();
    if av.len() != n * p || cv.len() != n || rv.len() != p {
        return Err(PyValueError::new_err("rqfnb: inconsistent dimensions"));
    }
    let out = py.allow_threads(|| rqfnb(&av, &cv, &rv, n, p, x0, beta, eps));
    Ok((out.y.into_pyarray(py), out.nit.to_vec(), out.info))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rqfnb_impl, m)?)?;
    Ok(())
}
