//! R's `lowess` (stats, lowess.c): `clowess` and its local fit `lowest`,
//! Cleveland's locally weighted linear fit with robustness iterations.
//!
//! The products clang contracts when it builds lowess.c for arm64 are fused
//! here too (`rfma`): the window size `f*n + 1e-7`, the slope factor
//! `b*(x[j]-a) + 1` and the interpolation `alpha*ys[i] + (1-alpha)*ys[last]`.
//! The three weighted sums in `lowest` are fused except where clang
//! vectorizes them (`wsums`).
//!
//! Each of `lowest`'s four sums is a chain of dependent additions, so one
//! fit runs at the adder's latency. A pass's fits are independent, so
//! `LANES` of them are computed side by side, every sum in its own order.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::nmath::util::rfma;

/// Rmath's `fmax2`: NaN in either gives their sum.
fn fmax2(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        return x + y;
    }
    if x < y {
        y
    } else {
        x
    }
}

/// Windows whose fits are computed side by side.
const LANES: usize = 4;

/// For each lane, the lane whose operands it takes: itself when `on`, else
/// the first lane that is (its result is then discarded); `None` when no
/// lane is.
fn sources(on: [bool; LANES]) -> Option<[usize; LANES]> {
    let first = on.iter().position(|&b| b)?;
    Some(std::array::from_fn(|k| if on[k] { k } else { first }))
}

/// `s = 0; for (j) s += v[j]` over `lo[k]..hi[k]` for each lane, each in
/// order, the lanes' chains run together over their common length.
fn sums(v: [&[f64]; LANES], lo: [usize; LANES], hi: [usize; LANES]) -> [f64; LANES] {
    let m = (0..LANES).map(|k| hi[k] - lo[k]).min().unwrap_or(0);
    let vs: [&[f64]; LANES] = std::array::from_fn(|k| &v[k][lo[k]..lo[k] + m]);
    let mut s = [0.0; LANES];
    for t in 0..m {
        for k in 0..LANES {
            s[k] += vs[k][t];
        }
    }
    for k in 0..LANES {
        for &vj in &v[k][lo[k] + m..hi[k]] {
            s[k] += vj;
        }
    }
    s
}

/// `s = 0; for (j) s += p*q` over `lo[k]..hi[k]` for each lane, the
/// factors of term `j` of lane `k` given by `term(k, j)`, as lowess.c's
/// build runs it: 8 or more terms go through the vector loop, two lanes
/// unrolled four times, whose products are rounded and added in order, and
/// the `count % 8` left over are fused one at a time. The lanes' chains run
/// together over the common length of their vector-loop parts.
#[inline(always)]
fn wsums<F: Fn(usize, usize) -> (f64, f64)>(
    lo: [usize; LANES],
    hi: [usize; LANES],
    term: F,
) -> [f64; LANES] {
    let split: [usize; LANES] = std::array::from_fn(|k| {
        let count = hi[k] - lo[k];
        lo[k] + if count >= 8 { count & !7 } else { 0 }
    });
    let m = (0..LANES).map(|k| split[k] - lo[k]).min().unwrap_or(0);
    let mut s = [0.0; LANES];
    for t in 0..m {
        for k in 0..LANES {
            let (p, q) = term(k, lo[k] + t);
            s[k] += p * q;
        }
    }
    for k in 0..LANES {
        for j in lo[k] + m..split[k] {
            let (p, q) = term(k, j);
            s[k] += p * q;
        }
        for j in split[k]..hi[k] {
            let (p, q) = term(k, j);
            s[k] = rfma(p, q, s[k]);
        }
    }
    s
}

/// lowess.c's `lowest` for the windows `wins` (point, `nleft`, `nright`,
/// 1-based; at most `LANES`), their fits written to `out`: the point's `y`
/// where the weights sum to zero. Lane `k` keeps its tricube weights in
/// `w[k]`. Every quantity is `lowest`'s, rounded as it rounds it:
///
/// - The weight loop stops at the first point at or after `xs` farther
///   than `0.999 h` (before `xs` the data are sorted no further away than
///   `xs`, so it never stops there); that end is found first, and the
///   weights of the points up to it are computed without branches, `0`
///   beyond `0.999 h` and `1` within `0.001 h`.
/// - Their sum is taken after them: the terms the loop skips are zeros,
///   and adding `+0.0` to the nonnegative sum leaves it unchanged.
/// - The squared deviations and the slope factors are computed inside the
///   sums that read them, with the roundings of the arrays `lowest` stores.
#[allow(clippy::too_many_arguments)]
fn lowest_lanes(
    x: &[f64],
    y: &[f64],
    wins: &[(usize, usize, usize)],
    userw: bool,
    rw: &[f64],
    w: &mut [Vec<f64>],
    out: &mut [f64],
) {
    let n = x.len();
    assert!(y.len() == n && rw.len() == n && w.len() == LANES && w.iter().all(|v| v.len() == n));
    let range = x[n - 1] - x[0];
    let mut xs = [0.0; LANES];
    let mut h = [0.0; LANES];
    let mut lo = [0usize; LANES];
    let mut hi = [0usize; LANES];
    for (k, &(i, nleft, nright)) in wins.iter().enumerate() {
        let xk = x[i - 1];
        let hk = fmax2(xk - x[nleft - 1], x[nright - 1] - xk);
        let h9 = 0.999 * hk;
        let h1 = 0.001 * hk;
        let mut j = i;
        while j <= n && (x[j - 1] - xk).abs() <= h9 {
            j += 1;
        }
        let (l, r) = (nleft - 1, j - 1);
        let tricube = |xj: f64| {
            let r = (xj - xk).abs();
            let t = r / hk;
            let u = 1.0 - t * t * t;
            let c = u * u * u;
            if r <= h1 {
                1.0
            } else if r <= h9 {
                c
            } else {
                0.0
            }
        };
        let wk = &mut w[k][l..r];
        if userw {
            for ((wj, &xj), &rj) in wk.iter_mut().zip(&x[l..r]).zip(&rw[l..r]) {
                *wj = tricube(xj) * rj;
            }
        } else {
            for (wj, &xj) in wk.iter_mut().zip(&x[l..r]) {
                *wj = tricube(xj);
            }
        }
        xs[k] = xk;
        h[k] = hk;
        lo[k] = l;
        hi[k] = r;
    }
    let pick = |a: [usize; LANES], src: [usize; LANES]| -> [usize; LANES] {
        std::array::from_fn(|k| a[src[k]])
    };
    let live: [bool; LANES] = std::array::from_fn(|k| k < wins.len());
    let Some(src) = sources(live) else {
        return;
    };
    let a = sums(
        std::array::from_fn(|k| w[src[k]].as_slice()),
        pick(lo, src),
        pick(hi, src),
    );
    let ok: [bool; LANES] = std::array::from_fn(|k| live[k] && a[k] > 0.0);
    for k in 0..wins.len() {
        if ok[k] {
            for wj in &mut w[k][lo[k]..hi[k]] {
                *wj /= a[k];
            }
        } else {
            out[k] = y[wins[k].0 - 1];
        }
    }
    let lin: [bool; LANES] = std::array::from_fn(|k| ok[k] && h[k] > 0.0);
    let mut ctr = [0.0; LANES];
    let mut slope = [false; LANES];
    let mut b = [0.0; LANES];
    if let Some(src) = sources(lin) {
        let (l, r) = (pick(lo, src), pick(hi, src));
        let ws: [&[f64]; LANES] = std::array::from_fn(|k| w[src[k]].as_slice());
        // SAFETY: each lane's `l[k]..r[k]` is a window sliced from `x` in
        // the weight loop, so it lies within `0..n`, and the weights, `x`
        // and `y` all have length `n` (asserted above).
        let cx = wsums(l, r, |k, j| unsafe {
            (*ws[k].get_unchecked(j), *x.get_unchecked(j))
        });
        let cs: [f64; LANES] = std::array::from_fn(|k| cx[k]);
        let c = wsums(l, r, |k, j| unsafe {
            let d = *x.get_unchecked(j) - cs[k];
            (*ws[k].get_unchecked(j), d * d)
        });
        for k in 0..LANES {
            if lin[k] {
                ctr[k] = cx[k];
                if c[k].sqrt() > 0.001 * range {
                    slope[k] = true;
                    b[k] = (xs[k] - cx[k]) / c[k];
                }
            }
        }
    }
    if let Some(src) = sources(ok) {
        let ws: [&[f64]; LANES] = std::array::from_fn(|k| w[src[k]].as_slice());
        let sl: [bool; LANES] = std::array::from_fn(|k| slope[src[k]]);
        let bs: [f64; LANES] = std::array::from_fn(|k| b[src[k]]);
        let cs: [f64; LANES] = std::array::from_fn(|k| ctr[src[k]]);
        // SAFETY: as for the centre's sums.
        let fit = wsums(pick(lo, src), pick(hi, src), |k, j| unsafe {
            let wk = *ws[k].get_unchecked(j);
            let wj = if sl[k] {
                wk * rfma(bs[k], *x.get_unchecked(j) - cs[k], 1.0)
            } else {
                wk
            };
            (wj, *y.get_unchecked(j))
        });
        for k in 0..wins.len() {
            if ok[k] {
                out[k] = fit[k];
            }
        }
    }
}

/// The `k`-th smallest of `v`, NaN last (rPsort's order).
fn kth(v: &mut [f64], k: usize) -> f64 {
    let (_, m, _) = v.select_nth_unstable_by(k, |a, b| match (a.is_nan(), b.is_nan()) {
        (true, true) => std::cmp::Ordering::Equal,
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        (false, false) => a.partial_cmp(b).unwrap(),
    });
    *m
}

/// One pass of clowess's sweep over the sorted `x`: `fit(i, nleft, nright)`
/// gives the fit at point `i` (1-based) from that window, and the points
/// between two fits are interpolated and ties of a fit copied, into `ys`.
/// Which points are fitted, and with which windows, depends on `x` and
/// `delta` only.
fn sweep<F: FnMut(usize, usize, usize) -> f64>(
    x: &[f64],
    ns: usize,
    delta: f64,
    ys: &mut [f64],
    mut fit: F,
) {
    let n = x.len();
    let mut nleft = 1usize;
    let mut nright = ns;
    let mut last = 0usize;
    let mut i = 1usize;
    loop {
        if nright < n {
            let d1 = x[i - 1] - x[nleft - 1];
            let d2 = x[nright] - x[i - 1];
            if d1 > d2 {
                nleft += 1;
                nright += 1;
                continue;
            }
        }
        ys[i - 1] = fit(i, nleft, nright);
        if last + 1 < i {
            let denom = x[i - 1] - x[last - 1];
            for j in last + 1..i {
                let alpha = (x[j - 1] - x[last - 1]) / denom;
                ys[j - 1] = rfma(alpha, ys[i - 1], ys[last - 1] * (1.0 - alpha));
            }
        }
        last = i;
        let cut = x[last - 1] + delta;
        i = last + 1;
        while i <= n {
            if x[i - 1] > cut {
                break;
            }
            if x[i - 1] == x[last - 1] {
                ys[i - 1] = ys[last - 1];
                last = i;
            }
            i += 1;
        }
        i = (last + 1).max(i - 1);
        if last >= n {
            break;
        }
    }
}

/// Fits times window points above which a pass's fits run on separate
/// threads.
const PAR_WORK: usize = 30_000;

/// lowess.c's `clowess` on `x` sorted: windows of `ns` points, fits
/// `delta` apart with linear interpolation between them, then `nsteps`
/// reweightings by the bisquare of the residuals over six times their
/// median. A pass's fits are independent of one another, so they are
/// computed `LANES` at a time, and with enough work on separate threads,
/// before the sweep places them.
fn clowess_run(x: &[f64], y: &[f64], f: f64, nsteps: i64, delta: f64) -> Vec<f64> {
    use rayon::prelude::*;

    let n = x.len();
    let mut ys = vec![0.0; n];
    if n < 2 {
        ys[0] = y[0];
        return ys;
    }
    let mut res = vec![0.0; n];
    let mut rw = vec![0.0; n];
    let mut scratch = vec![0.0; n];
    let ns = (rfma(f, n as f64, 1e-7) as i32 as i64).min(n as i64).max(2) as usize;
    let mut windows: Vec<(usize, usize, usize)> = Vec::new();
    sweep(x, ns, delta, &mut scratch, |i, l, r| {
        windows.push((i, l, r));
        0.0
    });
    let parallel = windows.len() * ns >= PAR_WORK;
    let mut fits = vec![0.0; windows.len()];
    let mut w = vec![vec![0.0; n]; LANES];
    let mut iter: i64 = 1;
    while iter <= nsteps + 1 {
        let userw = iter > 1;
        if parallel {
            fits.par_chunks_mut(LANES)
                .zip(windows.par_chunks(LANES))
                .for_each_init(
                    || vec![vec![0.0; n]; LANES],
                    |w, (out, wins)| lowest_lanes(x, y, wins, userw, &rw, w, out),
                );
        } else {
            for (o, ws) in fits.chunks_mut(LANES).zip(windows.chunks(LANES)) {
                lowest_lanes(x, y, ws, userw, &rw, &mut w, o);
            }
        }
        let mut k = 0;
        sweep(x, ns, delta, &mut ys, |_, _, _| {
            k += 1;
            fits[k - 1]
        });
        for k in 0..n {
            res[k] = y[k] - ys[k];
        }
        let mut sc = 0.0;
        for r in &res {
            sc += r.abs();
        }
        sc /= n as f64;
        if iter > nsteps {
            break;
        }
        for k in 0..n {
            scratch[k] = res[k].abs();
        }
        let m1 = n / 2;
        let cmad = if n.is_multiple_of(2) {
            let m2 = n - m1 - 1;
            let v1 = kth(&mut scratch, m1);
            let v2 = kth(&mut scratch, m2);
            3.0 * (v1 + v2)
        } else {
            6.0 * kth(&mut scratch, m1)
        };
        if cmad < 1e-7 * sc {
            break;
        }
        let c9 = 0.999 * cmad;
        let c1 = 0.001 * cmad;
        for k in 0..n {
            let r = res[k].abs();
            rw[k] = if r <= c1 {
                1.0
            } else if r <= c9 {
                let t = r / cmad;
                let u = 1.0 - t * t;
                u * u
            } else {
                0.0
            };
        }
        iter += 1;
    }
    ys
}

/// R's `clowess(x, y, f, iter, delta)` on `x` already in increasing order.
#[pyfunction]
fn clowess<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    f: f64,
    iter: i64,
    delta: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let x = x.as_slice()?;
    let y = y.as_slice()?;
    if x.is_empty() || x.len() != y.len() {
        return Err(PyValueError::new_err("invalid input"));
    }
    let out = py.allow_threads(|| clowess_run(x, y, f, iter, delta));
    Ok(out.into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(clowess, m)?)?;
    Ok(())
}
