//! R's `lowess` (stats, lowess.c): `clowess` and its local fit `lowest`,
//! Cleveland's locally weighted linear fit with robustness iterations.
//!
//! The products clang contracts when it builds lowess.c for arm64 are fused
//! here too (`rfma`): the window size `f*n + 1e-7`, the slope factor
//! `b*(x[j]-a) + 1` and the interpolation `alpha*ys[i] + (1-alpha)*ys[last]`.
//! The three weighted sums in `lowest` are fused except where clang
//! vectorizes them (`wsum`).

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::nmath::util::rfma;

/// `s = 0; for (j) s += w[j]*v[j]` over `lo..hi` as lowess.c's build runs
/// it: 8 or more terms go through the vector loop, two lanes unrolled four
/// times, whose products are rounded and added in order, and the
/// `count % 8` left over are fused one at a time.
fn wsum(w: &[f64], v: &[f64], lo: usize, hi: usize) -> f64 {
    let count = hi - lo;
    let split = lo + if count >= 8 { count & !7 } else { 0 };
    let mut s = 0.0;
    for k in lo..split {
        s += w[k] * v[k];
    }
    for k in split..hi {
        s = rfma(w[k], v[k], s);
    }
    s
}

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

/// lowess.c's `lowest`: the fit at `xs` from points `nleft` to `nright`
/// (1-based), the tricube weights written to `w` (robustness weights `rw`
/// folded in when `userw`); `None` when the weights sum to zero.
#[allow(clippy::too_many_arguments)]
fn lowest(
    x: &[f64],
    y: &[f64],
    xs: f64,
    nleft: usize,
    nright: usize,
    w: &mut [f64],
    userw: bool,
    rw: &[f64],
    sq: &mut [f64],
) -> Option<f64> {
    let n = x.len();
    let range = x[n - 1] - x[0];
    let h = fmax2(xs - x[nleft - 1], x[nright - 1] - xs);
    let h9 = 0.999 * h;
    let h1 = 0.001 * h;
    let mut a = 0.0;
    let mut j = nleft;
    while j <= n {
        w[j - 1] = 0.0;
        let r = (x[j - 1] - xs).abs();
        if r <= h9 {
            if r <= h1 {
                w[j - 1] = 1.0;
            } else {
                let t = r / h;
                let u = 1.0 - t * t * t;
                w[j - 1] = u * u * u;
            }
            if userw {
                w[j - 1] *= rw[j - 1];
            }
            a += w[j - 1];
        } else if x[j - 1] > xs {
            break;
        }
        j += 1;
    }
    let nrt = j - 1;
    if a <= 0.0 {
        return None;
    }
    for wk in &mut w[nleft - 1..nrt] {
        *wk /= a;
    }
    if h > 0.0 {
        let a = wsum(w, x, nleft - 1, nrt);
        let mut b = xs - a;
        for k in nleft - 1..nrt {
            let d = x[k] - a;
            sq[k] = d * d;
        }
        let c = wsum(w, sq, nleft - 1, nrt);
        if c.sqrt() > 0.001 * range {
            b /= c;
            for k in nleft - 1..nrt {
                w[k] *= rfma(b, x[k] - a, 1.0);
            }
        }
    }
    Some(wsum(w, y, nleft - 1, nrt))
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
const PAR_WORK: usize = 50_000;

/// lowess.c's `clowess` on `x` sorted: windows of `ns` points, fits
/// `delta` apart with linear interpolation between them, then `nsteps`
/// reweightings by the bisquare of the residuals over six times their
/// median. A pass's fits are independent of one another, so with enough
/// work they are computed in parallel before the sweep places them.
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
    let mut sq = vec![0.0; n];
    let mut scratch = vec![0.0; n];
    let ns = (rfma(f, n as f64, 1e-7) as i32 as i64).min(n as i64).max(2) as usize;
    let mut windows: Vec<(usize, usize, usize)> = Vec::new();
    sweep(x, ns, delta, &mut scratch, |i, l, r| {
        windows.push((i, l, r));
        0.0
    });
    let parallel = windows.len() * ns >= PAR_WORK;
    let mut iter: i64 = 1;
    while iter <= nsteps + 1 {
        let userw = iter > 1;
        if parallel {
            let fits: Vec<f64> = windows
                .par_iter()
                .map_init(
                    || (vec![0.0; n], vec![0.0; n]),
                    |(w, sq), &(i, l, r)| {
                        lowest(x, y, x[i - 1], l, r, w, userw, &rw, sq).unwrap_or(y[i - 1])
                    },
                )
                .collect();
            let mut k = 0;
            sweep(x, ns, delta, &mut ys, |_, _, _| {
                k += 1;
                fits[k - 1]
            });
        } else {
            sweep(x, ns, delta, &mut ys, |i, l, r| {
                lowest(x, y, x[i - 1], l, r, &mut res, userw, &rw, &mut sq).unwrap_or(y[i - 1])
            });
        }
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
