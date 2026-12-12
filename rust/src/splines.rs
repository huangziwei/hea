//! stats' splines.c: the cubic spline coefficients of `spline_coef`
//! (periodic, natural and fmm end conditions) and their evaluation
//! `spline_eval`, each multiply-add fused as R's arm64 build contracts it.
//! Arrays are 1-based (index 0 unused) as in the C source. Also monoSpl.c's
//! `monoFC_mod`, the Fritsch–Carlson slopes of `splinefun(method =
//! "monoH.FC")`.

use crate::nmath::util::rfma;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

fn natural_spline(n: usize, x: &[f64], y: &[f64], b: &mut [f64], c: &mut [f64], d: &mut [f64]) {
    if n < 2 {
        return;
    }
    if n < 3 {
        let t = y[2] - y[1];
        b[1] = t / (x[2] - x[1]);
        b[2] = b[1];
        c[1] = 0.0;
        c[2] = 0.0;
        d[1] = 0.0;
        d[2] = 0.0;
        return;
    }
    let nm1 = n - 1;
    d[1] = x[2] - x[1];
    c[2] = (y[2] - y[1]) / d[1];
    for i in 2..n {
        d[i] = x[i + 1] - x[i];
        b[i] = 2.0 * (d[i - 1] + d[i]);
        c[i + 1] = (y[i + 1] - y[i]) / d[i];
        c[i] = c[i + 1] - c[i];
    }
    for i in 3..n {
        let t = d[i - 1] / b[i - 1];
        b[i] = rfma(-t, d[i - 1], b[i]);
        c[i] = rfma(-t, c[i - 1], c[i]);
    }
    c[nm1] /= b[nm1];
    let mut i = n - 2;
    while i > 1 {
        c[i] = rfma(-d[i], c[i + 1], c[i]) / b[i];
        i -= 1;
    }
    c[1] = 0.0;
    c[n] = 0.0;
    // the C loop above leaves i at 1, so its d[i] is d[1]
    b[1] = rfma(-d[1], c[2], (y[2] - y[1]) / d[1]);
    c[1] = 0.0;
    d[1] = c[2] / d[1];
    b[n] = rfma(d[nm1], c[nm1], (y[n] - y[nm1]) / d[nm1]);
    for i in 2..n {
        b[i] = rfma(-d[i], rfma(2.0, c[i], c[i + 1]), (y[i + 1] - y[i]) / d[i]);
        d[i] = (c[i + 1] - c[i]) / d[i];
        c[i] *= 3.0;
    }
    c[n] = 0.0;
    d[n] = 0.0;
}

fn fmm_spline(n: usize, x: &[f64], y: &[f64], b: &mut [f64], c: &mut [f64], d: &mut [f64]) {
    if n < 2 {
        return;
    }
    if n < 3 {
        let t = y[2] - y[1];
        b[1] = t / (x[2] - x[1]);
        b[2] = b[1];
        c[1] = 0.0;
        c[2] = 0.0;
        d[1] = 0.0;
        d[2] = 0.0;
        return;
    }
    let nm1 = n - 1;
    d[1] = x[2] - x[1];
    c[2] = (y[2] - y[1]) / d[1];
    for i in 2..n {
        d[i] = x[i + 1] - x[i];
        b[i] = 2.0 * (d[i - 1] + d[i]);
        c[i + 1] = (y[i + 1] - y[i]) / d[i];
        c[i] = c[i + 1] - c[i];
    }
    b[1] = -d[1];
    b[n] = -d[nm1];
    c[1] = 0.0;
    c[n] = 0.0;
    if n > 3 {
        c[1] = c[3] / (x[4] - x[2]) - c[2] / (x[3] - x[1]);
        c[n] = c[nm1] / (x[n] - x[n - 2]) - c[n - 2] / (x[nm1] - x[n - 3]);
        c[1] = c[1] * d[1] * d[1] / (x[4] - x[1]);
        c[n] = -c[n] * d[nm1] * d[nm1] / (x[n] - x[n - 3]);
    }
    for i in 2..=n {
        let t = d[i - 1] / b[i - 1];
        b[i] = rfma(-t, d[i - 1], b[i]);
        c[i] = rfma(-t, c[i - 1], c[i]);
    }
    c[n] /= b[n];
    for i in (1..=nm1).rev() {
        c[i] = rfma(-d[i], c[i + 1], c[i]) / b[i];
    }
    b[n] = rfma(
        d[n - 1],
        rfma(2.0, c[n], c[n - 1]),
        (y[n] - y[n - 1]) / d[n - 1],
    );
    for i in 1..=nm1 {
        b[i] = rfma(-d[i], rfma(2.0, c[i], c[i + 1]), (y[i + 1] - y[i]) / d[i]);
        d[i] = (c[i + 1] - c[i]) / d[i];
        c[i] *= 3.0;
    }
    c[n] *= 3.0;
    d[n] = d[nm1];
}

/// `b` holds the diagonal and its Cholesky factor, `d` the off-diagonal
/// and `c` the right-hand side and solution, as the C source's macros
/// alias them.
fn periodic_spline(n: usize, x: &[f64], y: &[f64], b: &mut [f64], c: &mut [f64], d: &mut [f64]) {
    let mut e = vec![0.0; n + 1];
    if n < 2 || y[1] != y[n] {
        return;
    }
    if n == 2 {
        b[1] = 0.0;
        b[2] = 0.0;
        c[1] = 0.0;
        c[2] = 0.0;
        d[1] = 0.0;
        d[2] = 0.0;
        return;
    }
    if n == 3 {
        let v = -(y[1] - y[2]) * (rfma(-2.0, x[2], x[1]) + x[3]) / (x[3] - x[2]) / (x[2] - x[1]);
        b[1] = v;
        b[2] = v;
        b[3] = v;
        c[1] = -3.0 * (y[1] - y[2]) / (x[3] - x[2]) / (x[2] - x[1]);
        c[2] = -c[1];
        c[3] = c[1];
        d[1] = -2.0 * c[1] / 3.0 / (x[2] - x[1]);
        d[2] = -d[1] * (x[2] - x[1]) / (x[3] - x[2]);
        d[3] = d[1];
        return;
    }
    let nm1 = n - 1;
    d[1] = x[2] - x[1];
    d[nm1] = x[n] - x[nm1];
    b[1] = 2.0 * (d[1] + d[nm1]);
    c[1] = (y[2] - y[1]) / d[1] - (y[n] - y[nm1]) / d[nm1];
    for i in 2..n {
        d[i] = x[i + 1] - x[i];
        b[i] = 2.0 * (d[i] + d[i - 1]);
        c[i] = (y[i + 1] - y[i]) / d[i] - (y[i] - y[i - 1]) / d[i - 1];
    }
    b[1] = b[1].sqrt();
    e[1] = (x[n] - x[nm1]) / b[1];
    let mut s = 0.0;
    for i in 1..=(nm1 - 2) {
        d[i] /= b[i];
        if i != 1 {
            e[i] = -e[i - 1] * d[i - 1] / b[i];
        }
        b[i + 1] = rfma(-d[i], d[i], b[i + 1]).sqrt();
        s = rfma(e[i], e[i], s);
    }
    d[nm1 - 1] = rfma(-e[nm1 - 2], d[nm1 - 2], d[nm1 - 1]) / b[nm1 - 1];
    b[nm1] = (rfma(-d[nm1 - 1], d[nm1 - 1], b[nm1]) - s).sqrt();
    c[1] /= b[1];
    s = 0.0;
    for i in 2..nm1 {
        c[i] = rfma(-d[i - 1], c[i - 1], c[i]) / b[i];
        s = rfma(e[i - 1], c[i - 1], s);
    }
    c[nm1] = (rfma(-d[nm1 - 1], c[nm1 - 1], c[nm1]) - s) / b[nm1];
    c[nm1] /= b[nm1];
    c[nm1 - 1] = rfma(-d[nm1 - 1], c[nm1], c[nm1 - 1]) / b[nm1 - 1];
    for i in (1..=(nm1 - 2)).rev() {
        c[i] = rfma(-e[i], c[nm1], rfma(-d[i], c[i + 1], c[i])) / b[i];
    }
    c[n] = c[1];
    for i in 1..=nm1 {
        let s = x[i + 1] - x[i];
        b[i] = rfma(-s, rfma(2.0, c[i], c[i + 1]), (y[i + 1] - y[i]) / s);
        d[i] = (c[i + 1] - c[i]) / s;
        c[i] *= 3.0;
    }
    b[n] = b[1];
    c[n] = c[1];
    d[n] = d[1];
}

type Coefs<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// `SplineCoef`: the coefficients `b`, `c`, `d` of method 1 (periodic),
/// 2 (natural) or 3 (fmm), zero where the C code returns early.
#[pyfunction]
pub fn spline_coef<'py>(
    py: Python<'py>,
    method: i32,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
) -> PyResult<Coefs<'py>> {
    let (xs, ys) = (x.as_slice()?, y.as_slice()?);
    let n = xs.len();
    if ys.len() != n {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "inputs of different lengths",
        ));
    }
    let mut x1 = Vec::with_capacity(n + 1);
    x1.push(0.0);
    x1.extend_from_slice(xs);
    let mut y1 = Vec::with_capacity(n + 1);
    y1.push(0.0);
    y1.extend_from_slice(ys);
    let (mut b, mut c, mut d) = (vec![0.0; n + 1], vec![0.0; n + 1], vec![0.0; n + 1]);
    match method {
        1 => periodic_spline(n, &x1, &y1, &mut b, &mut c, &mut d),
        2 => natural_spline(n, &x1, &y1, &mut b, &mut c, &mut d),
        _ => fmm_spline(n, &x1, &y1, &mut b, &mut c, &mut d),
    }
    Ok((
        b[1..].to_vec().into_pyarray(py),
        c[1..].to_vec().into_pyarray(py),
        d[1..].to_vec().into_pyarray(py),
    ))
}

/// `spline_eval`: `y + dx (b + dx (c + dx d))` on the interval holding
/// each `u`, a periodic `u` first wrapped by `fmod`, a natural spline
/// extrapolated linearly to the left. The interval found for one value is
/// kept for the next while it still holds it (both ends included).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn spline_eval<'py>(
    py: Python<'py>,
    method: i32,
    u: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    c: PyReadonlyArray1<'py, f64>,
    d: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (us, xs, ys) = (u.as_slice()?, x.as_slice()?, y.as_slice()?);
    let (bs, cs, ds) = (b.as_slice()?, c.as_slice()?, d.as_slice()?);
    let n = xs.len();
    if n == 0 || ys.len() != n || bs.len() != n || cs.len() != n || ds.len() != n {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "spline_eval: knots and coefficients of different lengths",
        ));
    }
    let n_1 = n - 1;
    let mut v: Vec<f64> = if method == 1 && n > 1 {
        let dx = xs[n_1] - xs[0];
        us.iter()
            .map(|&ul| {
                let mut w = (ul - xs[0]) % dx;
                if w < 0.0 {
                    w += dx;
                }
                w + xs[0]
            })
            .collect()
    } else {
        us.to_vec()
    };
    let mut i = 0usize;
    for vl in v.iter_mut() {
        let ul = *vl;
        if ul < xs[i] || (i < n_1 && xs[i + 1] < ul) {
            i = 0;
            let mut j = n;
            loop {
                let k = (i + j) / 2;
                if ul < xs[k] {
                    j = k;
                } else {
                    i = k;
                }
                if j <= i + 1 {
                    break;
                }
            }
        }
        let dx = ul - xs[i];
        let tmp = if method == 2 && ul < xs[0] {
            0.0
        } else {
            ds[i]
        };
        *vl = rfma(dx, rfma(dx, rfma(dx, tmp, cs[i]), bs[i]), ys[i]);
    }
    Ok(v.into_pyarray(py))
}

/// `monoFC_mod`: Fritsch and Carlson's (1980) slopes. Each interval `k`
/// whose slopes `m[k]`, `m[k+1]` (scaled by its divided difference `s[k]`)
/// lie outside the monotonicity region has both rescaled onto its circle
/// of radius 3; a flat interval gets zero slopes. The intervals are taken
/// left to right, so an interval sees the slope its left neighbour set.
#[pyfunction]
pub fn mono_fc_mod<'py>(
    py: Python<'py>,
    m: PyReadonlyArray1<'py, f64>,
    s: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let mut m = m.as_slice()?.to_vec();
    let s = s.as_slice()?;
    let n = m.len();
    if n < 2 || s.len() + 1 != n {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "mono_fc_mod: m needs at least two slopes and one more than s",
        ));
    }
    for k in 0..n - 1 {
        let sk = s[k];
        let k1 = k + 1;
        if sk == 0.0 {
            m[k] = 0.0;
            m[k1] = 0.0;
        } else {
            let alpha = m[k] / sk;
            let beta = m[k1] / sk;
            let a2b3 = rfma(alpha, 2.0, beta) - 3.0;
            if a2b3 > 0.0 {
                let ab23 = rfma(beta, 2.0, alpha) - 3.0;
                if ab23 > 0.0 && alpha * (a2b3 + ab23) < a2b3 * a2b3 {
                    let tau_s = 3.0 * sk / rfma(alpha, alpha, beta * beta).sqrt();
                    m[k] = tau_s * alpha;
                    m[k1] = tau_s * beta;
                }
            }
        }
    }
    Ok(m.into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(spline_coef, m)?)?;
    m.add_function(wrap_pyfunction!(spline_eval, m)?)?;
    m.add_function(wrap_pyfunction!(mono_fc_mod, m)?)?;
    Ok(())
}
