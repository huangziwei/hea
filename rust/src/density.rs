//! stats' massdist.c (`BinDist`) and bandwidths.c (`bw_den`,
//! `bw_den_binned`, `bw_ucv`, `bw_bcv`, `bw_phi4`, `bw_phi6`), and the
//! part of density.R's `density.default` after the bandwidth (`density_core`).
//! The C code's multiply-adds are fused as R's arm64 build contracts them:
//! the product of `x += a*b` and of `a - b*c`, the left product of `a*b -
//! c*d`, and in `a*b + c*d` the left one. R-level arithmetic rounds each
//! operation on its own.

use crate::fft::fft_interleaved;
use crate::nmath::norm::dnorm5_scalar;
use crate::nmath::util::rfma;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const DELMAX: f64 = 1000.0;
const M_SQRT_PI: f64 = 1.772_453_850_905_516_f64;
const M_1_SQRT_2PI: f64 = 0.398_942_280_401_432_7_f64;

/// `BinDist`: the weight of each finite `x` shared linearly between the two
/// of `n` equally spaced points from `xlo` to `xhi` around it, in order; a
/// point within one spacing outside the ends gives the end its share. The
/// result is `2 n` long, its upper half zero.
pub fn bin_dist(x: &[f64], w: &[f64], xlo: f64, xhi: f64, n: usize) -> Vec<f64> {
    let mut y = vec![0.0; 2 * n];
    let ixmin: i64 = 0;
    let ixmax: i64 = n as i64 - 2;
    let xdelta = (xhi - xlo) / (n as f64 - 1.0);
    for (&xi, &wi) in x.iter().zip(w) {
        if xi.is_finite() {
            let xpos = (xi - xlo) / xdelta;
            if xpos > i32::MAX as f64 || xpos < i32::MIN as f64 {
                continue;
            }
            let ix = xpos.floor() as i64;
            let fx = xpos - ix as f64;
            if ixmin <= ix && ix <= ixmax {
                let u = ix as usize;
                y[u] = rfma(1.0 - fx, wi, y[u]);
                y[u + 1] = rfma(fx, wi, y[u + 1]);
            } else if ix == -1 {
                y[0] = rfma(fx, wi, y[0]);
            } else if ix == ixmax + 1 {
                let u = ix as usize;
                y[u] = rfma(1.0 - fx, wi, y[u]);
            }
        }
    }
    y
}

/// `bw_den`: the bin width `dd = 1.01 (max - min) / nb` and the counts of
/// the pairs of `x` whose bin indices (`x / dd`, or `(x - min) / dd` when
/// `x / dd` leaves the int range, truncated) are each distance apart. A
/// distance past the last bin, which R counts out of bounds, is dropped.
pub fn bw_den(nb: usize, x: &[f64]) -> Result<(f64, Vec<f64>), String> {
    let n = x.len();
    let (mut xmin, mut xmax) = (f64::INFINITY, f64::NEG_INFINITY);
    for (i, &v) in x.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!("non-finite x[{}] in bandwidth calculation", i + 1));
        }
        if v < xmin {
            xmin = v;
        }
        if v > xmax {
            xmax = v;
        }
    }
    let rang = (xmax - xmin) * 1.01;
    if rang == 0.0 {
        return Err("data are constant in bandwidth calculation".to_string());
    }
    let dd = rang / nb as f64;
    let mut cnt = vec![0.0; nb];
    let shift = xmin / dd < i32::MIN as f64 || xmax / dd > i32::MAX as f64;
    let idx: Vec<i64> = x
        .iter()
        .map(|&v| {
            let t = if shift { (v - xmin) / dd } else { v / dd };
            t as i32 as i64
        })
        .collect();
    for i in 1..n {
        let ii = idx[i];
        for &jj in &idx[..i] {
            let k = (ii - jj).unsigned_abs() as usize;
            if k < nb {
                cnt[k] += 1.0;
            }
        }
    }
    Ok((dd, cnt))
}

/// `bw_den_binned`: the pair counts by bin distance of the bin counts `x`,
/// the pairs within a bin counted once. Every term is a whole number, so
/// while the squared total stays below 2^53 each sum is exact in any order
/// and each distance is an integer dot product; past that, R's loop as
/// written.
pub fn bw_den_binned(x: &[i32]) -> Vec<f64> {
    let nb = x.len();
    let mut cnt = vec![0.0; nb];
    let total: f64 = x.iter().map(|&v| v as f64).sum();
    if total * total < 9_007_199_254_740_992.0 {
        let xi: Vec<i64> = x.iter().map(|&v| v as i64).collect();
        let c0: i64 = xi.iter().map(|&w| w * (w - 1)).sum();
        cnt[0] = c0 as f64 * 0.5;
        for (k, c) in cnt.iter_mut().enumerate().skip(1) {
            let s: i64 = xi[k..].iter().zip(&xi[..nb - k]).map(|(a, b)| a * b).sum();
            *c = s as f64;
        }
        return cnt;
    }
    for ii in 0..nb {
        let w = x[ii] as f64;
        cnt[0] = rfma(w, w - 1.0, cnt[0]);
        for jj in 0..ii {
            cnt[ii - jj] = rfma(w, x[jj] as f64, cnt[ii - jj]);
        }
    }
    cnt[0] *= 0.5;
    cnt
}

/// The four functionals of the binned pair counts `cnt` (bin width `d`) at
/// bandwidth `h`: `bw_ucv` (`kind` 0), `bw_bcv` (1), `bw_phi4` (2) and
/// `bw_phi6` (3), the sum cut off where `(i d / h)^2` reaches `DELMAX`.
pub fn bw_stat(kind: i32, n: i32, d: f64, cnt: &[f64], h: f64) -> f64 {
    let nf = n as f64;
    let mut sum = 0.0;
    for (i, &xi) in cnt.iter().enumerate() {
        let mut delta = i as f64 * d / h;
        delta *= delta;
        if delta >= DELMAX {
            break;
        }
        let term = match kind {
            0 => rfma(
                -(8.0_f64.sqrt()),
                (-delta / 2.0).exp(),
                (-delta / 4.0).exp(),
            ),
            1 => (-delta / 4.0).exp() * (rfma(delta, delta, -(12.0 * delta)) + 12.0),
            2 => (-delta / 2.0).exp() * (rfma(delta, delta, -(6.0 * delta)) + 3.0),
            _ => {
                let t = rfma(delta * delta, delta, -(15.0 * delta * delta));
                (-delta / 2.0).exp() * (rfma(45.0, delta, t) - 15.0)
            }
        };
        sum = rfma(term, xi, sum);
    }
    let nn1 = nf * (n - 1) as f64;
    match kind {
        0 => (0.5 + sum / nf) / (nf * h * M_SQRT_PI),
        1 => (1.0 + sum / (32.0 * nf)) / (2.0 * nf * h * M_SQRT_PI),
        2 => {
            let s = rfma(2.0, sum, nf * 3.0);
            s / (nn1 * h.powf(5.0)) * M_1_SQRT_2PI
        }
        _ => {
            let s = rfma(2.0, sum, -(15.0 * nf));
            s / (nn1 * h.powf(7.0)) * M_1_SQRT_2PI
        }
    }
}

/// `BinDist(x, w, lo, hi, n)`.
#[pyfunction]
#[pyo3(name = "bin_dist")]
pub fn bin_dist_py<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    w: PyReadonlyArray1<'py, f64>,
    lo: f64,
    hi: f64,
    n: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (xs, ws) = (x.as_slice()?, w.as_slice()?);
    if xs.len() != ws.len() {
        return Err(PyValueError::new_err(
            "BinDist: x and w of different lengths",
        ));
    }
    if n == 0 {
        return Err(PyValueError::new_err("invalid 'n' argument"));
    }
    Ok(bin_dist(xs, ws, lo, hi, n).into_pyarray(py))
}

/// `bw_den(nb, x)`: `(d, cnt)`.
#[pyfunction]
#[pyo3(name = "bw_den")]
pub fn bw_den_py<'py>(
    py: Python<'py>,
    nb: usize,
    x: PyReadonlyArray1<'py, f64>,
) -> PyResult<(f64, Bound<'py, PyArray1<f64>>)> {
    let (d, cnt) = bw_den(nb, x.as_slice()?).map_err(PyValueError::new_err)?;
    Ok((d, cnt.into_pyarray(py)))
}

/// `bw_den_binned(counts)`.
#[pyfunction]
#[pyo3(name = "bw_den_binned")]
pub fn bw_den_binned_py<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, i32>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(bw_den_binned(x.as_slice()?).into_pyarray(py))
}

/// `bw_ucv` (0), `bw_bcv` (1), `bw_phi4` (2) or `bw_phi6` (3).
#[pyfunction]
#[pyo3(name = "bw_stat")]
pub fn bw_stat_py(
    kind: i32,
    n: i32,
    d: f64,
    cnt: PyReadonlyArray1<'_, f64>,
    h: f64,
) -> PyResult<f64> {
    Ok(bw_stat(kind, n, d, cnt.as_slice()?, h))
}

/// seq.c's `seq.int(from, to, length.out = lout)` of doubles: the ends as
/// given and `from + i by` between (fused), `by = (to - from) / (lout - 1)`;
/// where `to - from` overflows, `by = to/(lout - 1) - from/(lout - 1)` and
/// each value is computed at a quarter of its size and scaled back.
fn seq_int(from: f64, to: f64, lout: usize) -> Vec<f64> {
    let mut out = vec![0.0; lout];
    if lout > 0 {
        out[0] = from;
    }
    if lout > 1 {
        out[lout - 1] = to;
    }
    if lout > 2 {
        let nint = (lout - 1) as f64;
        let del = to - from;
        if del.is_finite() {
            let by = del / nint;
            for (i, o) in out.iter_mut().enumerate().take(lout - 1).skip(1) {
                *o = rfma(i as f64, by, from);
            }
        } else {
            let by = to / nint - from / nint;
            let (f4, b4) = (from / 4.0, by / 4.0);
            for (i, o) in out.iter_mut().enumerate().take(lout - 1).skip(1) {
                *o = rfma(i as f64, b4, f4) * 4.0;
            }
        }
    }
    out
}

/// R's `cos` as R code calls it (arithmetic.c's `Rcos` through
/// `math1_ari`): 1 at 0, `1 - x*x*0.5` below `(12 eps)^(1/4)`.
fn r_cos(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == 0.0 {
        return 1.0;
    }
    if x.abs() < (12.0 * f64::EPSILON).sqrt().sqrt() {
        return 1.0 - x * x * 0.5;
    }
    x.cos()
}

/// `density.default`'s kernel (0 gaussian, 1 epanechnikov, 2 rectangular,
/// 3 triangular, 4 biweight, 5 cosine, 6 optcosine) at `k`, each R
/// operation rounded on its own.
fn kernel_value(kernel: i32, k: f64, bw: f64) -> f64 {
    let pi = std::f64::consts::PI;
    let pi2 = pi * pi;
    let ax = k.abs();
    match kernel {
        0 => dnorm5_scalar(k, 0.0, bw, false),
        1 => {
            let a = bw * 5.0_f64.sqrt();
            let t = ax / a;
            if ax < a {
                3.0 / 4.0 * (1.0 - t * t) / a
            } else {
                0.0
            }
        }
        2 => {
            let a = bw * 3.0_f64.sqrt();
            if ax < a {
                0.5 / a
            } else {
                0.0
            }
        }
        3 => {
            let a = bw * 6.0_f64.sqrt();
            if ax < a {
                (1.0 - ax / a) / a
            } else {
                0.0
            }
        }
        4 => {
            let a = bw * 7.0_f64.sqrt();
            let t = ax / a;
            let u = 1.0 - t * t;
            if ax < a {
                15.0 / 16.0 * (u * u) / a
            } else {
                0.0
            }
        }
        5 => {
            let a = bw / (1.0 / 3.0 - 2.0 / pi2).sqrt();
            if ax < a {
                (1.0 + r_cos(pi * k / a)) / (2.0 * a)
            } else {
                0.0
            }
        }
        _ => {
            let a = bw / (1.0 - 8.0 / pi2).sqrt();
            if ax < a {
                pi / 4.0 * r_cos(pi * k / (2.0 * a)) / a
            } else {
                0.0
            }
        }
    }
}

/// approx.c's `approx1`, linear, NA outside: bisection for the bracketing
/// `x`, an end's `y` where `v` equals it, else `y[i] + (y[j] - y[i]) *
/// ((v - x[i]) / (x[j] - x[i]))` fused.
fn approx1(v: f64, x: &[f64], y: &[f64], na: f64) -> f64 {
    let n = x.len();
    if n == 0 {
        return f64::NAN;
    }
    if v.is_nan() {
        return v;
    }
    let (mut i, mut j) = (0usize, n - 1);
    if v < x[i] || v > x[j] {
        return na;
    }
    while i + 1 < j {
        let ij = (i + j) / 2;
        if v < x[ij] {
            j = ij;
        } else {
            i = ij;
        }
    }
    if v == x[j] {
        return y[j];
    }
    if v == x[i] {
        return y[i];
    }
    rfma(y[j] - y[i], (v - x[i]) / (x[j] - x[i]), y[i])
}

/// `density.default` after the bandwidth: `BinDist` of `x` with weights `w`
/// onto `n` points from `lo` to `up` scaled by `tot_mass`, the kernel at the
/// `2 n` ordinates `seq.int(0, span (up - lo))` mirrored, `fft(fft(y) *
/// Conj(fft(kords)), inverse = TRUE)` (the complex product unfused, as R's
/// C99 multiplication), its real part over `2 n` floored at 0, interpolated
/// from `seq.int(lo, up, n)` onto `seq.int(from, to, n_user)`, R's NA
/// outside it. `None` where `approx` would first drop or merge points: the
/// binning grid not strictly increasing, or a NaN density.
#[allow(clippy::too_many_arguments)]
pub fn density_core(
    x: &[f64],
    w: &[f64],
    tot_mass: f64,
    lo: f64,
    up: f64,
    n: usize,
    kernel: i32,
    bw: f64,
    old_coords: bool,
    from: f64,
    to: f64,
    n_user: usize,
) -> Result<Option<(Vec<f64>, Vec<f64>)>, &'static str> {
    let xords = seq_int(lo, up, n);
    if xords.windows(2).any(|p| p[1] <= p[0]) {
        return Ok(None);
    }
    let y = bin_dist(x, w, lo, up, n);
    let span = if old_coords {
        2.0
    } else {
        (2.0 * n as f64 - 1.0) / (n as f64 - 1.0)
    };
    let mut kords = seq_int(0.0, span * (up - lo), 2 * n);
    for k in 1..n {
        kords[2 * n - k] = -kords[k];
    }
    let mut zy = vec![0.0; 4 * n];
    let mut zk = vec![0.0; 4 * n];
    for i in 0..2 * n {
        zy[2 * i] = y[i] * tot_mass;
        zk[2 * i] = kernel_value(kernel, kords[i], bw);
    }
    fft_interleaved(&mut zy, false)?;
    fft_interleaved(&mut zk, false)?;
    let mut prod = vec![0.0; 4 * n];
    for i in 0..2 * n {
        let (ar, ai) = (zy[2 * i], zy[2 * i + 1]);
        let (br, bi) = (zk[2 * i], -zk[2 * i + 1]);
        prod[2 * i] = ar * br - ai * bi;
        prod[2 * i + 1] = ar * bi + ai * br;
    }
    fft_interleaved(&mut prod, true)?;
    let len_y = (2 * n) as f64;
    let dens: Vec<f64> = (0..n)
        .map(|i| {
            let v = prod[2 * i] / len_y;
            if v > 0.0 || v.is_nan() {
                v
            } else {
                0.0
            }
        })
        .collect();
    if dens.iter().any(|v| v.is_nan()) {
        return Ok(None);
    }
    let na = f64::from_bits(0x7FF8_0000_0000_07A2);
    let xs = seq_int(from, to, n_user);
    let ys = xs.iter().map(|&v| approx1(v, &xords, &dens, na)).collect();
    Ok(Some((xs, ys)))
}

/// `density_core(...)`: `(x, y)`, or `None` where the binning grid has ties.
#[pyfunction]
#[pyo3(name = "density_core")]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn density_core_py<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    w: PyReadonlyArray1<'py, f64>,
    tot_mass: f64,
    lo: f64,
    up: f64,
    n: usize,
    kernel: i32,
    bw: f64,
    old_coords: bool,
    from: f64,
    to: f64,
    n_user: usize,
) -> PyResult<Option<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)>> {
    let (xs, ws) = (x.as_slice()?, w.as_slice()?);
    if xs.len() != ws.len() || n < 2 {
        return Err(PyValueError::new_err("density_core: bad arguments"));
    }
    let r = density_core(
        xs, ws, tot_mass, lo, up, n, kernel, bw, old_coords, from, to, n_user,
    )
    .map_err(PyValueError::new_err)?;
    Ok(r.map(|(a, b)| (a.into_pyarray(py), b.into_pyarray(py))))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(density_core_py, m)?)?;
    m.add_function(wrap_pyfunction!(bin_dist_py, m)?)?;
    m.add_function(wrap_pyfunction!(bw_den_py, m)?)?;
    m.add_function(wrap_pyfunction!(bw_den_binned_py, m)?)?;
    m.add_function(wrap_pyfunction!(bw_stat_py, m)?)?;
    Ok(())
}
