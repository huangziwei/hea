//! nmath's fround.c: R's `round(x, digits)`.

use super::util::r_pow_di;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use rayon::prelude::*;

const MAX10E: i32 = 308;
const MAX_DIGITS: f64 = 323.0;
const DBL_DIG: f64 = 15.0;
const M_LOG10_2: f64 = std::f64::consts::LOG10_2;

/// C `logb` of a positive finite double: its binary exponent, subnormals
/// included.
fn logb(x: f64) -> f64 {
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i64;
    if e == 0 {
        let m = bits & 0x000f_ffff_ffff_ffff;
        (-1011 - i64::from(m.leading_zeros())) as f64
    } else {
        (e - 1023) as f64
    }
}

/// `fround(x, digits)`: unless `log10(|x|) + dig` (from `logb`) exceeds
/// 15, the nearer of `floor(x 10^dig) / 10^dig` and `ceil(x 10^dig) /
/// 10^dig` (the even one on a tie), the power taken in two steps past
/// `10^308`; zero digits is `nearbyint`.
pub fn fround(x: f64, digits: f64) -> f64 {
    if x.is_nan() || digits.is_nan() {
        return x + digits;
    }
    if !x.is_finite() {
        return x;
    }
    if digits > MAX_DIGITS || x == 0.0 {
        return x;
    } else if digits < -(MAX10E as f64) {
        return 0.0;
    } else if digits == 0.0 {
        return x.round_ties_even();
    }
    let dig = (digits + 0.5).floor() as i32;
    let mut sgn = 1.0;
    let mut x = x;
    if x < 0.0 {
        sgn = -1.0;
        x = -x;
    }
    let l10x = M_LOG10_2 * (0.5 + logb(x));
    if l10x + f64::from(dig) > DBL_DIG {
        return sgn * x;
    }
    let (i10, xd, xu);
    if dig <= MAX10E {
        let pow10 = r_pow_di(10.0, i64::from(dig));
        let x10 = x * pow10;
        i10 = x10.floor();
        xd = i10 / pow10;
        xu = x10.ceil() / pow10;
    } else {
        let e10 = dig - MAX10E;
        let p10 = r_pow_di(10.0, i64::from(e10));
        let pow10 = r_pow_di(10.0, i64::from(MAX10E));
        let x10 = (x * pow10) * p10;
        i10 = x10.floor();
        xd = i10 / pow10 / p10;
        xu = x10.ceil() / pow10 / p10;
    }
    let du = xu - x;
    let dd = x - xd;
    sgn * if du < dd || (i10 % 2.0 == 1.0 && du == dd) {
        xu
    } else {
        xd
    }
}

/// [`fround`] over an array with one `digits`, in parallel over long ones.
#[pyfunction]
pub fn fround_vec<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    digits: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let xs = x.as_slice()?;
    let out: Vec<f64> = if xs.len() >= crate::par::PAR_THRESHOLD {
        py.allow_threads(|| xs.par_iter().map(|&v| fround(v, digits)).collect())
    } else {
        xs.iter().map(|&v| fround(v, digits)).collect()
    };
    Ok(out.into_pyarray(py))
}
