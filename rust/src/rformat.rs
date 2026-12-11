//! R 4.6.0's `as.character` of doubles. coerce.c's `coerceToString` calls
//! printutils.c's `StringFromReal` on each element: format.c's `formatReal`
//! of that one element at `R_print.digits = DBL_DIG` (15) and
//! `R_print.scipen = 0`, then `EncodeRealDrop0` (C's `%*.*e` or `%*.*f`,
//! the zeros after the decimal point dropped), and NA for `ISNA`.
//! `scientific` is the branch R takes where `long double` is no wider than
//! `double`, as on arm64. Its `Rexp10` is `pow(10, k)`, which libR calls as
//! `__exp10`; the two agree at every integer `k` it is called with.

use crate::par::PAR_THRESHOLD;
use numpy::PyReadonlyArray1;
use pyo3::prelude::*;
use rayon::prelude::*;

const TBL: [f64; 23] = [
    1e00, 1e01, 1e02, 1e03, 1e04, 1e05, 1e06, 1e07, 1e08, 1e09, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
    1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];
const KP_MAX: i32 = 22;
const DIGITS: i32 = 15;
const R_DEC_MIN_EXPONENT: i32 = -308;

/// format.c `scientific`: `(neg, kpower, nsig, roundingwidens)` with `|x| =
/// alpha * 10^kpower`, `1 <= alpha < 10`, `nsig` the significant digits of
/// `alpha` rounded to `DIGITS`, and whether that rounding widens `x`.
fn scientific(x: f64) -> (bool, i32, i32, bool) {
    if x == 0.0 {
        return (false, 0, 1, false);
    }
    let (neg, r) = if x < 0.0 { (true, -x) } else { (false, x) };
    let mut kp = r.log10().floor() as i32 - DIGITS + 1;
    let mut r_prec = r;
    if kp.abs() <= KP_MAX {
        if kp >= 0 {
            r_prec /= TBL[kp as usize];
        } else {
            r_prec *= TBL[(-kp) as usize];
        }
    } else if kp <= R_DEC_MIN_EXPONENT {
        r_prec = (r_prec * 1e303) / 10f64.powf(f64::from(kp + 303));
    } else {
        r_prec /= 10f64.powf(f64::from(kp));
    }
    if r_prec < TBL[(DIGITS - 1) as usize] {
        r_prec *= 10.0;
        kp -= 1;
    }
    let mut alpha = r_prec.round_ties_even();
    let mut nsig = DIGITS;
    for _ in 1..=DIGITS {
        alpha /= 10.0;
        if alpha == alpha.floor() {
            nsig -= 1;
        } else {
            break;
        }
    }
    if nsig == 0 {
        nsig = 1;
        kp += 1;
    }
    let kpower = kp + DIGITS - 1;
    let rgt = (DIGITS - kpower).clamp(0, KP_MAX);
    let fuzz = 0.5 / TBL[rgt as usize];
    let roundingwidens = kpower > 0 && kpower <= KP_MAX && r < TBL[kpower as usize] - fuzz;
    (neg, kpower, nsig, roundingwidens)
}

/// `formatReal(&x, 1, &w, &d, &e, 0)` of one finite `x`: the field width,
/// the decimals and the exponent digits less one (0 for fixed notation).
fn format_real(x: f64) -> (usize, usize, i32) {
    let (neg, kpower, nsig, roundingwidens) = scientific(x);
    let neg = i32::from(neg);
    let mut left = kpower + 1;
    if roundingwidens {
        left -= 1;
    }
    let sleft = neg + if left <= 0 { 1 } else { left };
    let right = nsig - left;
    let (mxl, mnl, mxns) = (left, left, nsig);
    let mxsl = if mxl < 0 { 1 + neg } else { sleft };
    let rgt = right.max(0);
    let w_f = mxsl + rgt + i32::from(rgt != 0);
    let mut e = if mxl > 100 || mnl <= -99 { 2 } else { 1 };
    let mut d = mxns - 1;
    let mut w = neg + i32::from(d > 0) + d + 4 + e;
    if w_f <= w {
        e = 0;
        d = rgt;
        w = w_f;
    }
    (w as usize, d as usize, e)
}

/// C's `%.*e`: Rust's digits (both round an exact tie to even) with C's
/// exponent, a sign and at least two digits.
fn c_exponential(x: f64, d: usize) -> String {
    let s = format!("{x:.d$e}");
    let (mantissa, exp) = s.split_once('e').unwrap_or((&s, "0"));
    let k: i32 = exp.parse().unwrap_or(0);
    format!(
        "{mantissa}e{}{:02}",
        if k < 0 { '-' } else { '+' },
        k.unsigned_abs()
    )
}

/// printutils.c `EncodeRealDrop0` of a finite `x` (`OutDec` ".").
fn encode_real_drop0(x: f64, w: usize, d: usize, e: i32) -> String {
    let x = if x == 0.0 { 0.0 } else { x };
    let body = if e != 0 {
        c_exponential(x, d)
    } else {
        format!("{x:.d$}")
    };
    let mut s = format!("{body:>w$}");
    if let Some(dot) = s.find('.') {
        let bytes = s.as_bytes();
        let mut replace = dot;
        let mut p = dot + 1;
        while p < bytes.len() && bytes[p].is_ascii_digit() {
            p += 1;
            if bytes[p - 1] != b'0' {
                replace = p;
            }
        }
        if replace != p {
            s.replace_range(replace..p, "");
        }
    }
    s
}

/// `R_IsNA`: a NaN whose low word is 1954.
fn r_isna(x: f64) -> bool {
    x.is_nan() && (x.to_bits() & 0xFFFF_FFFF) == 1954
}

/// printutils.c `StringFromReal`: `None` for NA, else `as.character(x)`.
pub fn string_from_real(x: f64) -> Option<String> {
    if r_isna(x) {
        return None;
    }
    if !x.is_finite() {
        return Some(
            if x.is_nan() {
                "NaN"
            } else if x > 0.0 {
                "Inf"
            } else {
                "-Inf"
            }
            .to_string(),
        );
    }
    let (w, d, e) = format_real(x);
    Some(encode_real_drop0(x, w, d, e))
}

/// `as.character` of each double; `None` where R's is `NA_character_`.
#[pyfunction]
#[pyo3(name = "r_as_character_f64")]
pub fn r_as_character_f64_py(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
) -> PyResult<Vec<Option<String>>> {
    let xs = x.as_slice()?;
    Ok(if xs.len() >= PAR_THRESHOLD {
        py.allow_threads(|| xs.par_iter().map(|&v| string_from_real(v)).collect())
    } else {
        xs.iter().map(|&v| string_from_real(v)).collect()
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(r_as_character_f64_py, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn r_values() {
        let cases: [(f64, &str); 12] = [
            (1.0, "1"),
            (1.5, "1.5"),
            (1e15, "1e+15"),
            (1e16, "1e+16"),
            (123_456_789_012.0, "123456789012"),
            (0.1 + 0.2, "0.3"),
            (-0.0, "0"),
            (1.0 / 3.0, "0.333333333333333"),
            (1e5, "1e+05"),
            (1e-20, "1e-20"),
            (100_000.0, "1e+05"),
            (123_456.0, "123456"),
        ];
        for (x, want) in cases {
            assert_eq!(string_from_real(x).as_deref(), Some(want), "{x}");
        }
        assert_eq!(string_from_real(f64::NAN).as_deref(), Some("NaN"));
        assert_eq!(string_from_real(f64::NEG_INFINITY).as_deref(), Some("-Inf"));
        assert_eq!(
            string_from_real(f64::from_bits(0x7FF0_0000_0000_07A2)),
            None
        );
    }
}
