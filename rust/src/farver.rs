//! scales' `colour_ramp` evaluated: each value's CIELAB channels
//! interpolated linearly between the knots (stats `approx1`, NA outside
//! them), converted back to sRGB as farver's ColorSpace `LabConverter`
//! does (D65 white) and written as `#RRGGBB[AA]` as farver's
//! `encode_c` does. Sums are fused as R's arm64 build contracts them.
//! Also grDevices' hex writer for colours already on 0 to 255.

use crate::nmath::util::rfma;
use crate::par::PAR_THRESHOLD;
use numpy::PyReadonlyArray1;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString};
use rayon::prelude::*;
use std::collections::HashMap;

const HEX: &[u8; 16] = b"0123456789ABCDEF";
// the code of a missing colour, beyond any `#RRGGBB[AA]` code
const NA_CODE: u64 = u64::MAX;

/// stats `approx1` with `rule = 1`: NaN outside `[x[0], x[n-1]]`.
fn approx1(v: f64, x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    if n == 0 {
        return f64::NAN;
    }
    let (mut i, mut j) = (0usize, n - 1);
    if v < x[i] || v > x[j] {
        return f64::NAN;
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

fn gamma(c: f64) -> f64 {
    let c = if c > 0.0031308 {
        rfma(1.055, c.powf(1.0 / 2.4), -0.055)
    } else {
        12.92 * c
    };
    c * 255.0
}

/// `Lab::Cap` then `LabConverter::ToColor`: 0-255 channels.
fn lab_to_rgb(l: f64, a: f64, b: f64, white: &[f64; 3]) -> [f64; 3] {
    let l = if l < 0.0 { 0.0 } else { l.min(100.0) };
    let y = (l + 16.0) / 116.0;
    let x = a / 500.0 + y;
    let z = y - b / 200.0;
    let k = 16.0 / 116.0;
    let f = |t: f64, w: f64| {
        let t3 = t * t * t;
        (if t3 > 0.008856 { t3 } else { (t - k) / 7.787 }) * w / 100.0
    };
    let (x, y, z) = (f(x, white[0]), f(y, white[1]), f(z, white[2]));
    let r = rfma(z, -0.4985314, rfma(x, 3.2404542, y * -1.5371385));
    let g = rfma(z, 0.0415560, rfma(x, -0.9692660, y * 1.8760108));
    let bb = rfma(z, 1.0572252, rfma(x, 0.0556434, y * -0.2040259));
    [gamma(r), gamma(g), gamma(bb)]
}

/// farver's `cap0255(double2int(v))`.
fn channel(v: f64) -> u32 {
    let r = v.round_ties_even();
    if r < 0.0 {
        0
    } else if r > 255.0 {
        255
    } else {
        r as u32
    }
}

/// The colours of `colour_ramp` at `v`: `x_in` the knots, `l`, `a`, `b`
/// the knots' CIELAB channels and `alpha` their alphas (None when every
/// one is opaque). A value outside the knots or NaN gives None. With one
/// value a single alpha is written even when opaque, unless it is 1/255;
/// with more, an opaque alpha is not written (farver's `encode_c`).
#[pyfunction]
#[pyo3(signature = (x_in, l, a, b, alpha, v))]
pub fn colour_ramp_hex<'py>(
    py: Python<'py>,
    x_in: PyReadonlyArray1<'py, f64>,
    l: PyReadonlyArray1<'py, f64>,
    a: PyReadonlyArray1<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    alpha: Option<PyReadonlyArray1<'py, f64>>,
    v: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyList>> {
    let xs = x_in.as_slice()?;
    let (ls, as_, bs) = (l.as_slice()?, a.as_slice()?, b.as_slice()?);
    let alphas = match &alpha {
        Some(arr) => Some(arr.as_slice()?),
        None => None,
    };
    let vs = v.as_slice()?;
    let t = 100.0 / 0.32902;
    let white = [t * 0.31271, 100.0, t * (1.0 - (0.31271 + 0.32902))];
    let single = vs.len() == 1;
    let code = |vi: f64| -> u64 {
        if vi.is_nan() {
            return NA_CODE;
        }
        let (li, ai, bi) = (
            approx1(vi, xs, ls),
            approx1(vi, xs, as_),
            approx1(vi, xs, bs),
        );
        if !(li.is_finite() && ai.is_finite() && bi.is_finite()) {
            return NA_CODE;
        }
        // 256: no alpha written
        let mut aa: u32 = 256;
        if let Some(al) = alphas {
            let av = approx1(vi, xs, al) * 255.0;
            if single {
                if !(av.is_nan() || av == 1.0) {
                    aa = if av.is_finite() { channel(av) } else { 255 };
                }
            } else {
                let num = if av.is_finite() { channel(av) } else { 0 };
                if num != 255 {
                    aa = num;
                }
            }
        }
        let rgb = lab_to_rgb(li, ai, bi, &white);
        let (r, g, bb) = (channel(rgb[0]), channel(rgb[1]), channel(rgb[2]));
        ((r as u64) << 40) | ((g as u64) << 24) | ((bb as u64) << 12) | aa as u64
    };
    let codes: Vec<u64> = if vs.len() >= PAR_THRESHOLD {
        py.allow_threads(|| vs.par_iter().map(|&vi| code(vi)).collect())
    } else {
        vs.iter().map(|&vi| code(vi)).collect()
    };
    hex_list(py, &codes)
}

/// The colour codes as a list of `#RRGGBB[AA]` strings (`None` for
/// [`NA_CODE`]), one string object per distinct colour.
fn hex_list<'py>(py: Python<'py>, codes: &[u64]) -> PyResult<Bound<'py, PyList>> {
    let mut cache: HashMap<u64, Bound<'py, PyString>> = HashMap::new();
    let none = py.None().into_bound(py);
    let out = PyList::empty(py);
    for &key in codes {
        if key == NA_CODE {
            out.append(&none)?;
            continue;
        }
        let s = match cache.get(&key) {
            Some(s) => s.clone(),
            None => {
                let s = PyString::new(py, &hex_of(key));
                cache.insert(key, s.clone());
                s
            }
        };
        out.append(s)?;
    }
    Ok(out)
}

/// grDevices `RGB2rgb` / `RGBA2rgb` over channels already scaled to 0 to
/// 255: `#RRGGBB`, or `#RRGGBBAA` with `alpha`.
#[pyfunction]
#[pyo3(signature = (r, g, b, alpha=None))]
pub fn rgb_hex<'py>(
    py: Python<'py>,
    r: PyReadonlyArray1<'py, i64>,
    g: PyReadonlyArray1<'py, i64>,
    b: PyReadonlyArray1<'py, i64>,
    alpha: Option<PyReadonlyArray1<'py, i64>>,
) -> PyResult<Bound<'py, PyList>> {
    let (rs, gs, bs) = (r.as_slice()?, g.as_slice()?, b.as_slice()?);
    let al = match &alpha {
        Some(arr) => Some(arr.as_slice()?),
        None => None,
    };
    let n = rs.len();
    if gs.len() != n || bs.len() != n || al.is_some_and(|a| a.len() != n) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "rgb_hex: channels of different lengths",
        ));
    }
    let codes: Vec<u64> = (0..n)
        .map(|i| {
            let aa = al.map_or(256, |a| (a[i] & 255) as u64);
            (((rs[i] & 255) as u64) << 40)
                | (((gs[i] & 255) as u64) << 24)
                | (((bs[i] & 255) as u64) << 12)
                | aa
        })
        .collect();
    hex_list(py, &codes)
}

/// `#RRGGBB[AA]` of a colour code.
fn hex_of(key: u64) -> String {
    let (r, g, b, aa) = (
        (key >> 40) & 255,
        (key >> 24) & 255,
        (key >> 12) & 255,
        key & 511,
    );
    let mut s = String::with_capacity(9);
    s.push('#');
    for c in [r, g, b] {
        s.push(HEX[(c >> 4) as usize] as char);
        s.push(HEX[(c & 15) as usize] as char);
    }
    if aa < 256 {
        s.push(HEX[(aa >> 4) as usize] as char);
        s.push(HEX[(aa & 15) as usize] as char);
    }
    s
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(colour_ramp_hex, m)?)?;
    m.add_function(wrap_pyfunction!(rgb_hex, m)?)?;
    Ok(())
}
