//! mgcv's spline on the sphere (`s(bs = "sos")`): the reproducing kernel
//! `rksos` (misc.c) that `makeR` evaluates at `cos(gamma)` for every pair of
//! data point and knot when `m = 0` (smooth.r:2938).

use pyo3::prelude::*;

use crate::nmath::util::rfma;

/// `rksos` at one `x`, as misc.c's loop computes it. For `x <= 0`, clamped
/// at -1: `1 - pi^2/6` plus the dilogarithm series `sum xi^k / k^2` at
/// `xi = x/2 + 1/2`, stopping after the first term below `eps`. Otherwise,
/// clamped at 1: `1 - log(1/2 + x/2) log(1/2 - x/2)`, which clang
/// contracts (or 1 at `x = 1`), minus the series at `xi = 1/2 - x/2`,
/// stopping once the running power falls below `eps`. Each series runs at
/// most 999 terms.
fn rksos1(x: f64, eps: f64) -> f64 {
    let dl1 = 0.0f64.acos() * 2.0;
    let dl1 = dl1 * dl1 / 6.0;
    let mut xi = x;
    let mut rk;
    if xi <= 0.0 {
        if xi < -1.0 {
            xi = -1.0;
        }
        rk = 1.0 - dl1;
        xi = xi / 2.0 + 0.5;
        let mut xk = xi;
        for k in 1..1000_i32 {
            let xx = xk / f64::from(k * k);
            rk += xx;
            xk *= xi;
            if xx < eps {
                break;
            }
        }
    } else {
        if xi > 1.0 {
            xi = 1.0;
        }
        rk = if xi / 2.0 >= 0.5 {
            1.0
        } else {
            rfma(-(0.5 + xi / 2.0).ln(), (0.5 - xi / 2.0).ln(), 1.0)
        };
        xi = 0.5 - xi / 2.0;
        let mut xk = xi;
        for k in 1..1000_i32 {
            let xx = xk / f64::from(k * k);
            rk -= xx;
            xk *= xi;
            if xk < eps {
                break;
            }
        }
    }
    rk
}

/// mgcv's `rksos` over a vector (misc.c:39), each element on its own, so
/// long vectors are mapped on separate threads.
#[pyfunction]
fn rksos<'py>(
    py: Python<'py>,
    x: numpy::PyReadonlyArray1<'py, f64>,
    eps: f64,
) -> Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    let x = x.as_array();
    let out: Vec<f64> = match x.as_slice() {
        Some(s) => crate::par::map1(py, s, |v| rksos1(v, eps)),
        None => x.iter().map(|&v| rksos1(v, eps)).collect(),
    };
    out.into_pyarray(py)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rksos, m)?)?;
    Ok(())
}
