//! The graphics engine's xspline.c (R 4.6.0) as `GEXspline` runs it: the
//! X-spline of Blanc and Schlick through control points in device units,
//! open or closed, worked in 1200ths of an inch and returned in device
//! units, each multiply-add fused as R's arm64 build contracts it; and
//! grid.c `gridXspline`'s trimming of its ends.

use crate::nmath::util::rfma;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

const MAXNUMPTS: usize = 25000;
const LOW_PRECISION: f64 = 1.0;
const MAX_SPLINE_STEP: f64 = 0.2;

/// A device's extent in its own units and its inches per unit.
struct Dev {
    left: f64,
    right: f64,
    bottom: f64,
    top: f64,
    ipr_x: f64,
    ipr_y: f64,
}

impl Dev {
    /// engine.c `toDeviceX(value, GE_INCHES)`
    fn device_x(&self, v: f64) -> f64 {
        let w = self.right - self.left;
        rfma((v / self.ipr_x) / w.abs(), w, self.left)
    }
    fn device_y(&self, v: f64) -> f64 {
        let h = self.top - self.bottom;
        rfma((v / self.ipr_y) / h.abs(), h, self.bottom)
    }
    /// engine.c `fromDeviceX(value, GE_INCHES)`
    fn inches_x(&self, v: f64) -> f64 {
        let w = self.right - self.left;
        (v - self.left) / w * w.abs() * self.ipr_x
    }
    fn inches_y(&self, v: f64) -> f64 {
        let h = self.top - self.bottom;
        (v - self.bottom) / h * h.abs() * self.ipr_y
    }
}

fn f_blend(numerator: f64, denominator: f64) -> f64 {
    let p = 2.0 * denominator * denominator;
    let u = numerator / denominator;
    let u2 = u * u;
    u * u2 * rfma(6.0 - p, u2, rfma(2.0 * p - 15.0, u, 10.0 - p))
}

fn g_blend(u: f64, q: f64) -> f64 {
    let a = rfma(-5.0, q, 4.0);
    let b = rfma(u, a, rfma(14.0, q, -11.0));
    let c = rfma(u, b, rfma(-12.0, q, 8.0));
    let d = rfma(2.0, q, u * c);
    u * rfma(u, d, q)
}

fn h_blend(u: f64, q: f64) -> f64 {
    let u2 = u * u;
    let a = rfma(-2.0, q, -(u * q));
    let b = rfma(2.0, q, u2 * a);
    u * rfma(u, b, q)
}

fn negative_s1(t: f64, s1: f64) -> (f64, f64) {
    (h_blend(-t, -s1), g_blend(t, -s1))
}

fn negative_s2(t: f64, s2: f64) -> (f64, f64) {
    (g_blend(1.0 - t, -s2), h_blend(t - 1.0, -s2))
}

fn positive_s1(k: f64, t: f64, s1: f64) -> (f64, f64) {
    let tk = k + 1.0 + s1;
    let a0 = if t + k + 1.0 < tk {
        f_blend(t + k + 1.0 - tk, k - tk)
    } else {
        0.0
    };
    let tk = k + 1.0 - s1;
    (a0, f_blend(t + k + 1.0 - tk, k + 2.0 - tk))
}

fn positive_s2(k: f64, t: f64, s2: f64) -> (f64, f64) {
    let tk = k + 2.0 + s2;
    let a1 = f_blend(t + k + 1.0 - tk, k + 1.0 - tk);
    let tk = k + 2.0 - s2;
    let a3 = if t + k + 1.0 > tk {
        f_blend(t + k + 1.0 - tk, k + 3.0 - tk)
    } else {
        0.0
    };
    (a1, a3)
}

/// The four weights at `t` of segment `k`, by the signs of its end shapes
/// (`spline_segment_computing`'s branches).
fn blend(k: f64, t: f64, s1: f64, s2: f64) -> [f64; 4] {
    let (a0, a2) = if s1 < 0.0 {
        negative_s1(t, s1)
    } else {
        positive_s1(k, t, s1)
    };
    let (a1, a3) = if s2 < 0.0 {
        negative_s2(t, s2)
    } else {
        positive_s2(k, t, s2)
    };
    [a0, a1, a2, a3]
}

/// `point_computing`: the weighted mean of the four control points.
fn point(a: &[f64; 4], p: &[f64; 4]) -> f64 {
    let weights_sum = a[0] + a[1] + a[2] + a[3];
    rfma(a[3], p[3], rfma(a[2], p[2], rfma(a[0], p[0], a[1] * p[1]))) / weights_sum
}

struct Spline<'a> {
    dev: &'a Dev,
    x: Vec<f64>,
    y: Vec<f64>,
}

impl Spline<'_> {
    /// `add_point`: the point in device units, unless it equals the last
    /// one kept (R compares the new point, in 1200ths of an inch, with
    /// the last kept, in device units).
    fn add(&mut self, x: f64, y: f64) -> Result<(), usize> {
        let n = self.x.len();
        if n >= MAXNUMPTS {
            return Err(n + 200);
        }
        if n > 0 && self.x[n - 1] == x && self.y[n - 1] == y {
            return Ok(());
        }
        self.x.push(self.dev.device_x(x / 1200.0));
        self.y.push(self.dev.device_y(y / 1200.0));
        Ok(())
    }

    fn add_blend(&mut self, a: &[f64; 4], px: &[f64; 4], py: &[f64; 4]) -> Result<(), usize> {
        self.add(point(a, px), point(a, py))
    }
}

/// `step_computing`: the step in `t` along segment `k`, finer for a long
/// or sharply bent segment.
fn step(k: f64, px: &[f64; 4], py: &[f64; 4], s1: f64, s2: f64, dev: &Dev) -> f64 {
    if s1 == 0.0 && s2 == 0.0 {
        return 1.0;
    }
    let (xstart, ystart) = if s1 > 0.0 {
        let (a0, a2) = positive_s1(k, 0.0, s1);
        let (a1, a3) = if s2 < 0.0 {
            negative_s2(0.0, s2)
        } else {
            positive_s2(k, 0.0, s2)
        };
        let a = [a0, a1, a2, a3];
        (point(&a, px), point(&a, py))
    } else {
        (px[1], py[1])
    };
    let (xend, yend) = if s2 > 0.0 {
        let (a0, a2) = if s1 < 0.0 {
            negative_s1(1.0, s1)
        } else {
            positive_s1(k, 1.0, s1)
        };
        let (a1, a3) = positive_s2(k, 1.0, s2);
        let a = [a0, a1, a2, a3];
        (point(&a, px), point(&a, py))
    } else {
        (px[2], py[2])
    };
    let ((a0, a2), (a1, a3)) = if s2 > 0.0 {
        (
            if s1 < 0.0 {
                negative_s1(0.5, s1)
            } else {
                positive_s1(k, 0.5, s1)
            },
            positive_s2(k, 0.5, s2),
        )
    } else if s1 < 0.0 {
        (negative_s1(0.5, s1), negative_s2(0.5, s2))
    } else {
        (positive_s1(k, 0.5, s1), negative_s2(0.5, s2))
    };
    let a = [a0, a1, a2, a3];
    let (xmid, ymid) = (point(&a, px), point(&a, py));
    let xv1 = xstart - xmid;
    let yv1 = ystart - ymid;
    let xv2 = xend - xmid;
    let yv2 = yend - ymid;
    let scal_prod = rfma(xv1, xv2, yv1 * yv2);
    let sides_length_prod = (rfma(xv1, xv1, yv1 * yv1) * rfma(xv2, xv2, yv2 * yv2)).sqrt();
    let angle_cos = if sides_length_prod == 0.0 {
        0.0
    } else {
        scal_prod / sides_length_prod
    };
    let xlength = xend - xstart;
    let ylength = yend - ystart;
    let mut start_to_end_dist = rfma(xlength, xlength, ylength * ylength).sqrt();
    let dev_width = (dev.right - dev.left) * dev.ipr_x * 1200.0;
    let dev_height = (dev.top - dev.bottom) * dev.ipr_y * 1200.0;
    let dev_diag = rfma(dev_width, dev_width, dev_height * dev_height).sqrt();
    if start_to_end_dist > dev_diag {
        start_to_end_dist = dev_diag;
    }
    let mut number_of_steps = start_to_end_dist.sqrt() / 2.0;
    number_of_steps += (((1.0 + angle_cos) * 10.0) as i32) as f64;
    let mut step = if number_of_steps == 0.0 {
        1.0
    } else {
        LOW_PRECISION / number_of_steps
    };
    if step > MAX_SPLINE_STEP || step == 0.0 {
        step = MAX_SPLINE_STEP;
    }
    step
}

/// `spline_segment_computing`: the points at `t = 0, step, 2 step, ...`
/// below 1.
fn segment(
    sp: &mut Spline,
    step: f64,
    k: f64,
    px: &[f64; 4],
    py: &[f64; 4],
    s1: f64,
    s2: f64,
) -> Result<(), usize> {
    let mut t = 0.0;
    while t < 1.0 {
        sp.add_blend(&blend(k, t, s1, s2), px, py)?;
        t += step;
    }
    Ok(())
}

enum Failure {
    Points(&'static str),
    Max(usize),
}

impl From<usize> for Failure {
    fn from(n: usize) -> Self {
        Failure::Max(n)
    }
}

/// engine.c `GEXspline`'s points: y scaled by the device's aspect, the
/// open (`compute_open_spline`) or closed (`compute_closed_spline`)
/// spline, y scaled back.
fn gexspline(
    x: &[f64],
    y: &[f64],
    s: &[f64],
    open: bool,
    rep_ends: bool,
    dev: &Dev,
) -> Result<(Vec<f64>, Vec<f64>), Failure> {
    let n = x.len();
    let asp = dev.ipr_x / dev.ipr_y;
    let ys: Vec<f64> = y.iter().map(|v| v * asp).collect();
    let mut sp = Spline {
        dev,
        x: Vec::new(),
        y: Vec::new(),
    };
    let mut px = [0.0; 4];
    let mut py = [0.0; 4];
    let mut ps = [0.0; 4];
    let copy = |px: &mut [f64; 4], py: &mut [f64; 4], ps: &mut [f64; 4], pi: usize, i: usize| {
        px[pi] = dev.inches_x(x[i % n]) * 1200.0;
        py[pi] = dev.inches_y(ys[i % n]) * 1200.0;
        ps[pi] = s[i % n];
    };
    if open {
        if rep_ends && n < 2 {
            return Err(Failure::Points("there must be at least two control points"));
        }
        if !rep_ends && n < 4 {
            return Err(Failure::Points(
                "there must be at least four control points",
            ));
        }
        if rep_ends {
            copy(&mut px, &mut py, &mut ps, 0, 0);
            copy(&mut px, &mut py, &mut ps, 1, 0);
            copy(&mut px, &mut py, &mut ps, 2, 1);
            copy(&mut px, &mut py, &mut ps, 3, if n == 2 { 1 } else { 2 });
            let mut k = 0usize;
            loop {
                let st = step(k as f64, &px, &py, ps[1], ps[2], dev);
                segment(&mut sp, st, k as f64, &px, &py, ps[1], ps[2])?;
                if k + 3 >= n {
                    break;
                }
                for j in 0..4 {
                    copy(&mut px, &mut py, &mut ps, j, k + j);
                }
                k += 1;
            }
            copy(
                &mut px,
                &mut py,
                &mut ps,
                0,
                if n == 2 { n - 2 } else { n - 3 },
            );
            copy(&mut px, &mut py, &mut ps, 1, n - 2);
            copy(&mut px, &mut py, &mut ps, 2, n - 1);
            copy(&mut px, &mut py, &mut ps, 3, n - 1);
            let st = step(k as f64, &px, &py, ps[1], ps[2], dev);
            segment(&mut sp, st, k as f64, &px, &py, ps[1], ps[2])?;
            sp.add(px[3], py[3])?;
        } else {
            let mut k = 0usize;
            while k + 3 < n {
                for j in 0..4 {
                    copy(&mut px, &mut py, &mut ps, j, k + j);
                }
                let st = step(k as f64, &px, &py, ps[1], ps[2], dev);
                segment(&mut sp, st, k as f64, &px, &py, ps[1], ps[2])?;
                k += 1;
            }
            let a = blend((n - 4) as f64, 1.0, ps[1], ps[2]);
            sp.add_blend(&a, &px, &py)?;
        }
    } else {
        if n < 3 {
            return Err(Failure::Points(
                "There must be at least three control points",
            ));
        }
        copy(&mut px, &mut py, &mut ps, 0, n - 1);
        copy(&mut px, &mut py, &mut ps, 1, 0);
        copy(&mut px, &mut py, &mut ps, 2, 1);
        copy(&mut px, &mut py, &mut ps, 3, 2);
        for k in 0..n {
            let st = step(k as f64, &px, &py, ps[1], ps[2], dev);
            segment(&mut sp, st, k as f64, &px, &py, ps[1], ps[2])?;
            for j in 0..4 {
                copy(&mut px, &mut py, &mut ps, j, k + j);
            }
        }
    }
    let yout = sp.y.iter().map(|v| v / asp).collect();
    Ok((sp.x, yout))
}

/// grid.c `gridXspline`'s trim: identical points dropped from either end.
fn trim_ends(x: &[f64], y: &[f64]) -> (usize, usize) {
    let (mut start, mut end, mut n) = (0usize, x.len().saturating_sub(1), x.len());
    while n > 1 && x[start] == x[start + 1] && y[start] == y[start + 1] {
        start += 1;
        n -= 1;
    }
    while n > 1 && x[end] == x[end - 1] && y[end] == y[end - 1] {
        end -= 1;
        n -= 1;
    }
    (start, end + 1)
}

/// grid.c `gridXspline` for each spline of `npts` control points in `x`,
/// `y` (device units) with shapes `s`, all splines one after another:
/// `GEXspline(x, y, s, open, repEnds)` on a device of extent `left`,
/// `right`, `bottom`, `top` and inches per unit `ipr_x`, `ipr_y`, its
/// points trimmed of identical ones at either end. The points of all
/// splines, concatenated, and each spline's count.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[pyo3(signature = (x, y, s, npts, open, rep_ends, left, right, bottom, top, ipr_x, ipr_y))]
fn grid_xsplines<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    s: PyReadonlyArray1<'py, f64>,
    npts: usize,
    open: bool,
    rep_ends: bool,
    left: f64,
    right: f64,
    bottom: f64,
    top: f64,
    ipr_x: f64,
    ipr_y: f64,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
)> {
    let (xs, ys, ss) = (x.as_slice()?, y.as_slice()?, s.as_slice()?);
    if ys.len() != xs.len() || ss.len() != xs.len() || (npts == 0 && !xs.is_empty()) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "grid_xsplines: x, y and s of different lengths",
        ));
    }
    if npts > 0 && xs.len() % npts != 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "grid_xsplines: not a whole number of splines",
        ));
    }
    let dev = Dev {
        left,
        right,
        bottom,
        top,
        ipr_x,
        ipr_y,
    };
    let (mut px, mut py_, mut counts) = (Vec::new(), Vec::new(), Vec::new());
    for k in 0..xs.len().checked_div(npts).unwrap_or(0) {
        let r = k * npts..(k + 1) * npts;
        match gexspline(&xs[r.clone()], &ys[r.clone()], &ss[r], open, rep_ends, &dev) {
            Ok((sx, sy)) => {
                let (a, b) = trim_ends(&sx, &sy);
                px.extend_from_slice(&sx[a..b]);
                py_.extend_from_slice(&sy[a..b]);
                counts.push((b - a) as i64);
            }
            Err(Failure::Points(msg)) => {
                return Err(pyo3::exceptions::PyValueError::new_err(msg));
            }
            Err(Failure::Max(n)) => {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "add_point - reached MAXNUMPTS ({n})"
                )));
            }
        }
    }
    Ok((
        px.into_pyarray(py),
        py_.into_pyarray(py),
        counts.into_pyarray(py),
    ))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(grid_xsplines, m)?)?;
    Ok(())
}
