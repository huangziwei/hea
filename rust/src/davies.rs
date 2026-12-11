//! Davies (1980)'s algorithm for `Pr(Q < c)`, `Q = sum_j lb[j] X_j +
//! sigma X_0` with `X_j ~ chi^2_{n[j]}(nc[j])` and `X_0 ~ N(0, 1)`, as
//! mgcv's davies.c computes it: the engine of `psum.chisq`. Each `a*b + c`
//! that clang contracts in R's build of davies.c is one `rfma`, the
//! `pow(2, x)` it rewrites is `exp2`, and `|lb|` is ordered by R's heapsort
//! `revsort`, whose tie order the convergence factor sees.

use pyo3::prelude::*;

use crate::nmath::gamma::log1pmx;
use crate::nmath::util::rfma;
use crate::rsort::revsort;

struct Terms<'a> {
    n: &'a [i32],
    lb: &'a [f64],
    nc: &'a [f64],
}

fn ln1(x: f64, first: bool) -> f64 {
    if first {
        x.ln_1p()
    } else {
        log1pmx(x)
    }
}

/// Bound on the tail probability; the cutoff goes to `cx`.
fn errbd(u: f64, cx: &mut f64, sigsq: f64, t: &Terms) -> f64 {
    *cx = u * sigsq;
    let mut sum1 = u * *cx;
    let u = u * 2.0;
    for j in (0..t.lb.len()).rev() {
        let nj = f64::from(t.n[j]);
        let lj = t.lb[j];
        let ncj = t.nc[j];
        let x = u * lj;
        let y = 1.0 - x;
        *cx += lj * (ncj / y + nj) / y;
        let xy = x / y;
        sum1 = rfma(nj, rfma(x, xy, ln1(-x, false)), rfma(ncj * xy, xy, sum1));
    }
    (-0.5 * sum1).exp()
}

/// The cutoff with `Pr(Q > ctff) < accx` when `upn > 0`, else
/// `Pr(Q < ctff) < accx`; `upn` is updated.
fn ctff(accx: f64, upn: &mut f64, mean: f64, lmin: f64, lmax: f64, sigsq: f64, t: &Terms) -> f64 {
    let mut u2 = *upn;
    let mut u1 = 0.0;
    let mut c1 = mean;
    let mut c2 = 0.0;
    let mut cst = 0.0;
    let rb = if u2 > 0.0 { 2.0 * lmax } else { 2.0 * lmin };
    loop {
        if errbd(u2 / rfma(u2, rb, 1.0), &mut c2, sigsq, t) <= accx {
            break;
        }
        u1 = u2;
        c1 = c2;
        u2 *= 2.0;
    }
    loop {
        if (c1 - mean) / (c2 - mean) >= 0.9 {
            break;
        }
        let u = (u1 + u2) * 0.5;
        if errbd(u / rfma(u, rb, 1.0), &mut cst, sigsq, t) > accx {
            u1 = u;
            c1 = cst;
        } else {
            u2 = u;
            c2 = cst;
        }
    }
    *upn = u2;
    c2
}

/// Bound on the integration error from truncating at `u`.
fn truncation(u: f64, tausq: f64, sigsq: f64, t: &Terms) -> f64 {
    let pi = 1.0f64.asin() * 2.0;
    let mut sum1 = 0.0;
    let mut prod2 = 0.0;
    let mut prod3 = 0.0;
    let mut s: i32 = 0;
    let sum2 = (sigsq + tausq) * u * u;
    let mut prod1 = 2.0 * sum2;
    let u = 2.0 * u;
    for j in 0..t.lb.len() {
        let lj = t.lb[j];
        let ncj = t.nc[j];
        let nj = t.n[j];
        let mut x = u * lj;
        x *= x;
        sum1 += ncj * x / (1.0 + x);
        if x > 1.0 {
            prod2 = rfma(f64::from(nj), x.ln(), prod2);
            prod3 = rfma(f64::from(nj), ln1(x, true), prod3);
            s += nj;
        } else {
            prod1 = rfma(f64::from(nj), ln1(x, true), prod1);
        }
    }
    sum1 *= 0.5;
    prod2 += prod1;
    prod3 += prod1;
    let x = rfma(prod2, -0.25, -sum1).exp() / pi;
    let y = rfma(prod3, -0.25, -sum1).exp() / pi;
    let mut err1 = if s == 0 { 1.0 } else { 2.0 * x / f64::from(s) };
    let mut err2 = if prod3 > 1.0 { 2.5 * y } else { 1.0 };
    if err2 < err1 {
        err1 = err2;
    }
    let x = 0.5 * sum2;
    err2 = if x <= y { 1.0 } else { y / x };
    if err1 < err2 {
        err1
    } else {
        err2
    }
}

/// `u` with `truncation(u) < accx` and `truncation(u / 1.2) > accx`.
fn findu(utx: f64, accx: f64, sigsq: f64, t: &Terms) -> f64 {
    let a = [2.0, 1.4, 1.2, 1.1];
    let mut ut = utx;
    let mut u = ut * 0.25;
    if truncation(u, 0.0, sigsq, t) > accx {
        while truncation(ut, 0.0, sigsq, t) > accx {
            ut *= 4.0;
        }
    } else {
        ut = u;
        u /= 4.0;
        while truncation(u, 0.0, sigsq, t) <= accx {
            ut = u;
            u /= 4.0;
        }
    }
    for ai in a {
        u = ut / ai;
        if truncation(u, 0.0, sigsq, t) <= accx {
            ut = u;
        }
    }
    ut
}

/// `nterm + 1` terms at step `interv`, added to `intl` and `ersm`; unless
/// `main`, the integrand is multiplied by `1 - exp(-tausq u^2 / 2)`.
#[allow(clippy::too_many_arguments)]
fn integrate(
    nterm: i32,
    interv: f64,
    tausq: f64,
    main: bool,
    c: f64,
    intl: &mut f64,
    ersm: &mut f64,
    sigsq: f64,
    t: &Terms,
) {
    let pi = 1.0f64.asin() * 2.0;
    let inpi = interv / pi;
    for k in (0..=nterm).rev() {
        let u = (f64::from(k) + 0.5) * interv;
        let mut sum1 = -2.0 * u * c;
        let mut sum2 = sum1.abs();
        let mut sum3 = -0.5 * sigsq * u * u;
        for j in (0..t.lb.len()).rev() {
            let nj = f64::from(t.n[j]);
            let x = 2.0 * t.lb[j] * u;
            let mut y = x * x;
            sum3 = rfma(nj * -0.25, ln1(y, true), sum3);
            y = t.nc[j] * x / (1.0 + y);
            let z = rfma(nj, x.atan(), y);
            sum1 += z;
            sum2 += z.abs();
            sum3 = rfma(x * -0.5, y, sum3);
        }
        let mut x = inpi * sum3.exp() / u;
        if !main {
            x *= 1.0 - (-0.5 * tausq * u * u).exp();
        }
        let s1 = (0.5 * sum1).sin() * x;
        let s2 = 0.5 * sum2 * x;
        *intl += s1;
        *ersm += s2;
    }
}

/// Coefficient of `tausq` in the error of the convergence factor
/// `exp(-tausq u^2 / 2)` at `x`; `fail` when its exponent passes 100.
fn cfe(x: f64, th: &[usize], ln28: f64, t: &Terms, fail: &mut bool) -> f64 {
    let pi = 1.0f64.asin() * 2.0;
    let mut axl = x.abs();
    let sxl = if x < 0.0 { -1.0 } else { 1.0 };
    let mut sum1 = 0.0;
    for j in (0..th.len()).rev() {
        let tj = th[j];
        if t.lb[tj] * sxl > 0.0 {
            let lj = t.lb[tj].abs();
            let axl1 = rfma(-lj, f64::from(t.n[tj]) + t.nc[tj], axl);
            let axl2 = lj / ln28;
            if axl1 > axl2 {
                axl = axl1;
            } else {
                if axl > axl2 {
                    axl = axl2;
                }
                sum1 = (axl - axl1) / lj;
                for k in (0..j).rev() {
                    sum1 += f64::from(t.n[th[k]]) + t.nc[th[k]];
                }
                break;
            }
        }
    }
    if sum1 > 100.0 {
        *fail = true;
        1.0
    } else {
        *fail = false;
        (sum1 * 0.25).exp2() / (pi * axl * axl)
    }
}

/// C's `(int) floor(x)` on arm64 (`fcvtzs`): saturating, NaN to 0. The
/// counts it gives are then stepped with arm64's wrapping integer add.
fn c_floor_int(x: f64) -> i32 {
    x.floor() as i32
}

/// davies.c's `davies`: `(c, ifault)` as it leaves them in `*c` and
/// `*ifault` (an invalid parameter leaves `c` as given).
pub fn davies(
    lb: &[f64],
    nc: &[f64],
    n: &[i32],
    sigma: f64,
    c: f64,
    lim: i32,
    acc: f64,
) -> (f64, i32) {
    let t = Terms { n, lb, nc };
    let r = lb.len();
    let mut lim = lim;
    let ln28 = 2.0f64.ln() / 8.0;
    let pi = 1.0f64.asin() * 2.0;
    let mut intl = 0.0;
    let mut ersm = 0.0;
    let mut acc1 = acc;
    let mut fail = false;
    let mut alb: Vec<f64> = lb.iter().map(|v| v.abs()).collect();
    let mut th: Vec<usize> = (0..r).collect();
    revsort(&mut alb, &mut th);

    let mut sd = sigma * sigma;
    let mut sigsq = sd;
    let mut lmax = 0.0;
    let mut lmin = 0.0;
    let mut mean = 0.0;
    for j in 0..r {
        let nj = n[j];
        let lj = lb[j];
        let ncj = nc[j];
        if nj < 0 || ncj < 0.0 {
            return (c, 3);
        }
        let njf = f64::from(nj);
        sd = rfma(lj * lj, rfma(njf, 2.0, 4.0 * ncj), sd);
        mean = rfma(lj, njf + ncj, mean);
        if lmax < lj {
            lmax = lj;
        } else if lmin > lj {
            lmin = lj;
        }
    }
    if sd == 0.0 {
        return (if c > 0.0 { 1.0 } else { 0.0 }, 0);
    }
    if lmin == 0.0 && lmax == 0.0 && sigma == 0.0 {
        return (c, 3);
    }
    sd = sd.sqrt();
    let almx = if lmax < -lmin { -lmin } else { lmax };

    let mut utx = 16.0 / sd;
    let mut up = 4.5 / sd;
    let mut un = -up;

    utx = findu(utx, 0.5 * acc1, sigsq, &t);

    if c != 0.0 && almx > 0.07 * sd {
        let tausq = 0.25 * acc1 / cfe(c, &th, ln28, &t, &mut fail);
        if !fail && truncation(utx, tausq, sigsq, &t) < 0.2 * acc1 {
            sigsq += tausq;
            utx = findu(utx, 0.25 * acc1, sigsq, &t);
        }
    }
    acc1 *= 0.5;

    let mut intv;
    let mut nt;
    loop {
        let d1 = ctff(acc1, &mut up, mean, lmin, lmax, sigsq, &t) - c;
        if d1 < 0.0 {
            return (1.0, 0);
        }
        let d2 = c - ctff(acc1, &mut un, mean, lmin, lmax, sigsq, &t);
        if d2 < 0.0 {
            return (0.0, 0);
        }
        intv = if d1 > d2 {
            2.0 * pi / d1
        } else {
            2.0 * pi / d2
        };
        let x = utx / intv;
        nt = c_floor_int(x);
        if x - f64::from(nt) > 0.5 {
            nt = nt.wrapping_add(1);
        }
        let x = 3.0 / acc1.sqrt();
        let mut ntm = c_floor_int(x);
        if x - f64::from(ntm) > 0.5 {
            ntm = ntm.wrapping_add(1);
        }
        if f64::from(nt) > f64::from(ntm) * 1.5 {
            let intv1 = utx / f64::from(ntm);
            let x = 2.0 * pi / intv1;
            if x <= c.abs() {
                break;
            }
            let cf1 = cfe(c - x, &th, ln28, &t, &mut fail);
            let cf2 = cfe(c + x, &th, ln28, &t, &mut fail);
            let tausq = 0.33 * acc1 / (1.1 * (cf1 + cf2));
            if fail {
                break;
            }
            acc1 *= 0.67;
            if ntm > lim {
                return (-1.0, 0);
            }
            integrate(ntm, intv1, tausq, false, c, &mut intl, &mut ersm, sigsq, &t);
            lim = lim.wrapping_sub(ntm);
            sigsq += tausq;
            utx = findu(utx, 0.25 * acc1, sigsq, &t);
            acc1 *= 0.75;
        } else {
            break;
        }
    }
    if nt > lim {
        return (-1.0, 1);
    }
    integrate(nt, intv, 0.0, true, c, &mut intl, &mut ersm, sigsq, &t);
    let cdf = 0.5 - intl;
    let x = ersm + acc / 10.0;
    let mut ifault = 0;
    let mut jm = 1.0;
    for _ in 0..4 {
        if jm * x == jm * ersm {
            ifault = 2;
        }
        jm *= 2.0;
    }
    (cdf, ifault)
}

/// R's `as.integer` of a double: toward zero, NA (`INT_MIN`) outside the
/// `int` range or for NaN.
fn r_as_integer(x: f64) -> i32 {
    if x.is_nan() || x >= 2147483648.0 || x <= -2147483649.0 {
        i32::MIN
    } else {
        x as i32
    }
}

/// mgcv's `.C(C_davies, ...)` for one `c`, with `n` given as R's doubles
/// (`as.integer` applied here); an absent `nc` is 0 and an absent `n` is 1
/// for every term. Returns `(c, ifault)`.
#[pyfunction]
#[pyo3(name = "davies", signature = (lb, nc, n, sigma, c, lim, acc))]
#[allow(clippy::too_many_arguments)]
fn davies_py(
    lb: numpy::PyReadonlyArray1<'_, f64>,
    nc: Option<numpy::PyReadonlyArray1<'_, f64>>,
    n: Option<numpy::PyReadonlyArray1<'_, f64>>,
    sigma: f64,
    c: f64,
    lim: i32,
    acc: f64,
) -> PyResult<(f64, i32)> {
    let lb: Vec<f64> = lb.as_array().iter().copied().collect();
    let r = lb.len();
    let nc: Vec<f64> = match nc {
        Some(a) => a.as_array().iter().copied().collect(),
        None => vec![0.0; r],
    };
    let n: Vec<i32> = match n {
        Some(a) => a.as_array().iter().map(|&v| r_as_integer(v)).collect(),
        None => vec![1; r],
    };
    if nc.len() != r || n.len() != r {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "davies: lb, nc and n differ in length",
        ));
    }
    Ok(davies(&lb, &nc, &n, sigma, c, lim, acc))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(davies_py, m)?)?;
    Ok(())
}
