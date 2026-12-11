//! mgcv's multivariate normal log likelihood: a mechanical port of the C
//! `mvn_ll` (src/mvn.c:15-268), the log likelihood of the `m`-dimensional
//! Gaussian model, its gradient and Hessian in the coefficients, and, given
//! the coefficients' derivatives in the log smoothing parameters, the
//! Hessian's derivatives.
//!
//! The arithmetic is mgcv.so's on arm64: clang contracts every `x += a*b*c`
//! into `fma(a*b, c, x)` and `x -= a*b` into `fma(-a, b, x)`; the inner
//! product of two columns of `R` in the Hessian's mean block is an in-order
//! reduction of eight rounded products at a time once it has eight terms
//! (`strict8`). The products are mgcv's BLAS calls: `dgemv` for each linear
//! predictor, `dgemm` for `mgcv_pmmult` on distinct operands, `dsyrk` for
//! `getXXt` on `(y - mu)(y - mu)'`.

use crate::lapack::blas::{dgemm, dgemv, dsyrk};
use crate::nmath::util::rfma;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

/// `s = 0; for (k) s += a[k]*b[k];` as mgcv.so compiles the mean block's
/// `rip` loop (mvn.c:131): with eight or more terms the first
/// `8 floor(len/8)` products are rounded and added in order, unfused; the
/// rest are fused.
fn strict8_dot(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len();
    let nv = if len >= 8 { len - len % 8 } else { 0 };
    let mut s = 0.0f64;
    for k in 0..nv {
        s += a[k] * b[k];
    }
    for k in nv..len {
        s = rfma(a[k], b[k], s);
    }
    s
}

/// The outputs of `mvn_ll`: the log likelihood, its gradient, its Hessian
/// (`nb x nb`, column-major) and `nsp` Hessian derivatives (each
/// `nb x nb`, column-major, one after another).
pub struct MvnLl {
    pub ll: f64,
    pub lb: Vec<f64>,
    pub lbb: Vec<f64>,
    pub dh: Vec<f64>,
}

/// `mvn_ll(y, X, XX, beta, n, lpi, m, ...)` with `nt = 1`. `y` is the
/// `m x n` matrix `t(y)`, column-major; `x` the `n`-row model matrix,
/// column-major, whose linear predictor `l` has columns `lpi[l-1]` to
/// `lpi[l]-1` (`lpi[-1] = 0`); `xx` the `ncoef x ncoef` matrix mgcv carries
/// as `attr(X, "XX")`; `beta` the `ncoef` coefficients followed by the
/// `m(m+1)/2` parameters of the precision matrix's Choleski factor; `dbeta`
/// the `nb x nsp` derivatives of `beta`, column-major (read when
/// `nsp > 0`).
#[allow(clippy::too_many_arguments)]
pub fn mvn_ll(
    y: &[f64],
    x: &[f64],
    xx: &[f64],
    beta: &[f64],
    n: usize,
    lpi: &[i32],
    dbeta: &[f64],
    nsp: usize,
) -> MvnLl {
    let m = lpi.len();
    let ntheta = m * (m + 1) / 2;
    let ncoef = lpi[m - 1] as usize;
    let nb = ncoef + ntheta;
    let mut y = y.to_vec();

    // the Choleski factor of the precision matrix (mvn.c:39-54)
    let mut r = vec![0.0f64; m * m];
    let theta = &beta[ncoef..];
    let mut ldet_r = 0.0f64;
    let mut rri = vec![0usize; ntheta];
    let mut rci = vec![0usize; ntheta];
    let mut deriv_theta = vec![0.0f64; ntheta];
    let mut k = 0usize;
    for i in 0..m {
        deriv_theta[k] = theta[k].exp();
        r[i + m * i] = deriv_theta[k];
        ldet_r += theta[k];
        rri[k] = i;
        rci[k] = i;
        k += 1;
        for j in (i + 1)..m {
            r[i + m * j] = theta[k];
            deriv_theta[k] = 1.0;
            rri[k] = i;
            rci[k] = j;
            k += 1;
        }
    }

    // the l-th model matrix: its first column and its number of columns
    let block = |l: usize| -> (usize, usize) {
        if l == 0 {
            (0, lpi[0] as usize)
        } else {
            (lpi[l - 1] as usize, (lpi[l] - lpi[l - 1]) as usize)
        }
    };

    // y - mu (mvn.c:56-64)
    let mut mu = vec![0.0f64; n];
    for l in 0..m {
        let (c0, pl) = block(l);
        unsafe {
            dgemv(
                b'N',
                n as i32,
                pl as i32,
                1.0,
                x[n * c0..].as_ptr(),
                n as i32,
                beta[c0..].as_ptr(),
                1,
                0.0,
                mu.as_mut_ptr(),
                1,
            );
        }
        for (o, &mu_o) in mu.iter().enumerate() {
            y[l + o * m] -= mu_o;
        }
    }

    // R(y - mu) (mvn.c:67-68)
    let mut rymu = vec![0.0f64; n * m];
    if n > 0 {
        unsafe {
            dgemm(
                b'N',
                b'N',
                m as i32,
                n as i32,
                m as i32,
                1.0,
                r.as_ptr(),
                m as i32,
                y.as_ptr(),
                m as i32,
                0.0,
                rymu.as_mut_ptr(),
                m as i32,
            );
        }
    }

    // the log likelihood (mvn.c:70-71)
    let mut ll = 0.0f64;
    for &v in &rymu {
        ll = rfma(v, v, ll);
    }
    ll = rfma(ldet_r, n as f64, ll * -0.5);

    // the gradient: first the coefficients of the linear predictors
    // (mvn.c:75-87)
    let mut lb = vec![0.0f64; nb];
    let mut p = 0usize;
    for l in 0..m {
        let (c0, pl) = block(l);
        for i in 0..pl {
            let mut acc = 0.0f64;
            let col = &x[n * (c0 + i)..n * (c0 + i) + n];
            for (j, &xv) in col.iter().enumerate() {
                for rr in 0..=l {
                    acc = rfma(xv * r[rr + l * m], rymu[rr + m * j], acc);
                }
            }
            lb[p] = acc;
            p += 1;
        }
    }
    // then the parameters of R (mvn.c:90-108)
    let mut k = 0usize;
    for i in 0..m {
        let xv = deriv_theta[k];
        lb[p] += n as f64;
        k += 1;
        let mut zz = 0.0f64;
        for l in 0..n {
            zz = rfma(rymu[i + l * m] * y[i + l * m], xv, zz);
        }
        lb[p] -= zz;
        p += 1;
        for j in (i + 1)..m {
            k += 1;
            let mut zz = 0.0f64;
            for l in 0..n {
                zz = rfma(rymu[i + l * m], y[j + l * m], zz);
            }
            lb[p] -= zz;
            p += 1;
        }
    }

    // the linear predictor of each coefficient (mvn.c:112-116)
    let mut din = vec![0usize; ncoef];
    let mut kk = 0usize;
    for (i, d) in din.iter_mut().enumerate() {
        if i as i32 == lpi[kk] {
            kk += 1;
        }
        *d = kk;
    }

    // the Hessian: the mean coefficients' block (mvn.c:118-124)
    let mut lbb = vec![0.0f64; nb * nb];
    for i in 0..ncoef {
        for j in 0..=i {
            let l = din[i];
            let k = din[j];
            let rip = strict8_dot(&r[l * m..l * m + k + 1], &r[k * m..k * m + k + 1]);
            let v = -(xx[i + ncoef * j] * rip);
            lbb[i + nb * j] = v;
            lbb[j + nb * i] = v;
        }
    }
    // the mixed blocks (mvn.c:126-141)
    for i in 0..ncoef {
        let col = &x[n * i..n * i + n];
        for j in 0..ntheta {
            let ri = rri[j];
            let rj = rci[j];
            let l = din[i];
            let mut xv = 0.0f64;
            let zz = deriv_theta[j];
            if l == rj {
                for (o, &c) in col.iter().enumerate() {
                    xv = rfma(c, rymu[ri + o * m], xv);
                }
            }
            xv *= zz;
            if ri <= l {
                let mut yy = 0.0f64;
                for (o, &c) in col.iter().enumerate() {
                    yy = rfma(c, y[rj + o * m], yy);
                }
                xv = rfma(yy * r[ri + m * l], zz, xv);
            }
            lbb[i + nb * (j + ncoef)] = xv;
            lbb[j + ncoef + nb * i] = xv;
        }
    }
    // the theta block (mvn.c:143-166)
    for k in 0..ntheta {
        for l in 0..=k {
            let mut xv = 0.0f64;
            if k == l {
                let ri = rri[k];
                let rj = rci[k];
                if ri == rj {
                    let mut zz = 0.0f64;
                    for i in 0..n {
                        zz = rfma(rymu[ri + i * m], y[ri + i * m], zz);
                    }
                    xv = rfma(-zz, deriv_theta[k], xv);
                }
            }
            let zz = deriv_theta[k];
            let ril = rri[l];
            let rjl = rci[l];
            let rik = rri[k];
            let rjk = rci[k];
            if ril == rik {
                let mut yy = 0.0f64;
                for i in 0..n {
                    yy = rfma(y[rjl + i * m], y[rjk + i * m], yy);
                }
                yy *= zz;
                if ril == rjl {
                    yy *= deriv_theta[l];
                }
                xv -= yy;
            }
            lbb[k + ncoef + nb * (l + ncoef)] = xv;
            lbb[l + ncoef + nb * (k + ncoef)] = xv;
        }
    }

    // the Hessian's derivatives in the log smoothing parameters
    // (mvn.c:170-262)
    let mut dh = vec![0.0f64; nsp * nb * nb];
    if nsp > 0 {
        // (y - mu) X, R(y - mu) X and (y - mu)(y - mu)' (mvn.c:171-176)
        let mut yx = vec![0.0f64; m * ncoef];
        let mut yrx = vec![0.0f64; m * ncoef];
        let mut yty = vec![0.0f64; m * m];
        if ncoef > 0 && n > 0 {
            unsafe {
                dgemm(
                    b'N',
                    b'N',
                    m as i32,
                    ncoef as i32,
                    n as i32,
                    1.0,
                    y.as_ptr(),
                    m as i32,
                    x.as_ptr(),
                    n as i32,
                    0.0,
                    yx.as_mut_ptr(),
                    m as i32,
                );
                dgemm(
                    b'N',
                    b'N',
                    m as i32,
                    ncoef as i32,
                    n as i32,
                    1.0,
                    rymu.as_ptr(),
                    m as i32,
                    x.as_ptr(),
                    n as i32,
                    0.0,
                    yrx.as_mut_ptr(),
                    m as i32,
                );
            }
        }
        if n > 0 {
            unsafe {
                dsyrk(
                    b'L',
                    b'N',
                    m as i32,
                    n as i32,
                    1.0,
                    y.as_ptr(),
                    m as i32,
                    0.0,
                    yty.as_mut_ptr(),
                    m as i32,
                );
            }
            for ii in 0..m {
                for jj in 0..ii {
                    yty[jj + ii * m] = yty[ii + jj * m];
                }
            }
        }
        for rs in 0..nsp {
            let db = &dbeta[nb * rs..nb * rs + nb];
            let dtheta = &db[ncoef..];
            let dhr = &mut dh[nb * nb * rs..nb * nb * (rs + 1)];

            // the mean coefficients' block (mvn.c:183-196)
            for i in 0..ncoef {
                for j in 0..=i {
                    let l = din[i];
                    let k = din[j];
                    let mut xv = 0.0f64;
                    for q in 0..ntheta {
                        let ri = rri[q];
                        let rj = rci[q];
                        if rj == l {
                            xv = rfma(r[ri + k * m] * deriv_theta[q], dtheta[q], xv);
                        }
                        if rj == k {
                            xv = rfma(r[ri + l * m] * deriv_theta[q], dtheta[q], xv);
                        }
                    }
                    let v = -(xv * xx[i + ncoef * j]);
                    dhr[i + nb * j] = v;
                    dhr[j + nb * i] = v;
                }
            }
            // the mixed blocks (mvn.c:198-228)
            for i in 0..ncoef {
                for j in 0..ntheta {
                    let l = din[i];
                    let mut xv = 0.0f64;
                    let ri = rri[j];
                    let rj = rci[j];
                    let zz = deriv_theta[j];
                    for q in 0..ncoef {
                        let k = din[q];
                        if rj == l {
                            xv = rfma(-(r[ri + m * k] * zz) * xx[i + ncoef * q], db[q], xv);
                        }
                        if rj == k {
                            xv = rfma(-(r[ri + m * l] * zz) * xx[i + ncoef * q], db[q], xv);
                        }
                    }
                    let rij = ri;
                    let rjj = rj;
                    for k in 0..ntheta {
                        let mut zz = 0.0f64;
                        let rik = rri[k];
                        let rjk = rci[k];
                        if rij == rik && (l == rjj || l == rjk) {
                            if l == rjj {
                                zz = rfma(yx[rjk + i * m] * deriv_theta[j], deriv_theta[k], zz);
                            }
                            if l == rjk {
                                zz = rfma(yx[rjj + i * m] * deriv_theta[j], deriv_theta[k], zz);
                            }
                            if k == j && rik == rjk {
                                zz = rfma(deriv_theta[k], yrx[rjj + m * i], zz);
                            }
                            xv = rfma(zz, dtheta[k], xv);
                        }
                        if k == j && rik == rjk {
                            xv = rfma(
                                dtheta[k] * deriv_theta[k] * r[rjj + m * l],
                                yx[rjj + m * i],
                                xv,
                            );
                        }
                    }
                    dhr[i + (j + ncoef) * nb] = xv;
                    dhr[j + ncoef + i * nb] = xv;
                }
            }
            // the theta block (mvn.c:231-260)
            for j in 0..ntheta {
                for k in j..ntheta {
                    let rij = rri[j];
                    let rjj = rci[j];
                    let rik = rri[k];
                    let rjk = rci[k];
                    let mut xv = 0.0f64;
                    for i in 0..ncoef {
                        let mut zz = 0.0f64;
                        let l = din[i];
                        if rij == rik && (l == rjj || l == rjk) {
                            if l == rjj {
                                zz = rfma(yx[rjk + i * m] * deriv_theta[j], deriv_theta[k], zz);
                            }
                            if l == rjk {
                                zz = rfma(yx[rjj + i * m] * deriv_theta[j], deriv_theta[k], zz);
                            }
                            if k == j && rik == rjk && l == rjj {
                                zz = rfma(deriv_theta[k], yrx[rjj + m * i], zz);
                            }
                            xv = rfma(zz, db[i], xv);
                        }
                        if k == j && rij == rjj {
                            xv = rfma(db[i] * deriv_theta[k] * r[rjj + m * l], yx[rjj + m * i], xv);
                        }
                    }
                    for i in 0..ntheta {
                        let ri = rri[i];
                        let rj = rci[i];
                        let mut zz = 0.0f64;
                        if j == k && ri == rij && rjk == rik {
                            zz = rfma(deriv_theta[j] * deriv_theta[i], yty[rj * m + rjj], zz);
                        }
                        if i == k && rik == rij && rj == ri {
                            zz = rfma(deriv_theta[j] * deriv_theta[i], yty[rjk * m + rjj], zz);
                        }
                        if i == j && rik == rij && rj == ri {
                            zz = rfma(deriv_theta[k] * deriv_theta[i], yty[rjk * m + rj], zz);
                        }
                        if i == j && j == k && ri == rj {
                            let mut yy = 0.0f64;
                            for q in 0..n {
                                yy = rfma(rymu[ri + q * m], y[ri + q * m], yy);
                            }
                            zz = rfma(deriv_theta[k], yy, zz);
                        }
                        xv = rfma(-zz, dtheta[i], xv);
                    }
                    dhr[k + ncoef + (j + ncoef) * nb] = xv;
                    dhr[j + ncoef + (k + ncoef) * nb] = xv;
                }
            }
        }
    }
    MvnLl { ll, lb, lbb, dh }
}

/// Python entry: the arrays flat in the column-major layout the C reads
/// (`y` is `t(y)`, `m x n`; `x` is `n x q`; `xx` is `ncoef x ncoef`;
/// `dbeta` is `nb x nsp`). Returns `(ll, lb, lbb, dH)` with `lbb` and `dH`
/// flat, column-major.
#[pyfunction]
#[pyo3(name = "mvn_ll")]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
fn mvn_ll_py<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray1<'py, f64>,
    xx: PyReadonlyArray1<'py, f64>,
    beta: PyReadonlyArray1<'py, f64>,
    n: usize,
    lpi: PyReadonlyArray1<'py, i32>,
    dbeta: PyReadonlyArray1<'py, f64>,
    nsp: usize,
) -> (
    f64,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
) {
    let out = mvn_ll(
        y.as_slice().unwrap(),
        x.as_slice().unwrap(),
        xx.as_slice().unwrap(),
        beta.as_slice().unwrap(),
        n,
        lpi.as_slice().unwrap(),
        dbeta.as_slice().unwrap(),
        nsp,
    );
    (
        out.ll,
        out.lb.into_pyarray(py),
        out.lbb.into_pyarray(py),
        out.dh.into_pyarray(py),
    )
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(mvn_ll_py, m)?)?;
    Ok(())
}

use pyo3::wrap_pyfunction;
