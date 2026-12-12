//! lme4's GLMM kernel: `pwrssUpdate`, `internal_glmerWrkIter` and the
//! deviance of `glmerAGQ` (`external.cpp`) on the state of a `merPredD`
//! (`predModule.cpp`) and a `glmResp` (`respModule.cpp`), with the C++
//! families of `glmFamily.cpp`. Every step is the one lme4's compiled code
//! takes, in its order and with its roundings, through the dense kernels of
//! [`crate::lmer`], whose module notes give the arithmetic lme4's
//! `-DEIGEN_DONT_VECTORIZE` Eigen fixes. An elementwise Eigen expression is
//! evaluated per element through inlined functors, which clang does not
//! contract; a one-statement `x += a*b` and a `return a*b + c` are contracted,
//! which [`rfma`] reproduces per architecture.
//!
//! `glmFamily` has C++ for the links `logit`, `probit`, `cloglog`, `cauchit`,
//! `log`, `identity` and `inverse` and the distributions `binomial`,
//! `poisson`, `Gamma`, `gaussian`, `inverse.gaussian` and negative binomial.
//! Any other is the family object's R closure: here the method of the same
//! name on the Python `GlmFamilyCxx` the response is built from.

use std::borrow::Cow;
use std::f64::consts::PI;

use numpy::ndarray::{Array2, ShapeBuilder};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::lmer::{
    fill_lamtut, gemv_col, gemv_row_t, lamtut_targets, lamtut_times_dense, llt_blocked,
    rank_update_upper, sum_sq, trsv_lower, trsv_upper_of_lower, unsc, LamtUtRows,
};
use crate::nmath::contin::{dcauchy_scalar, dlogis_scalar, pcauchy_scalar, plogis_scalar};
use crate::nmath::discrete::{dbinom_scalar, dpois_scalar};
use crate::nmath::gamma::dgamma_scalar;
use crate::nmath::loader::libm_lgamma;
use crate::nmath::norm::{dnorm5_scalar, pnorm5_scalar};
use crate::nmath::util::rfma;
use crate::sparse::py::{CholFactor, UnsymCache};
use crate::sparse::solve::Sys;
use crate::sparse::symbolic::Sparse;

const EPS: f64 = f64::EPSILON;
const ONE_M_EPS: f64 = 1.0 - f64::EPSILON;

/// `std::max`: `a < b ? b : a`, the first argument on a tie or a NaN.
fn cmax(a: f64, b: f64) -> f64 {
    if a < b {
        b
    } else {
        a
    }
}

/// `std::min`: `b < a ? b : a`, the first argument on a tie or a NaN.
fn cmin(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// `logN0`: `x ? log(x) : 0`.
fn log_n0(x: f64) -> f64 {
    if x != 0.0 {
        x.ln()
    } else {
        0.0
    }
}

/// Eigen's `sum()`: the first element, then each added in order; 0 when
/// empty.
fn seq_sum(v: &[f64]) -> f64 {
    match v.split_first() {
        None => 0.0,
        Some((&a, rest)) => rest.iter().fold(a, |s, &x| s + x),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Link {
    Cauchit,
    Cloglog,
    Identity,
    Inverse,
    Log,
    Logit,
    Probit,
    Closure,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Dist {
    Binomial,
    Gamma,
    Gaussian,
    InverseGaussian,
    NegBin,
    Poisson,
    Closure,
}

/// `pgumbel2(q, 0, 1, 1)`.
fn pgumbel2(q: f64) -> f64 {
    let qq = (q - 0.0) / 1.0;
    let qq = -qq.exp();
    -qq.exp_m1()
}

/// `dgumbel2(x, 0, 1, 0)`.
fn dgumbel2(x: f64) -> f64 {
    let xx = (x - 0.0) / 1.0;
    let xx = xx - xx.exp() - 1.0f64.ln();
    xx.exp()
}

fn link_inv1(link: Link, x: f64) -> f64 {
    match link {
        Link::Logit => cmax(
            EPS,
            cmin(ONE_M_EPS, plogis_scalar(x, 0.0, 1.0, true, false)),
        ),
        Link::Probit => cmin(ONE_M_EPS, pnorm5_scalar(x, 0.0, 1.0, true, false)),
        Link::Cloglog => cmax(EPS, cmin(ONE_M_EPS, pgumbel2(x))),
        Link::Cauchit => cmin(ONE_M_EPS, pcauchy_scalar(x, 0.0, 1.0, true, false)),
        Link::Log => cmax(EPS, x.exp()),
        Link::Identity => x,
        Link::Inverse => 1.0 / x,
        Link::Closure => unreachable!("a closure link is evaluated by the family object"),
    }
}

fn mu_eta1(link: Link, x: f64) -> f64 {
    match link {
        Link::Logit => cmax(EPS, dlogis_scalar(x, 0.0, 1.0, false)),
        Link::Probit => dnorm5_scalar(x, 0.0, 1.0, false),
        Link::Cloglog => cmax(EPS, dgumbel2(x)),
        Link::Cauchit => dcauchy_scalar(x, 0.0, 1.0, false),
        Link::Log => cmax(EPS, x.exp()),
        Link::Identity => 1.0,
        Link::Inverse => {
            let t = 1.0 / x;
            -(t * t)
        }
        Link::Closure => unreachable!("a closure link is evaluated by the family object"),
    }
}

fn variance1(dist: Dist, theta: f64, m: f64) -> f64 {
    match dist {
        Dist::Binomial => cmax(EPS, m * (1.0 - m)),
        Dist::Gamma => m * m,
        Dist::Gaussian => 1.0,
        Dist::InverseGaussian => m * m * m,
        Dist::NegBin => m + m * m / theta,
        Dist::Poisson => m,
        Dist::Closure => unreachable!("a closure distribution is evaluated by the family object"),
    }
}

fn dev_resid1(dist: Dist, theta: f64, y: f64, mu: f64, wt: f64) -> f64 {
    match dist {
        Dist::Binomial => {
            let (cy, cm) = (1.0 - y, 1.0 - mu);
            2.0 * wt * (y * log_n0(y / mu) + cy * log_n0(cy / cm))
        }
        Dist::Gamma => -2.0 * wt * (log_n0(y / mu) - (y - mu) / mu),
        Dist::Gaussian => {
            let r = y - mu;
            wt * (r * r)
        }
        Dist::InverseGaussian => {
            let r = y - mu;
            wt * (r * r) / (y * (mu * mu))
        }
        Dist::NegBin => {
            let yt = y + theta;
            2.0 * wt * (y * log_n0(y / mu) - yt * (yt / (mu + theta)).ln())
        }
        Dist::Poisson => 2.0 * wt * (y * log_n0(y / mu) - (y - mu)),
        Dist::Closure => unreachable!("a closure distribution is evaluated by the family object"),
    }
}

/// `glmDist::aic` for the C++ distributions.
fn aic_cxx(dist: Dist, theta: f64, y: &[f64], n: &[f64], mu: &[f64], wt: &[f64], dev: f64) -> f64 {
    match dist {
        Dist::Binomial => {
            let m = if n.iter().any(|&v| v > 1.0) { n } else { wt };
            let mut ans = 0.0f64;
            for i in 0..mu.len() {
                let yy = (m[i] * y[i]).round_ties_even();
                let mi = m[i].round_ties_even();
                let c = if mi <= 0.0 { 0.0 } else { wt[i] / mi };
                ans = rfma(c, dbinom_scalar(yy, mi, mu[i], true), ans);
            }
            -2.0 * ans
        }
        Dist::Gamma => {
            let nn = seq_sum(wt);
            let disp = dev / nn;
            let invdisp = 1.0 / disp;
            let mut ans = 0.0f64;
            for i in 0..mu.len() {
                ans = rfma(wt[i], dgamma_scalar(y[i], invdisp, mu[i] * disp, true), ans);
            }
            rfma(-2.0, ans, 2.0)
        }
        Dist::Gaussian => {
            let nn = mu.len() as f64;
            let lw: Vec<f64> = wt.iter().map(|w| w.ln()).collect();
            rfma(nn, (2.0 * PI * dev / nn).ln() + 1.0, 2.0) - seq_sum(&lw)
        }
        Dist::InverseGaussian => {
            let wtsum = seq_sum(wt);
            let ly: Vec<f64> = y.iter().zip(wt).map(|(yi, wi)| yi.ln() * wi).collect();
            rfma(
                wtsum,
                (dev / wtsum * 2.0 * PI).ln() + 1.0,
                3.0 * seq_sum(&ly),
            ) + 2.0
        }
        Dist::NegBin => {
            let c1 = theta * theta.ln();
            let c2 = libm_lgamma(theta);
            let t: Vec<f64> = (0..mu.len())
                .map(|i| {
                    wt[i] * (y[i] + theta) * (mu[i] + theta).ln() - y[i] * mu[i].ln()
                        + libm_lgamma(y[i] + 1.0)
                        - c1
                        + c2
                        - libm_lgamma(theta + y[i])
                })
                .collect();
            2.0 * seq_sum(&t)
        }
        Dist::Poisson => {
            let mut ans = 0.0f64;
            for i in 0..mu.len() {
                ans = rfma(dpois_scalar(y[i], mu[i], true), wt[i], ans);
            }
            -2.0 * ans
        }
        Dist::Closure => unreachable!("a closure distribution is evaluated by the family object"),
    }
}

fn arr1(py: Python<'_>, v: &[f64]) -> Py<PyArray1<f64>> {
    v.to_vec().into_pyarray(py).unbind()
}

fn arr2(py: Python<'_>, rows: usize, cols: usize, v: &[f64]) -> PyResult<Py<PyArray2<f64>>> {
    let a = Array2::from_shape_vec((rows, cols).f(), v.to_vec())
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(a.into_pyarray(py).unbind())
}

fn vec1(a: PyReadonlyArray1<'_, f64>) -> PyResult<Vec<f64>> {
    Ok(a.as_slice()?.to_vec())
}

fn ivec1(a: PyReadonlyArray1<'_, i64>) -> PyResult<Vec<i64>> {
    Ok(a.as_slice()?.to_vec())
}

fn rt_err(e: String) -> PyErr {
    PyRuntimeError::new_err(e)
}

/// `glmResp`: the response module of a GLMM, with its `glmFamily`.
#[pyclass(module = "hea._rs", subclass)]
pub struct GlmResp {
    link: Link,
    dist: Dist,
    theta: f64,
    fam: Py<PyAny>,
    y: Vec<f64>,
    weights: Vec<f64>,
    offset: Vec<f64>,
    n: Vec<f64>,
    eta: Vec<f64>,
    mu: Vec<f64>,
    sqrtrwt: Vec<f64>,
    sqrtxwt: Vec<f64>,
    wtres: Vec<f64>,
    wrss: f64,
}

impl GlmResp {
    fn closure(&self, py: Python<'_>, name: &str, args: Vec<&[f64]>) -> PyResult<Vec<f64>> {
        let arrays: Vec<Py<PyArray1<f64>>> = args.iter().map(|a| arr1(py, a)).collect();
        let tuple = pyo3::types::PyTuple::new(py, arrays)?;
        let out = self.fam.bind(py).call_method1(name, tuple)?;
        let v: Vec<f64> = out
            .extract::<PyReadonlyArray1<'_, f64>>()?
            .as_slice()?
            .to_vec();
        if v.len() != args[0].len() {
            return Err(PyValueError::new_err(format!(
                "the family's {name} returned {} values, expected {}",
                v.len(),
                args[0].len()
            )));
        }
        Ok(v)
    }

    fn link_inv(&self, py: Python<'_>, eta: &[f64]) -> PyResult<Vec<f64>> {
        if self.link == Link::Closure {
            return self.closure(py, "link_inv", vec![eta]);
        }
        Ok(eta.iter().map(|&x| link_inv1(self.link, x)).collect())
    }

    fn mu_eta(&self, py: Python<'_>) -> PyResult<Vec<f64>> {
        if self.link == Link::Closure {
            return self.closure(py, "mu_eta", vec![&self.eta]);
        }
        Ok(self.eta.iter().map(|&x| mu_eta1(self.link, x)).collect())
    }

    fn variance(&self, py: Python<'_>) -> PyResult<Vec<f64>> {
        if self.dist == Dist::Closure {
            return self.closure(py, "variance", vec![&self.mu]);
        }
        Ok(self
            .mu
            .iter()
            .map(|&m| variance1(self.dist, self.theta, m))
            .collect())
    }

    /// `glmResp::devResid`.
    fn dev_resid_(&self, py: Python<'_>) -> PyResult<Vec<f64>> {
        if self.dist == Dist::Closure {
            return self.closure(py, "dev_resid", vec![&self.y, &self.mu, &self.weights]);
        }
        Ok((0..self.y.len())
            .map(|i| {
                dev_resid1(
                    self.dist,
                    self.theta,
                    self.y[i],
                    self.mu[i],
                    self.weights[i],
                )
            })
            .collect())
    }

    /// `glmResp::resDev`.
    fn res_dev_(&self, py: Python<'_>) -> PyResult<f64> {
        Ok(seq_sum(&self.dev_resid_(py)?))
    }

    /// `glmResp::aic`: the family's `aic(y, n, mu, weights, resDev())`.
    fn aic_(&self, py: Python<'_>) -> PyResult<f64> {
        let dev = self.res_dev_(py)?;
        if self.dist == Dist::Closure {
            let args = (
                arr1(py, &self.y),
                arr1(py, &self.n),
                arr1(py, &self.mu),
                arr1(py, &self.weights),
                dev,
            );
            return self
                .fam
                .bind(py)
                .call_method1("aic", args)?
                .extract::<f64>();
        }
        Ok(aic_cxx(
            self.dist,
            self.theta,
            &self.y,
            &self.n,
            &self.mu,
            &self.weights,
            dev,
        ))
    }

    /// `lmResp::updateWrss`.
    fn update_wrss_(&mut self) -> f64 {
        for i in 0..self.y.len() {
            self.wtres[i] = self.sqrtrwt[i] * (self.y[i] - self.mu[i]);
        }
        self.wrss = sum_sq(&self.wtres);
        self.wrss
    }

    /// `glmResp::updateMu`: `eta = offset + gamma`, `mu = linkInv(eta)`.
    fn update_mu_(&mut self, py: Python<'_>, gamma: &[f64]) -> PyResult<f64> {
        if gamma.len() != self.offset.len() {
            return Err(PyValueError::new_err("updateMu: dimension mismatch"));
        }
        for i in 0..gamma.len() {
            self.eta[i] = self.offset[i] + gamma[i];
        }
        self.mu = self.link_inv(py, &self.eta)?;
        Ok(self.update_wrss_())
    }

    /// `glmResp::updateWts`.
    fn update_wts_(&mut self, py: Python<'_>) -> PyResult<f64> {
        let var = self.variance(py)?;
        for i in 0..var.len() {
            self.sqrtrwt[i] = (self.weights[i] / var[i]).sqrt();
        }
        let me = self.mu_eta(py)?;
        for i in 0..me.len() {
            self.sqrtxwt[i] = me[i] * self.sqrtrwt[i];
        }
        Ok(self.update_wrss_())
    }

    /// `glmResp::sqrtWrkWt`: `muEta * sqrt(weights / variance)`.
    fn sqrt_wrk_wt_(&self, py: Python<'_>) -> PyResult<Vec<f64>> {
        let me = self.mu_eta(py)?;
        let var = self.variance(py)?;
        Ok((0..me.len())
            .map(|i| me[i] * (self.weights[i] / var[i]).sqrt())
            .collect())
    }

    /// `glmResp::wrkResids`: `(y - mu) / muEta`.
    fn wrk_resids_(&self, py: Python<'_>) -> PyResult<Vec<f64>> {
        let me = self.mu_eta(py)?;
        Ok((0..me.len())
            .map(|i| (self.y[i] - self.mu[i]) / me[i])
            .collect())
    }

    /// `glmResp::wtWrkResp`: `((eta - offset) + wrkResids) * sqrtWrkWt`.
    fn wt_wrk_resp_(&self, py: Python<'_>) -> PyResult<Vec<f64>> {
        let r = self.wrk_resids_(py)?;
        let w = self.sqrt_wrk_wt_(py)?;
        Ok((0..r.len())
            .map(|i| ((self.eta[i] - self.offset[i]) + r[i]) * w[i])
            .collect())
    }
}

#[pymethods]
impl GlmResp {
    /// `fam` is the `GlmFamilyCxx` whose `link`, `dist` and `theta` name the
    /// C++ link and distribution, `None` for a closure; the arrays are the
    /// state `glmResp`'s fields start from.
    #[new]
    #[pyo3(signature = (fam, y, weights, offset, n, eta, mu, sqrtrwt, sqrtxwt))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        fam: Py<PyAny>,
        y: PyReadonlyArray1<'_, f64>,
        weights: PyReadonlyArray1<'_, f64>,
        offset: PyReadonlyArray1<'_, f64>,
        n: PyReadonlyArray1<'_, f64>,
        eta: PyReadonlyArray1<'_, f64>,
        mu: PyReadonlyArray1<'_, f64>,
        sqrtrwt: PyReadonlyArray1<'_, f64>,
        sqrtxwt: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<GlmResp> {
        let f = fam.bind(py);
        let link = match f.getattr("link")?.extract::<Option<String>>()?.as_deref() {
            Some("cauchit") => Link::Cauchit,
            Some("cloglog") => Link::Cloglog,
            Some("identity") => Link::Identity,
            Some("inverse") => Link::Inverse,
            Some("log") => Link::Log,
            Some("logit") => Link::Logit,
            Some("probit") => Link::Probit,
            _ => Link::Closure,
        };
        let dist = match f.getattr("dist")?.extract::<Option<String>>()?.as_deref() {
            Some("binomial") => Dist::Binomial,
            Some("Gamma") => Dist::Gamma,
            Some("gaussian") => Dist::Gaussian,
            Some("inverse.gaussian") => Dist::InverseGaussian,
            Some("negbin") => Dist::NegBin,
            Some("poisson") => Dist::Poisson,
            _ => Dist::Closure,
        };
        let theta = f
            .getattr("theta")?
            .extract::<Option<f64>>()?
            .unwrap_or(f64::NAN);
        let y = vec1(y)?;
        let nobs = y.len();
        let me = GlmResp {
            link,
            dist,
            theta,
            fam,
            y,
            weights: vec1(weights)?,
            offset: vec1(offset)?,
            n: vec1(n)?,
            eta: vec1(eta)?,
            mu: vec1(mu)?,
            sqrtrwt: vec1(sqrtrwt)?,
            sqrtxwt: vec1(sqrtxwt)?,
            wtres: vec![0.0; nobs],
            wrss: 0.0,
        };
        let lens = [
            me.weights.len(),
            me.offset.len(),
            me.n.len(),
            me.eta.len(),
            me.mu.len(),
            me.sqrtrwt.len(),
            me.sqrtxwt.len(),
        ];
        if lens.iter().any(|&l| l != nobs) {
            return Err(PyValueError::new_err("GlmResp: every array must match y"));
        }
        let mut me = me;
        me.update_wrss_();
        Ok(me)
    }

    fn update_wrss(&mut self) -> f64 {
        self.update_wrss_()
    }

    fn update_mu(&mut self, py: Python<'_>, gamma: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let g = vec1(gamma)?;
        self.update_mu_(py, &g)
    }

    fn update_wts(&mut self, py: Python<'_>) -> PyResult<f64> {
        self.update_wts_(py)
    }

    fn sqrt_wrk_wt(&self, py: Python<'_>) -> PyResult<Py<PyArray1<f64>>> {
        Ok(arr1(py, &self.sqrt_wrk_wt_(py)?))
    }

    fn wrk_resids(&self, py: Python<'_>) -> PyResult<Py<PyArray1<f64>>> {
        Ok(arr1(py, &self.wrk_resids_(py)?))
    }

    fn wrk_resp(&self, py: Python<'_>) -> PyResult<Py<PyArray1<f64>>> {
        let r = self.wrk_resids_(py)?;
        let v: Vec<f64> = (0..r.len())
            .map(|i| (self.eta[i] - self.offset[i]) + r[i])
            .collect();
        Ok(arr1(py, &v))
    }

    fn wt_wrk_resp(&self, py: Python<'_>) -> PyResult<Py<PyArray1<f64>>> {
        Ok(arr1(py, &self.wt_wrk_resp_(py)?))
    }

    fn dev_resid(&self, py: Python<'_>) -> PyResult<Py<PyArray1<f64>>> {
        Ok(arr1(py, &self.dev_resid_(py)?))
    }

    fn res_dev(&self, py: Python<'_>) -> PyResult<f64> {
        self.res_dev_(py)
    }

    fn aic(&self, py: Python<'_>) -> PyResult<f64> {
        self.aic_(py)
    }

    /// `glmResp::Laplace`: `ldL2 + sqrL + aic()`.
    fn laplace(&self, py: Python<'_>, ldl2: f64, ldrx2: f64, sqrl: f64) -> PyResult<f64> {
        let _ = ldrx2;
        Ok(ldl2 + sqrl + self.aic_(py)?)
    }

    #[getter]
    fn y(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        arr1(py, &self.y)
    }

    #[getter]
    fn weights(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        arr1(py, &self.weights)
    }

    #[setter]
    fn set_weights(&mut self, v: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let v = vec1(v)?;
        if v.len() != self.y.len() {
            return Err(PyValueError::new_err("weights: dimension mismatch"));
        }
        self.weights = v;
        Ok(())
    }

    #[getter]
    fn offset(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        arr1(py, &self.offset)
    }

    #[setter]
    fn set_offset(&mut self, v: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let v = vec1(v)?;
        if v.len() != self.y.len() {
            return Err(PyValueError::new_err("setOffset: dimension mismatch"));
        }
        self.offset = v;
        Ok(())
    }

    #[getter]
    fn n(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        arr1(py, &self.n)
    }

    #[getter]
    fn eta(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        arr1(py, &self.eta)
    }

    #[getter]
    fn mu(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        arr1(py, &self.mu)
    }

    #[getter]
    fn sqrtrwt(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        arr1(py, &self.sqrtrwt)
    }

    #[getter]
    fn sqrtxwt(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        arr1(py, &self.sqrtxwt)
    }

    #[getter]
    fn wtres(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        arr1(py, &self.wtres)
    }

    #[getter]
    fn wrss(&self) -> f64 {
        self.wrss
    }
}

/// `merPredD` for a GLMM: the state lme4's predictor module keeps.
#[pyclass(module = "hea._rs", subclass)]
pub struct MerPredD {
    n: usize,
    p: usize,
    q: usize,
    x: Vec<f64>,
    zt_p: Vec<i64>,
    zt_i: Vec<i64>,
    zt_x: Vec<f64>,
    ut_x: Vec<f64>,
    lt_p: Vec<i64>,
    lt_i: Vec<i64>,
    lind: Vec<usize>,
    lt_x: Vec<f64>,
    theta: Vec<f64>,
    lu_p: Vec<i64>,
    lu_i: Vec<i64>,
    lu_x: Vec<f64>,
    xwts: Vec<f64>,
    v: Vec<f64>,
    vtv: Vec<f64>,
    rzx: Vec<f64>,
    rx: Vec<f64>,
    vtr: Vec<f64>,
    utr: Vec<f64>,
    beta0: Vec<f64>,
    delb: Vec<f64>,
    u0: Vec<f64>,
    delu: Vec<f64>,
    ldl2: f64,
    ldrx2: f64,
    cc_numer: f64,
    factor: Py<CholFactor>,
    /// What each factorization of `LamtUt` reuses from the first.
    tcache: UnsymCache,
    /// `LamtUt`'s pattern by rows.
    rows: LamtUtRows,
    /// Where each product of `updateLamtUt` lands in `LamtUt`.
    targets: Vec<usize>,
}

impl MerPredD {
    /// `setTheta`: `theta` and `Lambdat`'s values from it. A `theta` whose
    /// length is not the module's is an error, after `Rcout` gets both
    /// lengths.
    fn set_theta_(&mut self, py: Python<'_>, theta: &[f64]) -> PyResult<()> {
        if theta.len() != self.theta.len() {
            let msg = format!("({}!={})\n", theta.len(), self.theta.len());
            py.import("sys")?
                .getattr("stdout")?
                .call_method1("write", (msg,))?;
            return Err(PyValueError::new_err("theta size mismatch"));
        }
        if self.lind.iter().any(|&k| k >= theta.len()) {
            return Err(PyValueError::new_err("setTheta: theta is too short"));
        }
        self.theta = theta.to_vec();
        for (x, &k) in self.lt_x.iter_mut().zip(&self.lind) {
            *x = theta[k];
        }
        Ok(())
    }

    /// `updateL`: `LamtUt`, its factor with `beta = 1`, and `ldL2`.
    fn update_l_(&mut self, py: Python<'_>) -> Result<(), String> {
        fill_lamtut(
            &mut self.lu_x,
            &self.targets,
            &self.zt_i,
            &self.ut_x,
            &self.lt_p,
            &self.lt_x,
        );
        let mut factor = self.factor.borrow_mut(py);
        let a = Sparse {
            nrow: self.q,
            n: self.n,
            p: Cow::Borrowed(&self.lu_p),
            i: Cow::Borrowed(&self.lu_i),
            x: Cow::Borrowed(&self.lu_x),
            numeric: true,
            stype: 0,
            sorted: true,
        };
        factor.factorize_unsym(&a, 1.0, &mut self.tcache)?;
        self.ldl2 = factor.ldet_a();
        Ok(())
    }

    /// `updateXwts` for a diagonal `W`: `V`, `Ut` and `VtV`, then `updateL`.
    fn update_xwts_(&mut self, py: Python<'_>, sqrt_xwt: &[f64]) -> Result<(), String> {
        let (n, p) = (self.n, self.p);
        if sqrt_xwt.len() != n {
            return Err("updateXwts: dimension mismatch".into());
        }
        self.xwts.copy_from_slice(sqrt_xwt);
        if n > 0 {
            for (vc, xc) in self
                .v
                .chunks_exact_mut(n)
                .zip(self.x.chunks_exact(n))
                .take(p)
            {
                for ((v, &w), &x) in vc.iter_mut().zip(&self.xwts).zip(xc) {
                    *v = w * x;
                }
            }
        }
        for (j, &w) in self.xwts.iter().enumerate() {
            let (lo, hi) = (self.zt_p[j] as usize, self.zt_p[j + 1] as usize);
            for (u, &z) in self.ut_x[lo..hi].iter_mut().zip(&self.zt_x[lo..hi]) {
                *u = z * w;
            }
        }
        self.vtv.iter_mut().for_each(|v| *v = 0.0);
        if p > 0 {
            rank_update_upper(&mut self.vtv, p, &self.v, n, n, 1.0);
        }
        self.update_l_(py)
    }

    /// `updateDecomp`: `updateL`, `RZX`, `RX` and `ldRX2`.
    fn update_decomp_(&mut self, py: Python<'_>) -> Result<(), String> {
        self.update_l_(py)?;
        let (n, p, q) = (self.n, self.p, self.q);
        let mut rzx = lamtut_times_dense(&self.rows, q, n, p, &self.lu_x, &self.v);
        if p > 0 {
            let mut factor = self.factor.borrow_mut(py);
            let mut t = vec![0.0f64; q * p];
            factor.solve_into(Sys::P, &rzx, p, &mut t)?;
            factor.solve_into(Sys::L, &t, p, &mut rzx)?;
            drop(factor);
            let mut down = self.vtv.clone();
            rank_update_upper(&mut down, p, &rzx, q, q, -1.0);
            /* LLT::compute of the Upper view: the lower triangle mirrored */
            for j in 0..p {
                for i in j + 1..p {
                    down[i + j * p] = down[j + i * p];
                }
            }
            llt_blocked(&mut down, p)
                .map_err(|_| "Downdated VtV is not positive definite".to_string())?;
            for j in 0..p {
                for i in 0..j {
                    down[i + j * p] = 0.0;
                }
            }
            let mut s = down[0].abs().ln();
            for k in 1..p {
                s += down[k + k * p].abs().ln();
            }
            self.ldrx2 = 2.0 * s;
            self.rx = down;
        }
        self.rzx = rzx;
        Ok(())
    }

    /// `updateRes`: `Vtr = V' wtres`, `Utr = LamtUt wtres`.
    fn update_res_(&mut self, wtres: &[f64]) -> Result<(), String> {
        let (n, p, q) = (self.n, self.p, self.q);
        if wtres.len() != n {
            return Err("updateRes: dimension mismatch".into());
        }
        let mut vtr = vec![0.0f64; p];
        gemv_row_t(n, p, &self.v, n, wtres, &mut vtr, 1.0);
        let utr = lamtut_times_dense(&self.rows, q, n, 1, &self.lu_x, wtres);
        self.vtr = vtr;
        self.utr = utr;
        Ok(())
    }

    /// `solve` (`u_only` false) or `solveU`: `delu` and `delb`, returning
    /// `CcNumer`.
    fn solve_(&mut self, py: Python<'_>, u_only: bool) -> Result<f64, String> {
        let (p, q) = (self.p, self.q);
        let mut factor = self.factor.borrow_mut(py);
        let rhs: Vec<f64> = self.utr.iter().zip(&self.u0).map(|(a, b)| a - b).collect();
        let mut t = vec![0.0f64; q];
        let mut delu = vec![0.0f64; q];
        factor.solve_into(Sys::P, &rhs, 1, &mut t)?;
        factor.solve_into(Sys::L, &t, 1, &mut delu)?;
        let mut cc = sum_sq(&delu);
        let mut delb = vec![0.0f64; p];
        if !u_only && p > 0 {
            let mut tmp = vec![0.0f64; p];
            gemv_row_t(q, p, &self.rzx, q, &delu, &mut tmp, 1.0);
            for (d, (v, t)) in delb.iter_mut().zip(self.vtr.iter().zip(&tmp)) {
                *d = v - t;
            }
            trsv_lower(&self.rx, p, &mut delb);
            cc += sum_sq(&delb);
            trsv_upper_of_lower(&self.rx, p, &mut delb);
            let mut tmp2 = vec![0.0f64; q];
            gemv_col(q, p, &self.rzx, q, &delb, &mut tmp2, 1.0);
            for (d, t) in delu.iter_mut().zip(&tmp2) {
                *d -= t;
            }
        }
        factor.solve_into(Sys::Lt, &delu, 1, &mut t)?;
        factor.solve_into(Sys::Pt, &t, 1, &mut delu)?;
        self.delu = delu;
        self.delb = delb;
        self.cc_numer = cc;
        Ok(cc)
    }

    fn beta_(&self, f: f64) -> Vec<f64> {
        self.beta0
            .iter()
            .zip(&self.delb)
            .map(|(b, d)| b + f * d)
            .collect()
    }

    fn u_(&self, f: f64) -> Vec<f64> {
        self.u0
            .iter()
            .zip(&self.delu)
            .map(|(u, d)| u + f * d)
            .collect()
    }

    /// `b(f) = Lambdat' u(f)`, one column of `Lambdat` per entry.
    fn b_(&self, f: f64) -> Vec<f64> {
        let u = self.u_(f);
        let mut out = vec![0.0f64; self.q];
        for (j, o) in out.iter_mut().enumerate() {
            let mut tmp = 0.0f64;
            for k in self.lt_p[j] as usize..self.lt_p[j + 1] as usize {
                tmp = rfma(self.lt_x[k], u[self.lt_i[k] as usize], tmp);
            }
            *o = rfma(1.0, tmp, *o);
        }
        out
    }

    /// `linPred(f) = X beta(f) + Zt' b(f)`.
    fn lin_pred_(&self, f: f64) -> Vec<f64> {
        let n = self.n;
        let mut xb = vec![0.0f64; n];
        gemv_col(n, self.p, &self.x, n, &self.beta_(f), &mut xb, 1.0);
        let b = self.b_(f);
        for (j, x) in xb.iter_mut().enumerate() {
            let mut tmp = 0.0f64;
            for k in self.zt_p[j] as usize..self.zt_p[j + 1] as usize {
                tmp = rfma(self.zt_x[k], b[self.zt_i[k] as usize], tmp);
            }
            *x += rfma(1.0, tmp, 0.0);
        }
        xb
    }

    fn sqr_l_(&self, f: f64) -> f64 {
        sum_sq(&self.u_(f))
    }

    /// `L`'s values, `L->x`, when every column holds one entry.
    fn l_values(&self, py: Python<'_>) -> Option<Vec<f64>> {
        let factor = self.factor.borrow(py);
        let l = factor.simplicial()?;
        if l.nz.iter().any(|&c| c != 1) {
            return None;
        }
        Some((0..l.n).map(|j| l.x[l.p[j] as usize]).collect())
    }

    /// `VtV` with its lower triangle mirrored from the upper.
    fn vtv_full(&self) -> Vec<f64> {
        let p = self.p;
        let mut m = self.vtv.clone();
        for j in 0..p {
            for i in j + 1..p {
                m[i + j * p] = m[j + i * p];
            }
        }
        m
    }
}

/// `internal_glmerWrkIter`: one PIRLS step; returns `resDev + sqrL(1)`.
fn wrk_iter(py: Python<'_>, pp: &mut MerPredD, rp: &mut GlmResp, u_only: bool) -> PyResult<f64> {
    let w = rp.sqrt_wrk_wt_(py)?;
    pp.update_xwts_(py, &w).map_err(rt_err)?;
    pp.update_decomp_(py).map_err(rt_err)?;
    let r = rp.wt_wrk_resp_(py)?;
    pp.update_res_(&r).map_err(rt_err)?;
    pp.solve_(py, u_only).map_err(rt_err)?;
    let lp = pp.lin_pred_(1.0);
    rp.update_mu_(py, &lp)?;
    Ok(rp.res_dev_(py)? + pp.sqr_l_(1.0))
}

/// `pwrssUpdate` (`verbose` 0): PIRLS to a relative change in the penalized
/// deviance below `tol`, halving a step that raises it or makes it NaN.
fn pwrss(
    py: Python<'_>,
    pp: &mut MerPredD,
    rp: &mut GlmResp,
    u_only: bool,
    tol: f64,
    maxit: usize,
) -> PyResult<f64> {
    let mut oldpdev = f64::MAX;
    let mut pdev = oldpdev;
    let mut cvgd = false;
    for _ in 0..maxit {
        let olddelu = pp.delu.clone();
        let olddelb = pp.delb.clone();
        pdev = wrk_iter(py, pp, rp, u_only)?;
        if ((oldpdev - pdev) / pdev).abs() < tol {
            cvgd = true;
            break;
        }
        if pdev.is_nan() || pdev > oldpdev {
            let mut k = 0;
            while k < 20 && (pdev.is_nan() || pdev > oldpdev) {
                pp.delu = olddelu
                    .iter()
                    .zip(&pp.delu)
                    .map(|(o, d)| (o + d) / 2.0)
                    .collect();
                if !u_only {
                    pp.delb = olddelb
                        .iter()
                        .zip(&pp.delb)
                        .map(|(o, d)| (o + d) / 2.0)
                        .collect();
                }
                let lp = pp.lin_pred_(1.0);
                rp.update_mu_(py, &lp)?;
                pdev = rp.res_dev_(py)? + pp.sqr_l_(1.0);
                k += 1;
            }
            if pdev.is_nan() {
                return Err(PyRuntimeError::new_err("PIRLS loop resulted in NaN value"));
            }
            if (pdev - oldpdev) > tol {
                return Err(PyRuntimeError::new_err(
                    "(maxstephalfit) PIRLS step-halvings failed to reduce deviance in pwrssUpdate",
                ));
            }
        }
        oldpdev = pdev;
    }
    if !cvgd {
        return Err(PyRuntimeError::new_err(
            "pwrssUpdate did not converge in (maxit) iterations",
        ));
    }
    Ok(pdev)
}

/// `devcCol`: per level, `u^2` plus the level's deviance residuals, added
/// in order.
fn devc_col(fac: &[usize], u: &[f64], dev_res: &[f64]) -> Vec<f64> {
    let mut ans: Vec<f64> = u.iter().map(|v| v * v).collect();
    for (&i, &d) in fac.iter().zip(dev_res) {
        ans[i] += d;
    }
    ans
}

#[pymethods]
impl MerPredD {
    /// `x` is the `n`-by-`p` model matrix, column-major; `zt_*` is `Zt`
    /// (`q`-by-`n`, CSC, sorted rows); `lt_*` is `Lambdat`'s pattern and
    /// `lind` the 0-based index into `theta` of each of its entries; `lu_*`
    /// is `LamtUt`'s pattern. `factor` is the CHOLMOD factor analyzed on
    /// `LamtUt LamtUt'`. The state is `merPredD$new`'s: `Ut = Zt`, `Xwts`
    /// one, the rest zero, and `LamtUt` filled.
    #[new]
    #[pyo3(signature = (x, n, p, zt_p, zt_i, zt_x, lt_p, lt_i, lind, lu_p, lu_i, theta, factor))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        x: PyReadonlyArray1<'_, f64>,
        n: usize,
        p: usize,
        zt_p: PyReadonlyArray1<'_, i64>,
        zt_i: PyReadonlyArray1<'_, i64>,
        zt_x: PyReadonlyArray1<'_, f64>,
        lt_p: PyReadonlyArray1<'_, i64>,
        lt_i: PyReadonlyArray1<'_, i64>,
        lind: PyReadonlyArray1<'_, i64>,
        lu_p: PyReadonlyArray1<'_, i64>,
        lu_i: PyReadonlyArray1<'_, i64>,
        theta: PyReadonlyArray1<'_, f64>,
        factor: Py<CholFactor>,
    ) -> PyResult<MerPredD> {
        let x = vec1(x)?;
        let (zt_p, zt_i, zt_x) = (ivec1(zt_p)?, ivec1(zt_i)?, vec1(zt_x)?);
        let (lt_p, lt_i) = (ivec1(lt_p)?, ivec1(lt_i)?);
        let (lu_p, lu_i) = (ivec1(lu_p)?, ivec1(lu_i)?);
        let lind: Vec<usize> = lind.as_slice()?.iter().map(|&k| k as usize).collect();
        let theta = vec1(theta)?;
        let q = lt_p.len().saturating_sub(1);
        let bad = |what: &str| PyValueError::new_err(format!("MerPredD: {what}"));
        if x.len() != n * p {
            return Err(bad("x must be n by p"));
        }
        if zt_p.len() != n + 1 || lu_p.len() != n + 1 || lind.len() != lt_i.len() {
            return Err(bad("Zt, LamtUt and Lind must match n and Lambdat"));
        }
        if factor.borrow(py).order_n() != q {
            return Err(bad("the factor's order must be q"));
        }
        let nz_lu = *lu_p.last().unwrap_or(&0) as usize;
        let rows = LamtUtRows::new(q, n, &lu_p, &lu_i);
        let targets = lamtut_targets(&lu_p, &lu_i, &zt_p, &zt_i, &lt_p, &lt_i).map_err(rt_err)?;
        let mut me = MerPredD {
            n,
            p,
            q,
            x,
            ut_x: zt_x.clone(),
            zt_p,
            zt_i,
            zt_x,
            lt_p,
            lt_i,
            lt_x: vec![0.0; lind.len()],
            lind,
            theta: vec![0.0; theta.len()],
            lu_p,
            lu_i,
            lu_x: vec![0.0; nz_lu],
            xwts: vec![1.0; n],
            v: vec![0.0; n * p],
            vtv: vec![0.0; p * p],
            rzx: vec![0.0; q * p],
            rx: vec![0.0; p * p],
            vtr: vec![0.0; p],
            utr: vec![0.0; q],
            beta0: vec![0.0; p],
            delb: vec![0.0; p],
            u0: vec![0.0; q],
            delu: vec![0.0; q],
            ldl2: 0.0,
            ldrx2: 0.0,
            cc_numer: 0.0,
            factor,
            tcache: UnsymCache::default(),
            rows,
            targets,
        };
        me.set_theta_(py, &theta)?;
        fill_lamtut(
            &mut me.lu_x,
            &me.targets,
            &me.zt_i,
            &me.ut_x,
            &me.lt_p,
            &me.lt_x,
        );
        Ok(me)
    }

    fn set_theta(&mut self, py: Python<'_>, theta: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let t = vec1(theta)?;
        self.set_theta_(py, &t)
    }

    fn update_l(&mut self, py: Python<'_>) -> PyResult<()> {
        self.update_l_(py).map_err(rt_err)
    }

    fn update_xwts(&mut self, py: Python<'_>, sqrt_xwt: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let w = vec1(sqrt_xwt)?;
        self.update_xwts_(py, &w).map_err(rt_err)
    }

    fn update_decomp(&mut self, py: Python<'_>) -> PyResult<()> {
        self.update_decomp_(py).map_err(rt_err)
    }

    fn update_res(&mut self, wtres: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let w = vec1(wtres)?;
        self.update_res_(&w).map_err(rt_err)
    }

    fn solve(&mut self, py: Python<'_>) -> PyResult<f64> {
        self.solve_(py, false).map_err(rt_err)
    }

    fn solve_u(&mut self, py: Python<'_>) -> PyResult<f64> {
        self.solve_(py, true).map_err(rt_err)
    }

    #[pyo3(signature = (f=1.0))]
    fn beta(&self, py: Python<'_>, f: f64) -> Py<PyArray1<f64>> {
        arr1(py, &self.beta_(f))
    }

    #[pyo3(signature = (f=1.0))]
    fn u(&self, py: Python<'_>, f: f64) -> Py<PyArray1<f64>> {
        arr1(py, &self.u_(f))
    }

    #[pyo3(signature = (f=1.0))]
    fn b(&self, py: Python<'_>, f: f64) -> Py<PyArray1<f64>> {
        arr1(py, &self.b_(f))
    }

    #[pyo3(signature = (f=1.0))]
    fn lin_pred(&self, py: Python<'_>, f: f64) -> Py<PyArray1<f64>> {
        arr1(py, &self.lin_pred_(f))
    }

    #[pyo3(signature = (f=1.0))]
    fn sqr_l(&self, f: f64) -> f64 {
        self.sqr_l_(f)
    }

    /// `installPars`: `u0 = u(f)`, `beta0 = beta(f)`, the steps zero.
    #[pyo3(signature = (f=1.0))]
    fn install_pars(&mut self, f: f64) {
        self.u0 = self.u_(f);
        self.beta0 = self.beta_(f);
        self.delb = vec![0.0; self.p];
        self.delu = vec![0.0; self.q];
    }

    #[getter]
    fn n(&self) -> usize {
        self.n
    }

    #[getter]
    fn p(&self) -> usize {
        self.p
    }

    #[getter]
    fn q(&self) -> usize {
        self.q
    }

    #[getter(X)]
    fn x(&self, py: Python<'_>) -> PyResult<Py<PyArray2<f64>>> {
        arr2(py, self.n, self.p, &self.x)
    }

    #[getter]
    fn theta(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        arr1(py, &self.theta)
    }

    #[getter]
    fn lt_x(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        arr1(py, &self.lt_x)
    }

    #[getter]
    fn lt_p(&self, py: Python<'_>) -> Py<PyArray1<i64>> {
        self.lt_p.clone().into_pyarray(py).unbind()
    }

    #[getter]
    fn lt_i(&self, py: Python<'_>) -> Py<PyArray1<i64>> {
        self.lt_i.clone().into_pyarray(py).unbind()
    }

    #[getter]
    fn lu_x(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        arr1(py, &self.lu_x)
    }

    #[getter]
    fn lu_p(&self, py: Python<'_>) -> Py<PyArray1<i64>> {
        self.lu_p.clone().into_pyarray(py).unbind()
    }

    #[getter]
    fn lu_i(&self, py: Python<'_>) -> Py<PyArray1<i64>> {
        self.lu_i.clone().into_pyarray(py).unbind()
    }

    #[getter]
    fn ut_x(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        arr1(py, &self.ut_x)
    }

    #[getter]
    fn xwts(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        arr1(py, &self.xwts)
    }

    #[getter(V)]
    fn v(&self, py: Python<'_>) -> PyResult<Py<PyArray2<f64>>> {
        arr2(py, self.n, self.p, &self.v)
    }

    #[getter(VtV)]
    fn vtv(&self, py: Python<'_>) -> PyResult<Py<PyArray2<f64>>> {
        arr2(py, self.p, self.p, &self.vtv_full())
    }

    #[getter(RZX)]
    fn rzx(&self, py: Python<'_>) -> PyResult<Py<PyArray2<f64>>> {
        arr2(py, self.q, self.p, &self.rzx)
    }

    #[getter(RX)]
    fn rx(&self, py: Python<'_>) -> PyResult<Py<PyArray2<f64>>> {
        arr2(py, self.p, self.p, &self.rx)
    }

    /// `merPredD::unsc()`: `tcrossprod(RXi)`, the unscaled covariance of the
    /// fixed effects, `p`-by-`p`.
    fn unsc(&self, py: Python<'_>) -> PyResult<Py<PyArray2<f64>>> {
        arr2(py, self.p, self.p, &unsc(&self.rx, self.p))
    }

    #[getter(Vtr)]
    fn vtr(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        arr1(py, &self.vtr)
    }

    #[getter(Utr)]
    fn utr(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        arr1(py, &self.utr)
    }

    #[getter]
    fn beta0(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        arr1(py, &self.beta0)
    }

    #[setter]
    fn set_beta0(&mut self, v: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let v = vec1(v)?;
        if v.len() != self.p {
            return Err(PyValueError::new_err("setBeta0: dimension mismatch"));
        }
        self.beta0 = v;
        Ok(())
    }

    #[getter]
    fn u0(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        arr1(py, &self.u0)
    }

    #[setter]
    fn set_u0(&mut self, v: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let v = vec1(v)?;
        if v.len() != self.q {
            return Err(PyValueError::new_err("setU0: dimension mismatch"));
        }
        self.u0 = v;
        Ok(())
    }

    #[getter]
    fn delb(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        arr1(py, &self.delb)
    }

    #[setter]
    fn set_delb(&mut self, v: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let v = vec1(v)?;
        if v.len() != self.p {
            return Err(PyValueError::new_err("setDelb: dimension mismatch"));
        }
        self.delb = v;
        Ok(())
    }

    #[getter]
    fn delu(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        arr1(py, &self.delu)
    }

    #[setter]
    fn set_delu(&mut self, v: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let v = vec1(v)?;
        if v.len() != self.q {
            return Err(PyValueError::new_err("setDelu: dimension mismatch"));
        }
        self.delu = v;
        Ok(())
    }

    #[getter]
    fn ldl2(&self) -> f64 {
        self.ldl2
    }

    #[getter]
    fn ldrx2(&self) -> f64 {
        self.ldrx2
    }

    #[getter]
    fn cc_numer(&self) -> f64 {
        self.cc_numer
    }
}

/// `pwrssUpdate (rp, pp, u_only, tol, maxit, 0)`; returns the final penalized
/// deviance.
#[pyfunction]
fn glmer_pwrss(
    py: Python<'_>,
    pp: &Bound<'_, MerPredD>,
    rp: &Bound<'_, GlmResp>,
    u_only: bool,
    tol: f64,
    maxit: usize,
) -> PyResult<f64> {
    let mut pp = pp.borrow_mut();
    let mut rp = rp.borrow_mut();
    pwrss(py, &mut pp, &mut rp, u_only, tol, maxit)
}

/// `glmerAGQ` after its PIRLS: the adaptive Gauss-Hermite deviance of a
/// model with one scalar random-effects term from the conditional modes
/// `pp` and `rp` hold. `gqmat` is `GHrule`'s `(z, w, ldnorm)` matrix and
/// `fac` the 0-based level of each observation.
#[pyfunction]
fn glmer_agq_deviance(
    py: Python<'_>,
    pp: &Bound<'_, MerPredD>,
    rp: &Bound<'_, GlmResp>,
    gqmat: PyReadonlyArray2<'_, f64>,
    fac: PyReadonlyArray1<'_, i64>,
) -> PyResult<f64> {
    let mut pp = pp.borrow_mut();
    let mut rp = rp.borrow_mut();
    let gq = gqmat.as_array();
    if gq.ncols() != 3 {
        return Err(PyValueError::new_err("GQmat must have three columns"));
    }
    let q = pp.u0.len();
    let fac: Vec<usize> = fac.as_slice()?.iter().map(|&k| k as usize).collect();
    if fac.len() != rp.mu.len() {
        return Err(PyValueError::new_err(
            "size of fac must match dimension of response vector",
        ));
    }
    if fac.iter().any(|&k| k >= q) {
        return Err(PyValueError::new_err(
            "fac has a level beyond the random effects",
        ));
    }
    let devc0 = devc_col(&fac, &pp.u_(1.0), &rp.dev_resid_(py)?);
    let lx = match pp.l_values(py) {
        Some(lx) if lx.len() == q => lx,
        _ => {
            return Err(PyValueError::new_err(
                "AGQ only defined for a single scalar random-effects term",
            ))
        }
    };
    let sd: Vec<f64> = lx.iter().map(|&v| 1.0 / v).collect();
    let sqrt2pi = (2.0 * PI).sqrt();
    let mut mult = vec![0.0f64; q];
    for row in gq.rows() {
        let (zknot, w, ldnorm) = (row[0], row[1], row[2]);
        if zknot == 0.0 {
            for m in mult.iter_mut() {
                *m += w;
            }
        } else {
            pp.u0 = sd.iter().map(|&s| zknot * s).collect();
            let lp = pp.lin_pred_(1.0);
            rp.update_mu_(py, &lp)?;
            let devc = devc_col(&fac, &pp.u_(1.0), &rp.dev_resid_(py)?);
            for k in 0..q {
                mult[k] += (-0.5 * (devc[k] - devc0[k]) - ldnorm).exp() * w / sqrt2pi;
            }
        }
    }
    pp.u0 = vec![0.0; q];
    let lp = pp.lin_pred_(1.0);
    rp.update_mu_(py, &lp)?;
    let prod = mult.iter().fold(1.0f64, |a, &m| a * m);
    Ok(rfma(prod.ln(), -2.0, seq_sum(&devc0) + pp.ldl2))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MerPredD>()?;
    m.add_class::<GlmResp>()?;
    m.add_function(wrap_pyfunction!(glmer_pwrss, m)?)?;
    m.add_function(wrap_pyfunction!(glmer_agq_deviance, m)?)?;
    Ok(())
}
