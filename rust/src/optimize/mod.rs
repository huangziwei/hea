mod bobyqa;
mod lbfgsb;
mod linpack;
mod uncmin;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

struct PyObj<'py> {
    py: Python<'py>,
    fcn: PyObject,
    d1fcn: PyObject,
    d2fcn: Option<PyObject>,
}

impl uncmin::Obj for PyObj<'_> {
    fn fcn(&mut self, x: &[f64]) -> PyResult<f64> {
        let xa = x.to_vec().into_pyarray(self.py);
        let args = PyTuple::new(self.py, [xa])?;
        self.fcn.call1(self.py, args)?.extract::<f64>(self.py)
    }

    fn d1fcn(&mut self, x: &[f64], g: &mut [f64]) -> PyResult<()> {
        let xa = x.to_vec().into_pyarray(self.py);
        let args = PyTuple::new(self.py, [xa])?;
        let res = self.d1fcn.call1(self.py, args)?;
        let v: Vec<f64> = res.extract(self.py)?;
        g[..v.len()].copy_from_slice(&v);
        Ok(())
    }

    fn d2fcn(&mut self, x: &[f64], a: &mut [f64], nr: usize) -> PyResult<()> {
        let d2 = self.d2fcn.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("d2fcn requested but not supplied")
        })?;
        let n = x.len();
        let xa = x.to_vec().into_pyarray(self.py);
        let args = PyTuple::new(self.py, [xa])?;
        let res = d2.call1(self.py, args)?;
        let v: Vec<f64> = res.extract(self.py)?; // n*n column-major
        for j in 0..n {
            for i in j..n {
                a[i + j * nr] = v[i + j * n];
            }
        }
        Ok(())
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (x0, fcn, d1fcn, d2fcn, typsiz, fscale, method, iexp, msg,
                    ndigit, itnlim, iagflg, iahflg, dlt, gradtl, stepmx, steptl))]
pub fn optif9(
    py: Python<'_>,
    x0: PyReadonlyArray1<f64>,
    fcn: PyObject,
    d1fcn: PyObject,
    d2fcn: Option<PyObject>,
    typsiz: PyReadonlyArray1<f64>,
    fscale: f64,
    method: i32,
    iexp: i32,
    msg: i32,
    ndigit: i32,
    itnlim: i32,
    iagflg: i32,
    iahflg: i32,
    dlt: f64,
    gradtl: f64,
    stepmx: f64,
    steptl: f64,
) -> PyResult<(Py<PyArray1<f64>>, f64, Py<PyArray1<f64>>, i32, i32, i32)> {
    let mut x = x0.as_slice()?.to_vec();
    let mut ts = typsiz.as_slice()?.to_vec();
    let n = x.len();
    let mut xpls = vec![0.0; n];
    let mut gpls = vec![0.0; n];
    let mut obj = PyObj {
        py,
        fcn,
        d1fcn,
        d2fcn,
    };
    let (fpls, itrmcd, itncnt, msg_out) = uncmin::optdrv(
        n, &mut x, &mut obj, &mut ts, fscale, method, iexp, msg, ndigit, itnlim, iagflg, iahflg,
        dlt, gradtl, stepmx, steptl, &mut xpls, &mut gpls,
    )?;
    Ok((
        xpls.into_pyarray(py).unbind(),
        fpls,
        gpls.into_pyarray(py).unbind(),
        itrmcd,
        itncnt,
        msg_out,
    ))
}

#[pyfunction]
#[pyo3(signature = (x, fval, fcn, ndigit, typsiz))]
pub fn uncmin_fdhess(
    py: Python<'_>,
    x: PyReadonlyArray1<f64>,
    fval: f64,
    fcn: PyObject,
    ndigit: i32,
    typsiz: PyReadonlyArray1<f64>,
) -> PyResult<Py<PyArray1<f64>>> {
    let mut xv = x.as_slice()?.to_vec();
    let ts = typsiz.as_slice()?.to_vec();
    let n = xv.len();
    let mut h = vec![0.0; n * n];
    let mut obj = PyObj {
        py,
        fcn,
        d1fcn: py.None(),
        d2fcn: None,
    };
    uncmin::fdhess(n, &mut xv, fval, &mut obj, &mut h, n, ndigit, &ts)?;
    Ok(h.into_pyarray(py).unbind())
}

struct PyLbObj<'py> {
    py: Python<'py>,
    fminfn: PyObject,
    fmingr: PyObject,
}

impl lbfgsb::Objective for PyLbObj<'_> {
    fn f(&mut self, x: &[f64]) -> PyResult<f64> {
        let xa = x.to_vec().into_pyarray(self.py);
        let args = PyTuple::new(self.py, [xa])?;
        self.fminfn.call1(self.py, args)?.extract::<f64>(self.py)
    }

    fn grad(&mut self, x: &[f64], g: &mut [f64]) -> PyResult<()> {
        let xa = x.to_vec().into_pyarray(self.py);
        let args = PyTuple::new(self.py, [xa])?;
        let res = self.fmingr.call1(self.py, args)?;
        let v: Vec<f64> = res.extract(self.py)?;
        g[..v.len()].copy_from_slice(&v);
        Ok(())
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (n, m, x0, lo, up, nbd, fminfn, fmingr, factr, pgtol, maxit))]
pub fn lbfgsb_drive(
    py: Python<'_>,
    n: usize,
    m: usize,
    x0: PyReadonlyArray1<f64>,
    lo: PyReadonlyArray1<f64>,
    up: PyReadonlyArray1<f64>,
    nbd: PyReadonlyArray1<i64>,
    fminfn: PyObject,
    fmingr: PyObject,
    factr: f64,
    pgtol: f64,
    maxit: i32,
) -> PyResult<(Py<PyArray1<f64>>, f64, i32, i32, i32, String)> {
    let mut x = x0.as_slice()?.to_vec();
    let lov = lo.as_slice()?.to_vec();
    let upv = up.as_slice()?.to_vec();
    let nbdv: Vec<i32> = nbd.as_slice()?.iter().map(|&v| v as i32).collect();
    let mut obj = PyLbObj { py, fminfn, fmingr };
    let (fmin, fail, fncount, grcount, msg) = lbfgsb::lbfgsb_drive(
        n, m, &mut x, &lov, &upv, &nbdv, &mut obj, factr, pgtol, maxit,
    )?;
    Ok((
        x.into_pyarray(py).unbind(),
        fmin,
        fail,
        fncount,
        grcount,
        msg,
    ))
}

/// BOBYQB of `bobyqa.rs` for `hea.models.gmm._bobyqa_bobyqb`: `x`, `xl`,
/// `xu`, `sl` and `su` are BOBYQA's arrays after its bound check, `calfun`
/// takes the point as a float array. `nlopt` selects NLopt's `bobyqb_` with
/// the stops `ftol_rel`, `ftol_abs`, `maxeval`, `minf_max` and `maxtime`
/// (seconds from this call), otherwise minqa's with `maxfun`; `trace`, when
/// given, is called as minqa's `minqit` with the new RHO, the evaluations so
/// far, `FVAL(KOPT)` and `XBASE + XOPT`. Returns `(x, f, nevals, code)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (calfun, n, npt, x, xl, xu, rhobeg, rhoend, maxfun, sl, su,
                    nlopt, ftol_rel, ftol_abs, maxeval, minf_max, maxtime=0.0, trace=None))]
pub fn bobyqa_bobyqb(
    py: Python<'_>,
    calfun: PyObject,
    n: usize,
    npt: usize,
    x: PyReadonlyArray1<f64>,
    xl: PyReadonlyArray1<f64>,
    xu: PyReadonlyArray1<f64>,
    rhobeg: f64,
    rhoend: f64,
    maxfun: i64,
    sl: PyReadonlyArray1<f64>,
    su: PyReadonlyArray1<f64>,
    nlopt: bool,
    ftol_rel: f64,
    ftol_abs: f64,
    maxeval: i64,
    minf_max: f64,
    maxtime: f64,
    trace: Option<PyObject>,
) -> PyResult<(Py<PyArray1<f64>>, f64, usize, i32)> {
    let start = std::time::Instant::now();
    let mut xv = x.as_array().to_vec();
    let xlv = xl.as_array().to_vec();
    let xuv = xu.as_array().to_vec();
    let slv = sl.as_array().to_vec();
    let suv = su.as_array().to_vec();
    if n == 0 || [&xv, &xlv, &xuv, &slv, &suv].iter().any(|a| a.len() != n) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "x, xl, xu, sl and su must all have length n >= 1",
        ));
    }
    if npt < n + 2 || npt > (n + 2) * (n + 1) / 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "npt must lie in [n + 2, (n + 1)(n + 2)/2]",
        ));
    }
    let stop = bobyqa::Stop {
        nlopt,
        maxfun: maxfun.max(0) as usize,
        ftol_rel,
        ftol_abs,
        maxeval,
        minf_max,
        maxtime,
        start,
    };
    let mut cb = |xs: &[f64]| -> PyResult<f64> {
        let xa = xs.to_vec().into_pyarray(py);
        let args = PyTuple::new(py, [xa])?;
        calfun.call1(py, args)?.extract::<f64>(py)
    };
    let mut tr = |rho: f64, nf: usize, fopt: f64, xs: &[f64]| -> PyResult<()> {
        if let Some(t) = &trace {
            t.call1(py, (rho, nf, fopt, xs.to_vec().into_pyarray(py)))?;
        }
        Ok(())
    };
    let minqit: Option<bobyqa::Minqit<'_, PyErr>> =
        if trace.is_some() { Some(&mut tr) } else { None };
    let (f, nevals, code) = bobyqa::bobyqb(
        &mut cb, n, npt, &mut xv, &xlv, &xuv, rhobeg, rhoend, &stop, &slv, &suv, minqit,
    )?;
    Ok((xv.into_pyarray(py).unbind(), f, nevals, code))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(bobyqa_bobyqb, m)?)?;
    m.add_function(wrap_pyfunction!(optif9, m)?)?;
    m.add_function(wrap_pyfunction!(uncmin_fdhess, m)?)?;
    m.add_function(wrap_pyfunction!(lbfgsb_drive, m)?)?;
    Ok(())
}
