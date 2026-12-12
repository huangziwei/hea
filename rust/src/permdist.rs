//! R's `permdist.c` (stats): the Streitberg–Röhmel shift algorithm for the
//! exact permutation densities of the one- and two-sample rank tests with
//! integer scores (`C_dpermdist1`, `C_dpermdist2`, which `.dsignrank` and
//! `.dwilcox` in `wilcox.test.R` call when there are ties or zeroes).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// `dpermdist2(x, m)`: the density of `sum(x[seq_len(m)])` over every way of
/// taking `m` of the sorted integer scores `x`, on the support
/// `min(score_b):sum(score_b)` (`sum_b` values, `sum_b` the sum of the `m`
/// largest scores). Row `i` of `H` gains row `i - 1` shifted by the score,
/// rows from `min(m, k + 1)` down to 1; the two rows never overlap, so each
/// row's update is one addition per element in any order.
pub fn dpermdist2_impl(scores: &[i64], m: usize) -> Result<Vec<f64>, &'static str> {
    let n = scores.len();
    let sum_a = m;
    let sum_b: i64 = scores[n - sum_a..].iter().sum();
    let sum_bp1 = (sum_b + 1) as usize;
    let mut dh = vec![0.0f64; (sum_a + 1) * sum_bp1];
    dh[0] = 1.0;
    let mut s_a = 0usize;
    let mut s_b: i64 = 0;
    for &sk in scores {
        s_a += 1;
        s_b += sk;
        let min_b = sum_b.min(s_b);
        if min_b < sk {
            continue;
        }
        let (lo, hi) = (sk as usize, min_b as usize);
        for i in (1..=sum_a.min(s_a)).rev() {
            let (prev, cur) = dh.split_at_mut(i * sum_bp1);
            let src = &prev[(i - 1) * sum_bp1..(i - 1) * sum_bp1 + hi - lo + 1];
            for (d, s) in cur[lo..=hi].iter_mut().zip(src) {
                *d += *s;
            }
        }
    }
    let idx = sum_a * sum_bp1 + 1;
    let mut ret = vec![0.0f64; sum_b.max(0) as usize];
    let mut msum = 0.0f64;
    for (j, r) in ret.iter_mut().enumerate() {
        let v = dh[idx + j];
        if !v.is_finite() {
            return Err("overflow error; cannot compute exact distribution");
        }
        *r = v;
        msum += v;
    }
    if !msum.is_finite() || msum == 0.0 {
        return Err("overflow error; cannot compute exact distribution");
    }
    for r in ret.iter_mut() {
        *r /= msum;
    }
    Ok(ret)
}

/// `dpermdist1(x)`: the density of the sum of the positive elements over
/// every sign flip of the integer scores `x`, on `0:sum(x)`. The update
/// runs `H[i] += H[i - x[k]]` from the top down, so each `H[i - x[k]]` is
/// read before this score's pass reaches it.
pub fn dpermdist1_impl(scores: &[i64]) -> Result<Vec<f64>, &'static str> {
    let sum_a: i64 = scores.iter().sum();
    let mut dh = vec![0.0f64; sum_a as usize + 1];
    dh[0] = 1.0;
    let mut s_a: i64 = 0;
    for &sk in scores {
        s_a += sk;
        let mut i = s_a;
        while i >= sk {
            dh[i as usize] += dh[(i - sk) as usize];
            i -= 1;
        }
    }
    let mut msum = 0.0f64;
    for &v in &dh {
        if !v.is_finite() {
            return Err("overflow error: cannot compute exact distribution");
        }
        msum += v;
    }
    if !msum.is_finite() || msum == 0.0 {
        return Err("overflow error: cannot compute exact distribution");
    }
    for v in dh.iter_mut() {
        *v /= msum;
    }
    Ok(dh)
}

fn check_scores(scores: &[i64]) -> PyResult<()> {
    if scores.iter().any(|&s| s < 1) {
        return Err(PyValueError::new_err("'z' is not a rank vector"));
    }
    Ok(())
}

#[pyfunction]
fn dpermdist1(py: Python<'_>, scores: Vec<i64>) -> PyResult<Vec<f64>> {
    check_scores(&scores)?;
    py.allow_threads(|| dpermdist1_impl(&scores))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn dpermdist2(py: Python<'_>, scores: Vec<i64>, m: i64) -> PyResult<Vec<f64>> {
    check_scores(&scores)?;
    if m < 0 || m as usize > scores.len() {
        return Err(PyValueError::new_err(
            "dpermdist2: 'm' must lie between 0 and the number of scores",
        ));
    }
    py.allow_threads(|| dpermdist2_impl(&scores, m as usize))
        .map_err(PyValueError::new_err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(dpermdist1, m)?)?;
    m.add_function(wrap_pyfunction!(dpermdist2, m)?)?;
    Ok(())
}
