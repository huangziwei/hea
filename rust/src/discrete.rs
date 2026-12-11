//! bam `discrete=TRUE` helpers: mgcv's weighted bin accumulation (the
//! `X'Wy` scatter of `singleXty`/`tensorXty`) and `rwMatrix`, the AR1 row
//! recombination.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;

use crate::nmath::util::rfma;

fn indices_in_range(idx: &[i64], m: usize) -> bool {
    let hi = m as i64;
    idx.iter().all(|&v| v >= 0 && v < hi)
}

/// Borrow a C-contiguous numpy buffer, copying only if it is not (the caller
/// passes `np.ascontiguousarray`, so the copy is a correctness fallback): mgcv
/// reads `k` and `w` straight out of the caller's arrays (`Ki = k +
/// (ks[im]+s)*n`), and so does this.
macro_rules! borrow_flat {
    ($arr:expr, $ty:ty) => {
        match $arr.as_slice() {
            Ok(s) => std::borrow::Cow::Borrowed(s),
            Err(_) => {
                std::borrow::Cow::Owned($arr.as_array().iter().copied().collect::<Vec<$ty>>())
            }
        }
    };
}

/// `wb[K[row]] += v[row]` (or `+= v[row]·u[row]`) in one fused pass — mgcv's
/// weighted bin accumulation in `singleXty` (discrete.c:327), the loop
/// `XWXijs` writes as `wb[K[kk]] += w[kk]` (:1786).
///
/// It replaces `np.bincount(K, weights=v, minlength=m)`, which cannot fuse
/// the `v·u` product (forcing an `n`-long temporary) and pays a bounds check
/// per row that the one-shot [`indices_in_range`] proof removes.
#[pyfunction]
#[pyo3(name = "bin_accum")]
fn bin_accum<'py>(
    py: Python<'py>,
    k: PyReadonlyArray1<'py, i64>,
    v: PyReadonlyArray1<'py, f64>,
    u: PyReadonlyArray1<'py, f64>,
    m: usize,
) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
    let k_f = borrow_flat!(k, i64);
    let v_f = borrow_flat!(v, f64);
    let u_f = borrow_flat!(u, f64);
    let n = k_f.len();
    if v_f.len() < n || (!u_f.is_empty() && u_f.len() < n) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "bin_accum: weight arrays shorter than the index array",
        ));
    }
    if !indices_in_range(&k_f, m) {
        return Err(pyo3::exceptions::PyIndexError::new_err(format!(
            "bin_accum: index out of range for {m} bins"
        )));
    }
    let out = py.allow_threads(|| {
        let mut wb = vec![0.0f64; m];
        if m == 1 {
            let mut s = 0.0f64;
            if u_f.is_empty() {
                for row in 0..n {
                    s += v_f[row];
                }
            } else {
                for row in 0..n {
                    s += v_f[row] * u_f[row];
                }
            }
            wb[0] = s;
            return wb;
        }
        // SAFETY: `indices_in_range` proved every k < m, and the length check
        // above covers v/u. Accumulation stays row-ascending, as in mgcv.
        unsafe {
            if u_f.is_empty() {
                for row in 0..n {
                    *wb.get_unchecked_mut(*k_f.get_unchecked(row) as usize) +=
                        *v_f.get_unchecked(row);
                }
            } else {
                for row in 0..n {
                    *wb.get_unchecked_mut(*k_f.get_unchecked(row) as usize) +=
                        *v_f.get_unchecked(row) * *u_f.get_unchecked(row);
                }
            }
        }
        wb
    });
    Ok(numpy::PyArray1::from_vec(py, out))
}

/// `rwMatrix` (src/misc.c:710-748; R wrapper bam.r:18-29) — recombine the rows of
/// the (n, p) matrix `x` per `stop`/`row`/`w`. Forward (`trans=false`): output row
/// `i` is `Σ_{j ∈ seg(i)} w[j]·x[row[j], :]`, the segment `seg(i) = start..stop[i]+1`
/// with `start = stop[i-1]+1` (`stop[-1] = -1`). Transpose (`trans=true`): the
/// scatter adjoint `out[row[j], :] += w[j]·x[i, :]` over the same `(i, j)` pairs,
/// `out` zero at outset (misc.c:730).
///
/// Both fold left-to-right in mgcv's i-outer/j-inner (== global k-ascending) order,
/// fusing each `*X1p += weight * *Xp` (misc.c:742) to `fma` as clang does on arm64,
/// via `rfma`.
///
/// `stop` (length n) and `row` (length K = Σ segment lengths) arrive 0-based (the
/// Python wrapper subtracts mgcv's 1-based R indices). Indexing is logical, so the
/// column layout of `x` is irrelevant — each output column is an independent fold.
#[pyfunction]
#[pyo3(name = "rw_matrix")]
fn rw_matrix<'py>(
    py: Python<'py>,
    stop: PyReadonlyArray1<'py, i64>,
    row: PyReadonlyArray1<'py, i64>,
    w: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray2<'py, f64>,
    trans: bool,
) -> Bound<'py, PyArray2<f64>> {
    let n = x.shape()[0];
    let p = x.shape()[1];
    let stop_f: Vec<i64> = stop.as_array().iter().copied().collect();
    let row_f: Vec<i64> = row.as_array().iter().copied().collect();
    let w_f: Vec<f64> = w.as_array().iter().copied().collect();
    let x_f: Vec<f64> = x.as_array().iter().copied().collect(); // (n, p) row-major
    let mut out = vec![0.0f64; n * p];
    // misc.c:731-745 verbatim: i outer over output rows, j inner over the segment's
    // input rows; `start` advances to `stop[i]+1` each row. x_f (src) and out (dst)
    // are separate buffers, so no aliasing across the borrow.
    let mut start: i64 = 0;
    for i in 0..n {
        let end = stop_f[i] + 1;
        let mut j = start;
        while j < end {
            let jj = j as usize;
            let weight = w_f[jj];
            let rj = row_f[jj] as usize;
            let (src_row, dst_row) = if trans { (i, rj) } else { (rj, i) };
            let src = &x_f[src_row * p..src_row * p + p];
            let dst = &mut out[dst_row * p..dst_row * p + p];
            for c in 0..p {
                dst[c] = rfma(weight, src[c], dst[c]); // misc.c:742 → fmadd on arm64
            }
            j += 1;
        }
        start = end;
    }
    Array2::from_shape_vec((n, p), out)
        .unwrap()
        .into_pyarray(py)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(bin_accum, m)?)?;
    m.add_function(wrap_pyfunction!(rw_matrix, m)?)?;
    Ok(())
}
