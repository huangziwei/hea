#![allow(dead_code)]

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub fn rfma(a: f64, b: f64, c: f64) -> f64 {
    a.mul_add(b, c)
}
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
pub fn rfma(a: f64, b: f64, c: f64) -> f64 {
    a * b + c
}

pub fn frexp(x: f64) -> (f64, i32) {
    let mut bits = x.to_bits();
    let ee = ((bits >> 52) & 0x7ff) as i32;
    if ee == 0 {
        if x != 0.0 {
            let (m, e) = frexp(x * f64::from_bits(0x43f0000000000000));
            return (m, e - 64);
        }
        return (x, 0);
    } else if ee == 0x7ff {
        return (x, 0); // inf / nan
    }
    let e = ee - 0x3fe;
    bits &= 0x800fffffffffffff;
    bits |= 0x3fe0000000000000;
    (f64::from_bits(bits), e)
}

pub fn ldexp(x: f64, mut n: i32) -> f64 {
    let mut y = x;
    let p1023 = f64::from_bits(0x7fe0000000000000); // 2^1023
    let p_1022 = f64::from_bits(0x0010000000000000); // 2^-1022
    let p53 = f64::from_bits(0x4340000000000000); // 2^53
    if n > 1023 {
        y *= p1023;
        n -= 1023;
        if n > 1023 {
            y *= p1023;
            n -= 1023;
            if n > 1023 {
                n = 1023;
            }
        }
    } else if n < -1022 {
        y *= p_1022 * p53;
        n += 1022 - 53;
        if n < -1022 {
            y *= p_1022 * p53;
            n += 1022 - 53;
            if n < -1022 {
                n = -1022;
            }
        }
    }
    y * f64::from_bits(((0x3ff + n) as u64) << 52)
}

#[inline]
pub fn round_half_even(x: f64) -> f64 {
    x.round_ties_even()
}

pub fn r_pow_di(mut x: f64, mut n: i64) -> f64 {
    let mut pow = 1.0;
    if x.is_nan() {
        return x;
    }
    if n != 0 {
        if !x.is_finite() {
            return x.powf(n as f64); // R: R_pow(x, (double)n)
        }
        let is_neg = n < 0;
        if is_neg {
            n = -n;
        }
        loop {
            if n & 1 == 1 {
                pow *= x;
            }
            n >>= 1;
            if n != 0 {
                x *= x;
            } else {
                break;
            }
        }
        if is_neg {
            pow = 1.0 / pow;
        }
    }
    pow
}

/// Elementwise `rfma(a, b, c)` over three equal-length arrays: the
/// vector form of a C loop `y[i] = a[i]*b[i] + c[i]` as R's arm64 build
/// contracts it (one rounding), or the two-rounding form elsewhere.
#[pyo3::pyfunction]
pub fn rfma_vec<'py>(
    py: pyo3::Python<'py>,
    a: numpy::PyReadonlyArray1<'py, f64>,
    b: numpy::PyReadonlyArray1<'py, f64>,
    c: numpy::PyReadonlyArray1<'py, f64>,
) -> pyo3::PyResult<pyo3::Bound<'py, numpy::PyArray1<f64>>> {
    use numpy::IntoPyArray;
    let (a, b, c) = (a.as_array(), b.as_array(), c.as_array());
    if a.len() != b.len() || a.len() != c.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "rfma_vec: length mismatch",
        ));
    }
    let out: Vec<f64> = (0..a.len()).map(|i| rfma(a[i], b[i], c[i])).collect();
    Ok(out.into_pyarray(py))
}

/// R's `x ^ y` for doubles (arithmetic.c `R_POW` and `R_pow`): `x*x` at
/// `y == 2`, 1 at `x == 1` or `y == 0`, R's cases for `x == 0`, the
/// sequential products at `y` 3 and 4 for `-11 <= x <= 11`, libm `pow` for
/// any other finite pair (so `y == 0.5` is `pow`, not `sqrt`), and R's
/// limits where an operand is infinite or NaN. A finite pair that is none
/// of those cases goes straight to `pow`.
#[inline]
pub fn r_pow(x: f64, y: f64) -> f64 {
    if x.is_finite()
        && y.is_finite()
        && y != 2.0
        && y != 3.0
        && y != 4.0
        && y != 0.0
        && x != 1.0
        && x != 0.0
    {
        return x.powf(y);
    }
    r_pow_cases(x, y)
}

fn r_pow_cases(x: f64, y: f64) -> f64 {
    if y == 2.0 {
        return x * x;
    }
    if x == 1.0 || y == 0.0 {
        return 1.0;
    }
    if x == 0.0 {
        return if y > 0.0 {
            0.0
        } else if y < 0.0 {
            f64::INFINITY
        } else {
            y
        };
    }
    if (-11.0..=11.0).contains(&x) {
        if y == 3.0 {
            return x * x * x;
        }
        if y == 4.0 {
            return x * x * x * x;
        }
    }
    if x.is_finite() && y.is_finite() {
        return x.powf(y);
    }
    if x.is_nan() || y.is_nan() {
        return fadd_ordered(x, y);
    }
    if !x.is_finite() {
        if x > 0.0 {
            return if y < 0.0 { 0.0 } else { f64::INFINITY };
        }
        if y.is_finite() && y == y.floor() {
            return if y < 0.0 {
                0.0
            } else if y % 2.0 != 0.0 {
                x
            } else {
                -x
            };
        }
    }
    if !y.is_finite() && x >= 0.0 {
        if y > 0.0 {
            return if x >= 1.0 { f64::INFINITY } else { 0.0 };
        }
        return if x < 1.0 { f64::INFINITY } else { 0.0 };
    }
    f64::NAN
}

/// Length from which the elementwise libm maps run in parallel.
const R_POW_PAR: usize = 32768;

/// Elementwise [`r_pow`] of `x` to the scalar power `y`: R's `x ^ y`,
/// mapped in parallel over long vectors (each element on its own).
#[pyo3::pyfunction]
pub fn r_pow_vec<'py>(
    py: pyo3::Python<'py>,
    x: numpy::PyReadonlyArray1<'py, f64>,
    y: f64,
) -> pyo3::PyResult<pyo3::Bound<'py, numpy::PyArray1<f64>>> {
    use numpy::IntoPyArray;
    use rayon::prelude::*;
    let x = x.as_array();
    let out: Vec<f64> = match x.as_slice() {
        Some(xs) if xs.len() >= R_POW_PAR => py.allow_threads(|| {
            xs.par_iter()
                .with_min_len(R_POW_PAR / 4)
                .map(|&v| r_pow(v, y))
                .collect()
        }),
        Some(xs) => xs.iter().map(|&v| r_pow(v, y)).collect(),
        None => x.iter().map(|&v| r_pow(v, y)).collect(),
    };
    Ok(out.into_pyarray(py))
}

/// libm `tanh` element by element, R's `tanh`, in parallel over long
/// vectors (numpy's `tanh` is a vector kernel of its own).
#[pyo3::pyfunction]
pub fn tanh_vec<'py>(
    py: pyo3::Python<'py>,
    x: numpy::PyReadonlyArray1<'py, f64>,
) -> pyo3::PyResult<pyo3::Bound<'py, numpy::PyArray1<f64>>> {
    use numpy::IntoPyArray;
    use rayon::prelude::*;
    let x = x.as_array();
    let out: Vec<f64> = match x.as_slice() {
        Some(xs) if xs.len() >= R_POW_PAR => py.allow_threads(|| {
            xs.par_iter()
                .with_min_len(R_POW_PAR / 4)
                .map(|&v| v.tanh())
                .collect()
        }),
        Some(xs) => xs.iter().map(|&v| v.tanh()).collect(),
        None => x.iter().map(|&v| v.tanh()).collect(),
    };
    Ok(out.into_pyarray(py))
}

/// Elementwise [`r_pow`] over two arrays of one length: R's `x ^ y` when the
/// exponent is a vector too, mapped in parallel over long vectors (each
/// element on its own).
#[pyo3::pyfunction]
pub fn r_pow_vv<'py>(
    py: pyo3::Python<'py>,
    x: numpy::PyReadonlyArray1<'py, f64>,
    y: numpy::PyReadonlyArray1<'py, f64>,
) -> pyo3::PyResult<pyo3::Bound<'py, numpy::PyArray1<f64>>> {
    use numpy::IntoPyArray;
    use rayon::prelude::*;
    let x = x.as_array();
    let y = y.as_array();
    if x.len() != y.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "x and y differ in length",
        ));
    }
    let out: Vec<f64> = match (x.as_slice(), y.as_slice()) {
        (Some(xs), Some(ys)) if xs.len() >= R_POW_PAR => py.allow_threads(|| {
            xs.par_iter()
                .zip(ys.par_iter())
                .with_min_len(R_POW_PAR / 4)
                .map(|(&a, &b)| r_pow(a, b))
                .collect()
        }),
        (Some(xs), Some(ys)) => xs.iter().zip(ys).map(|(&a, &b)| r_pow(a, b)).collect(),
        _ => x.iter().zip(y.iter()).map(|(&a, &b)| r_pow(a, b)).collect(),
    };
    Ok(out.into_pyarray(py))
}

/// `c[i] = rfma(a[i], b[i], c[i])` in place over three contiguous arrays of
/// one length: a C loop `*p2 += *p0 * *p1` as R's arm64 build contracts it.
#[pyo3::pyfunction]
pub fn rfma_acc(
    mut c: numpy::PyReadwriteArray1<'_, f64>,
    a: numpy::PyReadonlyArray1<'_, f64>,
    b: numpy::PyReadonlyArray1<'_, f64>,
) -> pyo3::PyResult<()> {
    let (a, b) = (a.as_slice()?, b.as_slice()?);
    let c = c.as_slice_mut()?;
    if a.len() != c.len() || b.len() != c.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "rfma_acc: length mismatch",
        ));
    }
    for ((ci, &ai), &bi) in c.iter_mut().zip(a).zip(b) {
        *ci = rfma(ai, bi, *ci);
    }
    Ok(())
}

const QUIET_BIT: u64 = 0x0008_0000_0000_0000;

/// What AArch64's `fadd(a, b)` returns (`FPProcessNaNs`): a signaling NaN
/// operand quieted, `a` before `b`; else a quiet NaN operand, `a` before
/// `b`; else the sum. Which NaN a sum ends in decides whether R prints it as
/// NA or NaN, and LLVM may swap an addition's operands, so the in-order sums
/// redo a NaN result with this rule in the operand order of R's loop.
#[inline]
fn fadd_ordered(a: f64, b: f64) -> f64 {
    nan_operand(a, b).unwrap_or(a + b)
}

/// The NaN AArch64's two-operand arithmetic returns when `a` or `b` is one
/// (`FPProcessNaNs`), in the rule [`fadd_ordered`] states; `None` when
/// neither is.
#[inline]
fn nan_operand(a: f64, b: f64) -> Option<f64> {
    let signaling = |v: f64| v.is_nan() && v.to_bits() & QUIET_BIT == 0;
    if signaling(a) {
        Some(f64::from_bits(a.to_bits() | QUIET_BIT))
    } else if signaling(b) {
        Some(f64::from_bits(b.to_bits() | QUIET_BIT))
    } else if a.is_nan() {
        Some(a)
    } else if b.is_nan() {
        Some(b)
    } else {
        None
    }
}

/// `a * b` with the NaN rule of [`fadd_ordered`].
#[inline]
fn fmul_ordered(a: f64, b: f64) -> f64 {
    nan_operand(a, b).unwrap_or(a * b)
}

/// Column sums of `x` (n by p), each column accumulated over its rows in
/// order from 0.0 with plain double additions: R's `LDOUBLE s = 0.0; for (k)
/// s += x[k];` where `long double` is `double`. A column whose sum is NaN
/// is summed again by [`fadd_ordered`] with the running sum as the first
/// operand (`sum`, `colSums`, `mean`), or with the element first when
/// `elem_first` (`rowSums`, whose loop clang compiles that way).
#[pyo3::pyfunction]
#[pyo3(signature = (x, elem_first = false))]
pub fn sum_cols_inorder<'py>(
    py: pyo3::Python<'py>,
    x: numpy::PyReadonlyArray2<'py, f64>,
    elem_first: bool,
) -> pyo3::Bound<'py, numpy::PyArray1<f64>> {
    use numpy::IntoPyArray;
    let a = x.as_array();
    let p = a.shape()[1];
    let mut s = vec![0.0f64; p];
    for row in a.rows() {
        for (sj, v) in s.iter_mut().zip(row.iter()) {
            *sj += *v;
        }
    }
    for (j, sj) in s.iter_mut().enumerate() {
        if sj.is_nan() {
            *sj = a.column(j).iter().fold(0.0, |t, &v| {
                if elem_first {
                    fadd_ordered(v, t)
                } else {
                    fadd_ordered(t, v)
                }
            });
        }
    }
    s.into_pyarray(py)
}

/// `rowSums(h * x)` for two n-by-p column-major matrices: R's `do_colsum`
/// on the product, each row's products (each rounded) added over the
/// columns in order from 0.0 with plain double additions, `long double`
/// being `double`; a row whose sum is NaN is summed again by
/// [`fadd_ordered`] with the element first, as [`sum_cols_inorder`] does
/// for `rowSums`, each product redone by [`fmul_ordered`] with `h`'s entry
/// first, R's `h * x`. A row's sum involves no other row, so row ranges run
/// on separate threads.
#[pyo3::pyfunction]
pub fn rowsums_prod<'py>(
    py: pyo3::Python<'py>,
    h: numpy::PyReadonlyArray2<'py, f64>,
    x: numpy::PyReadonlyArray2<'py, f64>,
) -> pyo3::PyResult<pyo3::Bound<'py, numpy::PyArray1<f64>>> {
    use numpy::IntoPyArray;
    use rayon::prelude::*;
    let (h, x) = (h.as_array(), x.as_array());
    if h.shape() != x.shape() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "rowsums_prod: shapes differ",
        ));
    }
    let (n, p) = (h.shape()[0], h.shape()[1]);
    let ht = h.t();
    let xt = x.t();
    let (Some(hs), Some(xs)) = (ht.as_slice(), xt.as_slice()) else {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "rowsums_prod: both matrices must be column-major",
        ));
    };
    let rows = |r0: usize, out: &mut [f64]| {
        let len = out.len();
        for j in 0..p {
            let c = j * n + r0;
            let (hc, xc) = (&hs[c..c + len], &xs[c..c + len]);
            for ((o, &a), &b) in out.iter_mut().zip(hc).zip(xc) {
                *o += a * b;
            }
        }
    };
    const ROWS: usize = 4096;
    let mut out = vec![0.0f64; n];
    if n * p >= 1 << 16 {
        py.allow_threads(|| {
            out.par_chunks_mut(ROWS)
                .enumerate()
                .for_each(|(k, o)| rows(k * ROWS, o))
        });
    } else {
        rows(0, &mut out);
    }
    for (i, oi) in out.iter_mut().enumerate() {
        if oi.is_nan() {
            *oi = (0..p).fold(0.0, |t, j| {
                fadd_ordered(fmul_ordered(hs[j * n + i], xs[j * n + i]), t)
            });
        }
    }
    Ok(out.into_pyarray(py))
}

/// Whether every entry of the contiguous `a`, in either order, has
/// magnitude below `bound`; a NaN has none. One pass, the blocks on
/// separate threads.
#[pyo3::pyfunction]
pub fn all_abs_below(
    py: pyo3::Python<'_>,
    a: numpy::PyReadonlyArrayDyn<'_, f64>,
    bound: f64,
) -> pyo3::PyResult<bool> {
    use rayon::prelude::*;
    let a = a.as_array();
    let Some(v) = a.as_slice_memory_order() else {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "all_abs_below: the array must be contiguous",
        ));
    };
    let below = |c: &[f64]| c.iter().fold(true, |ok, x| ok & (x.abs() < bound));
    const BLOCK: usize = 1 << 15;
    Ok(if v.len() > BLOCK {
        py.allow_threads(|| v.par_chunks(BLOCK).all(below))
    } else {
        below(v)
    })
}

/// The in-order sum of `x` from 0.0 with plain double additions: R's
/// `LDOUBLE s = 0.0; for (k) s += x[k];` where `long double` is `double`,
/// a NaN result summed again by [`fadd_ordered`] with the running sum first.
#[pyo3::pyfunction]
pub fn sum_inorder(x: numpy::PyReadonlyArray1<'_, f64>) -> f64 {
    let x = x.as_array();
    let mut s = 0.0f64;
    for v in x.iter() {
        s += *v;
    }
    if s.is_nan() {
        s = x.iter().fold(0.0, |t, &v| fadd_ordered(t, v));
    }
    s
}

/// `s = 0; for (i) s += x[i]*y[i];` -- the in-order dot product of a plain
/// C loop, each step contracted like R's build (`rfma`).
#[pyo3::pyfunction]
pub fn rfma_dot(
    x: numpy::PyReadonlyArray1<'_, f64>,
    y: numpy::PyReadonlyArray1<'_, f64>,
) -> pyo3::PyResult<f64> {
    let (x, y) = (x.as_array(), y.as_array());
    if x.len() != y.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "rfma_dot: length mismatch",
        ));
    }
    let mut s = 0.0;
    for i in 0..x.len() {
        s = rfma(x[i], y[i], s);
    }
    Ok(s)
}
