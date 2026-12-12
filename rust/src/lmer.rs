//! lme4's profiled deviance of a linear mixed model, `lmer_dev`
//! (`external.cpp`), over the state its `merPredD` (`predModule.cpp`) and
//! `lmerResp` (`respModule.cpp`) objects keep between calls. Every product,
//! reduction and solve is the one lme4's compiled code performs, in its order
//! and with its roundings, so the deviance at a given `theta` is lme4's to the
//! last bit and the optimizer walks lme4's path.
//!
//! lme4 builds Eigen with `-DEIGEN_DONT_VECTORIZE` (`src/Makevars`), and that
//! settles the arithmetic of the dense kernels below:
//!
//! * there are no packet types, so `EIGEN_ARCH_DEFAULT_NUMBER_OF_REGISTERS` is
//!   the default 8 (`arch/Default/Settings.h`) and the GEBP register block is
//!   `mr = 1` by `nr = 4`; the cache sizes are the non-x86 defaults,
//!   16K/512K/512K, because `queryCacheSizes` has no CPUID off x86;
//! * `EIGEN_HAS_SINGLE_INSTRUCTION_MADD` is undefined, so GEBP's `madd` and the
//!   generic `pmadd` are a multiply and an add, two roundings;
//! * a one-statement `x += a*b` — lme4's own loops, Eigen's sparse-times-dense
//!   products, the row-major GEMV's last step — is contracted by clang into
//!   one fused multiply-add on arm64 and rounded twice on x86-64, which is
//!   [`rfma`]'s split.
//!
//! The factor is CHOLMOD's, as lme4 drives it: analyzed once on the formed
//! `LamtUt LamtUt'` (`stype` -1, `predModule.cpp:65`) and factorized from
//! `LamtUt` itself with `beta = 1` (`stype` 0, `:158`).
//!
//! `V`, `Ut`, `VtV`, and the residuals and `Vtr` at `linPred(0)`, depend on
//! the weights alone, which an LMM never changes: lme4 recomputes them on every
//! call, and they are computed once here, the same values bit for bit. The
//! residuals at `linPred(0)` are recomputed whenever `delb` or `delu` holds a
//! non-finite value, the one case where `0 * delb` is not zero.

use std::borrow::Cow;
use std::ops::Range;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::nmath::util::rfma;
use crate::sparse::py::{CholFactor, UnsymCache};
use crate::sparse::solve::{ReachSolve, Sys};
use crate::sparse::super_solve::{super_solve, SuperSolveWork};
use crate::sparse::symbolic::{transpose_pattern, Sparse};

/* Eigen 3.4's GEBP blocking for `double` in a scalar build. */
const L1: usize = 16 * 1024;
const L2: usize = 512 * 1024;
const L3: usize = 512 * 1024;
const MR: usize = 1;
const NR: usize = 4;
/* `tribb_kernel`'s `BlockSize`: lcm(max(mr, nr), min(mr, nr)) */
const TRI_BLOCK: usize = 4;
/* `EIGEN_TUNE_TRIANGULAR_PANEL_WIDTH` */
const PANEL: usize = 8;

/// `evaluateProductBlockingSizesHeuristic` with one thread: `(kc, mc)` for a
/// product of depth `k` into an `m`-by-`n` result. `nc` only ever changes a
/// local copy here (`gemm_blocking_space` with no L3 blocking). Products use
/// `kc_factor = 1`, triangular solves 4.
#[allow(clippy::modulo_one, clippy::manual_is_multiple_of)]
fn blocking_sizes(k: usize, m: usize, n: usize, kc_factor: usize) -> (usize, usize) {
    if k.max(m).max(n) < 48 {
        return (k, m);
    }
    let k_peeling = 8usize;
    let k_div = kc_factor * (MR * 8 + NR * 8);
    let k_sub = MR * NR * 8;
    let max_kc = (((L1 - k_sub) / k_div) & !(k_peeling - 1)).max(1);
    let old_k = k;
    let mut k = k;
    if k > max_kc {
        k = if k % max_kc == 0 {
            max_kc
        } else {
            max_kc - k_peeling * ((max_kc - 1 - (k % max_kc)) / (k_peeling * (k / max_kc + 1)))
        };
    }
    let actual_l2 = 1572864usize;
    let lhs_bytes = (m * k * 8) as i64;
    let remaining_l1 = L1 as i64 - k_sub as i64 - lhs_bytes;
    let max_nc = if remaining_l1 >= (NR * 8 * k) as i64 {
        remaining_l1 as usize / (k * 8)
    } else {
        (3 * actual_l2) / (2 * 2 * max_kc * 8)
    };
    let nc = (actual_l2 / (2 * k * 8)).min(max_nc) & !(NR - 1);
    if n > nc || old_k != k {
        return (k, m);
    }
    let problem_size = k * n * 8;
    let mut actual_lm = actual_l2;
    let mut max_mc = m;
    if problem_size <= 1024 {
        actual_lm = L1;
    } else if L3 != 0 && problem_size <= 32768 {
        actual_lm = L2;
        max_mc = max_mc.min(576);
    }
    let mut mc = (actual_lm / (3 * k * 8)).min(max_mc);
    if mc > MR {
        mc -= mc % MR;
    } else if mc == 0 {
        return (k, m);
    }
    let m = if m % mc == 0 {
        mc
    } else {
        mc - MR * ((mc - (m % mc)) / (MR * (m / mc + 1)))
    };
    (k, m)
}

/// One output of `gebp_kernel`'s `lhs_process_one_packet` over a depth panel.
/// A column in a full panel of four accumulates even `k` in one register and
/// odd `k` in another over the 8-peeled depth, adds them, then takes the tail;
/// any other column accumulates in one register.
#[inline]
fn gebp_acc(a: &[f64], b: &[f64], split: bool) -> f64 {
    let n = a.len();
    if split {
        let pk = n & !7;
        let (mut c, mut d) = (0.0f64, 0.0f64);
        let mut k = 0;
        while k < pk {
            c += a[k] * b[k];
            d += a[k + 1] * b[k + 1];
            k += 2;
        }
        c += d;
        for k in pk..n {
            c += a[k] * b[k];
        }
        c
    } else {
        let mut c = 0.0f64;
        for k in 0..n {
            c += a[k] * b[k];
        }
        c
    }
}

/// [`gebp_acc`] for `R` outputs against the same column `b`, each in its
/// own registers and formed exactly as `gebp_acc` forms it; side by side the
/// `R` sums run as independent chains.
#[inline(always)]
fn gebp_acc_n<const R: usize>(a: [&[f64]; R], b: &[f64], split: bool) -> [f64; R] {
    let n = b.len();
    let a = a.map(|r| &r[..n]);
    let mut c = [0.0f64; R];
    if split {
        let pk = n & !7;
        let mut d = [0.0f64; R];
        let mut k = 0;
        while k < pk {
            for r in 0..R {
                c[r] += a[r][k] * b[k];
                d[r] += a[r][k + 1] * b[k + 1];
            }
            k += 2;
        }
        for r in 0..R {
            c[r] += d[r];
        }
        for k in pk..n {
            for r in 0..R {
                c[r] += a[r][k] * b[k];
            }
        }
    } else {
        for k in 0..n {
            for r in 0..R {
                c[r] += a[r][k] * b[k];
            }
        }
    }
    c
}

/// [`gebp_acc`] of each of `rows` (the column-major `a`'s columns over
/// `k2..k2 + akc`) against `b`, four at a time, handing each to `emit` with
/// its row.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn gebp_acc_rows(
    a: &[f64],
    lda: usize,
    k2: usize,
    akc: usize,
    rows: Range<usize>,
    b: &[f64],
    split: bool,
    mut emit: impl FnMut(usize, f64),
) {
    let col = |i: usize| &a[i * lda + k2..i * lda + k2 + akc];
    let mut i = rows.start;
    while rows.end - i >= 4 {
        let v = gebp_acc_n::<4>([col(i), col(i + 1), col(i + 2), col(i + 3)], b, split);
        for (r, x) in v.into_iter().enumerate() {
            emit(i + r, x);
        }
        i += 4;
    }
    match rows.end - i {
        3 => {
            let v = gebp_acc_n::<3>([col(i), col(i + 1), col(i + 2)], b, split);
            for (r, x) in v.into_iter().enumerate() {
                emit(i + r, x);
            }
        }
        2 => {
            let v = gebp_acc_n::<2>([col(i), col(i + 1)], b, split);
            for (r, x) in v.into_iter().enumerate() {
                emit(i + r, x);
            }
        }
        1 => emit(i, gebp_acc(col(i), b, split)),
        _ => {}
    }
}

/// `gebp_kernel` on rows `rows` by columns `cols` of the column-major result
/// `out` (leading dimension `ldo`), both operands columns `k2..k2+akc` of the
/// column-major `a`: `out = acc * alpha + out`, `traits.acc`'s `pmadd`.
#[allow(clippy::too_many_arguments)]
fn gebp(
    out: &mut [f64],
    ldo: usize,
    a: &[f64],
    lda: usize,
    k2: usize,
    akc: usize,
    rows: Range<usize>,
    cols: Range<usize>,
    alpha: f64,
) {
    let packet_cols4 = (cols.len() / 4) * 4;
    for (jj, j) in cols.enumerate() {
        let b = &a[j * lda + k2..j * lda + k2 + akc];
        gebp_acc_rows(
            a,
            lda,
            k2,
            akc,
            rows.clone(),
            b,
            jj < packet_cols4,
            |i, acc| {
                out[i + j * ldo] = acc * alpha + out[i + j * ldo];
            },
        );
    }
}

/// `out.selfadjointView<Upper>().rankUpdate(A.adjoint(), alpha)` for the
/// column-major `depth`-by-`size` `a`: `general_matrix_matrix_triangular_
/// product<..., Upper>` with `selfadjoint_product_selector`'s blocking, the
/// diagonal blocks through `tribb_kernel`'s zeroed buffer. Only the upper
/// triangle of `out` is touched.
pub(crate) fn rank_update_upper(
    out: &mut [f64],
    size: usize,
    a: &[f64],
    lda: usize,
    depth: usize,
    alpha: f64,
) {
    if size == 0 || depth == 0 {
        return;
    }
    let (kc, mc0) = blocking_sizes(depth, size, size, 1);
    let mut mc = mc0.min(size);
    if mc > NR {
        mc = (mc / NR) * NR;
    }
    let mut k2 = 0;
    while k2 < depth {
        let akc = (k2 + kc).min(depth) - k2;
        let mut i2 = 0;
        while i2 < size {
            let amc = (i2 + mc).min(size) - i2;
            let mut j = 0;
            while j < amc {
                let bs = TRI_BLOCK.min(amc - j);
                let (c0, c1) = (i2 + j, i2 + j + bs);
                gebp(out, size, a, lda, k2, akc, i2..c0, c0..c1, alpha);
                let mut buf = [0.0f64; TRI_BLOCK * TRI_BLOCK];
                let packet_cols4 = (bs / 4) * 4;
                for jj in 0..bs {
                    let b = &a[(c0 + jj) * lda + k2..(c0 + jj) * lda + k2 + akc];
                    let split = jj < packet_cols4;
                    gebp_acc_rows(a, lda, k2, akc, c0..c0 + jj + 1, b, split, |i, acc| {
                        buf[(i - c0) + jj * TRI_BLOCK] = acc * alpha + 0.0;
                    });
                }
                for j1 in 0..bs {
                    for i1 in 0..=j1 {
                        let at = (c0 + i1) + (c0 + j1) * size;
                        out[at] += buf[i1 + j1 * TRI_BLOCK];
                    }
                }
                j += TRI_BLOCK;
            }
            let j2 = i2 + amc;
            gebp(out, size, a, lda, k2, akc, i2..i2 + amc, j2..size, alpha);
            i2 += mc;
        }
        k2 += kc;
    }
}

/// `out.selfadjointView<Lower>().rankUpdate(A, alpha)` for the `size`-by-
/// `size` column-major `out` (leading dimension `ldo`), with `A` given by
/// rows: row `i` of `A` is `a[i * lda..][..depth]`.
/// `general_matrix_matrix_triangular_product<..., Lower>`: per row block the
/// columns left of it through `gebp`, then `tribb_kernel` per strip of four
/// columns, the diagonal through its zeroed buffer and the rows below the
/// strip through `gebp`. Only the lower triangle of `out` is touched.
#[allow(clippy::too_many_arguments)]
fn rank_update_lower(
    out: &mut [f64],
    ldo: usize,
    size: usize,
    a: &[f64],
    lda: usize,
    depth: usize,
    alpha: f64,
) {
    if size == 0 || depth == 0 {
        return;
    }
    let (kc, mc0) = blocking_sizes(depth, size, size, 1);
    let mut mc = mc0.min(size);
    if mc > NR {
        mc = (mc / NR) * NR;
    }
    let mut k2 = 0;
    while k2 < depth {
        let akc = (k2 + kc).min(depth) - k2;
        let mut i2 = 0;
        while i2 < size {
            let amc = (i2 + mc).min(size) - i2;
            gebp(out, ldo, a, lda, k2, akc, i2..i2 + amc, 0..i2, alpha);
            let mut j = 0;
            while j < amc {
                let bs = TRI_BLOCK.min(amc - j);
                let (c0, c1) = (i2 + j, i2 + j + bs);
                let mut buf = [0.0f64; TRI_BLOCK * TRI_BLOCK];
                let packet_cols4 = (bs / 4) * 4;
                for jj in 0..bs {
                    let b = &a[(c0 + jj) * lda + k2..(c0 + jj) * lda + k2 + akc];
                    let split = jj < packet_cols4;
                    gebp_acc_rows(a, lda, k2, akc, c0 + jj..c0 + bs, b, split, |i, acc| {
                        buf[(i - c0) + jj * TRI_BLOCK] = acc * alpha + 0.0;
                    });
                }
                for j1 in 0..bs {
                    for i1 in j1..bs {
                        let at = (c0 + i1) + (c0 + j1) * ldo;
                        out[at] += buf[i1 + j1 * TRI_BLOCK];
                    }
                }
                gebp(out, ldo, a, lda, k2, akc, c1..i2 + amc, c0..c1, alpha);
                j += TRI_BLOCK;
            }
            i2 += mc;
        }
        k2 += kc;
    }
}

/// One output of `gebp_kernel` in a triangular solve: `tri` row `r` over
/// columns `k0..k0 + depth` against the same rows of `other`'s column `j`,
/// subtracted (`alpha = -1`).
#[allow(clippy::too_many_arguments)]
#[inline]
fn trsm_gebp(
    other: &mut [f64],
    p: usize,
    l: &[f64],
    r: usize,
    k0: usize,
    depth: usize,
    j: usize,
    split: bool,
) {
    let acc = gebp_acc(
        &l[r * p + k0..r * p + k0 + depth],
        &other[k0 + j * p..k0 + j * p + depth],
        split,
    );
    other[r + j * p] -= acc;
}

/// `merPredD::unsc()`: `tcrossprod(RXi)` with `RXi = RX.matrixU().solve(I)`
/// for the `LLT` factor `rx` (lower triangle, column-major `p`-by-`p`): the
/// unscaled covariance of the fixed effects, the lower triangle from Eigen's
/// `rankUpdate` mirrored to the upper, column-major.
pub(crate) fn unsc(rx: &[f64], p: usize) -> Vec<f64> {
    let rxi = trsm_upper_inverse(rx, p);
    let mut rows = vec![0.0f64; p * p];
    for i in 0..p {
        for k in 0..p {
            rows[k + i * p] = rxi[i + k * p];
        }
    }
    let mut out = vec![0.0f64; p * p];
    rank_update_lower(&mut out, p, p, &rows, p, p, 1.0);
    for j in 0..p {
        for i in 0..j {
            out[i + j * p] = out[j + i * p];
        }
    }
    out
}

/// `RX.matrixU().solve(MatrixXd::Identity(p, p))` for the `LLT` factor `L`
/// (column-major, lower triangle): `triangular_solve_matrix<double, Index,
/// OnTheLeft, Upper, false, RowMajor, ColMajor, 1>` on the identity, so
/// `tri(i, j) = L(j, i) = l[i * p + j]`. Row panels of four from the bottom:
/// inside a panel each row is `(other - sum l * other) * (1 / u_ii)` with a
/// contracted dot, then `gebp` subtracts the panel from the rows above; past
/// a `kc` block, the rows above the block get it through `gebp` too.
fn trsm_upper_inverse(l: &[f64], p: usize) -> Vec<f64> {
    let mut other = vec![0.0f64; p * p];
    for i in 0..p {
        other[i + i * p] = 1.0;
    }
    if p == 0 {
        return other;
    }
    let (size, cols) = (p, p);
    let (kc, mc0) = blocking_sizes(size, p, p, 4);
    let mc = mc0.min(size);
    let subcols = (((L2 / (4 * 8 * p.max(size))) / NR) * NR).max(NR);
    let small = MR.max(NR);
    let mut k2 = size;
    while k2 > 0 {
        let akc = k2.min(kc);
        let mut j2 = 0;
        while j2 < cols {
            let acols = (cols - j2).min(subcols);
            let packet_cols4 = (acols / 4) * 4;
            let mut k1 = 0;
            while k1 < akc {
                let pw = (akc - k1).min(small);
                for k in 0..pw {
                    let i = k2 - k1 - k - 1;
                    let s = i + 1;
                    let a = 1.0 / l[i * p + i];
                    for j in j2..j2 + acols {
                        let mut b = 0.0f64;
                        for i3 in 0..k {
                            b = rfma(l[i * p + s + i3], other[s + i3 + j * p], b);
                        }
                        other[i + j * p] = (other[i + j * p] - b) * a;
                    }
                }
                let length_target = akc - k1 - pw;
                let start_block = k2 - k1 - pw;
                if length_target > 0 {
                    let start_target = k2 - akc;
                    for (jj, j) in (j2..j2 + acols).enumerate() {
                        for r in start_target..start_target + length_target {
                            trsm_gebp(&mut other, p, l, r, start_block, pw, j, jj < packet_cols4);
                        }
                    }
                }
                k1 += small;
            }
            j2 += subcols;
        }
        if k2 > kc {
            let end = k2 - kc;
            let packet_cols4 = (cols / 4) * 4;
            let mut i2 = 0;
            while i2 < end {
                let amc = mc.min(end - i2);
                for j in 0..cols {
                    for r in i2..i2 + amc {
                        trsm_gebp(&mut other, p, l, r, k2 - akc, akc, j, j < packet_cols4);
                    }
                }
                i2 += mc;
            }
        }
        k2 -= akc;
    }
    other
}

/// `general_matrix_vector_product<..., ColMajor, ...>::run` with scalar
/// packets: per block of columns, `res[i] = (sum_j A(i,j) x[j]) * alpha +
/// res[i]`, the sum a multiply and an add per term from zero. The block's
/// sums are kept for all rows at once and swept a column at a time, which
/// gives every row the same terms in the same order as summing it alone.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_col(
    rows: usize,
    cols: usize,
    a: &[f64],
    lda: usize,
    x: &[f64],
    res: &mut [f64],
    alpha: f64,
) {
    if cols == 0 {
        return;
    }
    let rows = rows.min(res.len());
    let block_cols = if cols < 128 {
        cols
    } else if lda * 8 < 32000 {
        16
    } else {
        4
    };
    let mut acc = vec![0.0f64; rows];
    let mut j2 = 0;
    while j2 < cols {
        let jend = (j2 + block_cols).min(cols);
        acc.iter_mut().for_each(|c| *c = 0.0);
        for (j, &xj) in x.iter().enumerate().take(jend).skip(j2) {
            for (c, &v) in acc.iter_mut().zip(&a[j * lda..j * lda + rows]) {
                *c += v * xj;
            }
        }
        for (r, &c) in res.iter_mut().zip(&acc) {
            *r = c * alpha + *r;
        }
        j2 += block_cols;
    }
}

/// `M.adjoint() * x` through `general_matrix_vector_product<..., RowMajor,
/// ...>::run` for the column-major `rows`-by-`cols` `m`: output `c` is
/// column `c`'s sum of `M(i,c) x[i]`, a multiply and an add per term from
/// zero, and `res[c] += alpha*cc0` is one fused statement.
pub(crate) fn gemv_row_t(
    rows: usize,
    cols: usize,
    m: &[f64],
    ldm: usize,
    x: &[f64],
    res: &mut [f64],
    alpha: f64,
) {
    let cols = cols.min(res.len());
    let len = rows.min(x.len());
    let mut c = 0;
    while cols - c >= 4 {
        let s = column_dots::<4>(m, ldm, c, len, x);
        for (r, v) in res[c..c + 4].iter_mut().zip(s) {
            *r = rfma(alpha, v, *r);
        }
        c += 4;
    }
    let rest = &mut res[c..cols];
    match rest.len() {
        3 => {
            for (r, v) in rest.iter_mut().zip(column_dots::<3>(m, ldm, c, len, x)) {
                *r = rfma(alpha, v, *r);
            }
        }
        2 => {
            for (r, v) in rest.iter_mut().zip(column_dots::<2>(m, ldm, c, len, x)) {
                *r = rfma(alpha, v, *r);
            }
        }
        1 => {
            for (r, v) in rest.iter_mut().zip(column_dots::<1>(m, ldm, c, len, x)) {
                *r = rfma(alpha, v, *r);
            }
        }
        _ => {}
    }
}

/// [`gemv_row_t`]'s sums for columns `c0..c0 + R`, each from zero over
/// `i` in order, side by side as independent chains.
#[inline(always)]
fn column_dots<const R: usize>(
    m: &[f64],
    ldm: usize,
    c0: usize,
    len: usize,
    x: &[f64],
) -> [f64; R] {
    let col: [&[f64]; R] = core::array::from_fn(|r| &m[(c0 + r) * ldm..(c0 + r) * ldm + len]);
    let mut s = [0.0f64; R];
    for (i, &xi) in x[..len].iter().enumerate() {
        for r in 0..R {
            s[r] += col[r][i] * xi;
        }
    }
    s
}

/// `llt_inplace<double, Lower>::unblocked` on the `n`-by-`n` block that
/// starts at `m[0]`, column-major with leading dimension `ld`, its lower
/// triangle holding the matrix. `Err(k)` names the column whose pivot is not
/// positive.
fn llt_unblocked(m: &mut [f64], ld: usize, n: usize) -> Result<(), usize> {
    let mut a10 = vec![0.0f64; n];
    for k in 0..n {
        let rs = n - k - 1;
        let mut x = m[k + k * ld];
        if k > 0 {
            /* A10.squaredNorm(): row k, columns 0..k */
            let mut s = m[k] * m[k];
            for t in 1..k {
                let v = m[k + t * ld];
                s += v * v;
            }
            x -= s;
        }
        if x <= 0.0 {
            return Err(k);
        }
        x = x.sqrt();
        m[k + k * ld] = x;
        if k > 0 && rs > 0 {
            /* A21.noalias() -= A20 * A10.adjoint() */
            for (t, v) in a10.iter_mut().enumerate().take(k) {
                *v = m[k + t * ld];
            }
            if rs == 1 {
                /* GemvProduct's scaleAndAddTo falls back to the inner
                product for one row: dst += alpha * dot, contracted */
                let mut s = m[k + 1] * a10[0];
                for (t, v) in a10.iter().enumerate().take(k).skip(1) {
                    s += m[k + 1 + t * ld] * v;
                }
                let at = k + 1 + k * ld;
                m[at] = rfma(-1.0, s, m[at]);
            } else {
                let (left, right) = m.split_at_mut(k * ld);
                gemv_col(
                    rs,
                    k,
                    &left[k + 1..],
                    ld,
                    &a10[..k],
                    &mut right[k + 1..n],
                    -1.0,
                );
            }
        }
        for i in k + 1..n {
            m[i + k * ld] /= x;
        }
    }
    Ok(())
}

/// `tri.triangularView<Upper>().solveInPlace<OnTheRight>(other)` for the
/// `rows`-by-`size` column-major `other` (leading dimension `ldo`) and the
/// upper `tri(r, c) = t[c + r * size]`, the transpose of a column-major lower
/// factor: `triangular_solve_matrix<double, Index, OnTheRight, Upper, false,
/// RowMajor, ColMajor, 1>`. Column panels of four from the left: `gebp`
/// subtracts the panels already solved in the `kc` block, then each column is
/// `(other - a * b) * (1 / tri(j, j))` with contracted updates; past the
/// block, `gebp` subtracts it from the columns to its right.
fn trsm_right_upper(other: &mut [f64], ldo: usize, rows: usize, t: &[f64], size: usize) {
    if size == 0 || rows == 0 {
        return;
    }
    let tri = |r: usize, c: usize| t[c + r * size];
    let (kc, mc0) = blocking_sizes(size, rows, size, 4);
    let mc = mc0.min(rows);
    let small = MR.max(NR);
    let mut xrow = vec![0.0f64; size];
    let mut tcol = vec![0.0f64; size];
    let mut k2 = 0;
    while k2 < size {
        let akc = (size - k2).min(kc);
        let start_panel = k2 + akc;
        let rs = size - k2 - akc;
        let mut i2 = 0;
        while i2 < rows {
            let amc = mc.min(rows - i2);
            let mut j2 = 0;
            while j2 < akc {
                let pw = (akc - j2).min(small);
                let abs_j2 = k2 + j2;
                if j2 > 0 {
                    let pc4 = (pw / 4) * 4;
                    for jj in 0..pw {
                        let c = abs_j2 + jj;
                        for (d, v) in tcol.iter_mut().enumerate().take(j2) {
                            *v = tri(k2 + d, c);
                        }
                        for i in i2..i2 + amc {
                            for (d, v) in xrow.iter_mut().enumerate().take(j2) {
                                *v = other[i + (k2 + d) * ldo];
                            }
                            let acc = gebp_acc(&xrow[..j2], &tcol[..j2], jj < pc4);
                            other[i + c * ldo] -= acc;
                        }
                    }
                }
                for k in 0..pw {
                    let j = abs_j2 + k;
                    for k3 in 0..k {
                        let b = tri(abs_j2 + k3, j);
                        let a = (abs_j2 + k3) * ldo;
                        for i in i2..i2 + amc {
                            other[i + j * ldo] = rfma(-other[i + a], b, other[i + j * ldo]);
                        }
                    }
                    let inv = 1.0 / tri(j, j);
                    for i in i2..i2 + amc {
                        other[i + j * ldo] *= inv;
                    }
                }
                j2 += small;
            }
            if rs > 0 {
                let pc4 = (rs / 4) * 4;
                for jj in 0..rs {
                    let c = start_panel + jj;
                    for (d, v) in tcol.iter_mut().enumerate().take(akc) {
                        *v = tri(k2 + d, c);
                    }
                    for i in i2..i2 + amc {
                        for (d, v) in xrow.iter_mut().enumerate().take(akc) {
                            *v = other[i + (k2 + d) * ldo];
                        }
                        let acc = gebp_acc(&xrow[..akc], &tcol[..akc], jj < pc4);
                        other[i + c * ldo] -= acc;
                    }
                }
            }
            i2 += mc;
        }
        k2 += kc;
    }
}

/// `llt_inplace<double, Lower>::blocked` on the column-major `size`-by-`size`
/// `m`: below 32 the unblocked factorization; otherwise per block of
/// `size / 8` rounded down to a multiple of 16 (between 8 and 128) the
/// diagonal block unblocked, `A21` through the right triangular solve against
/// `A11'`, and `A22` downdated by `A21 A21'`.
pub(crate) fn llt_blocked(m: &mut [f64], size: usize) -> Result<(), usize> {
    if size < 32 {
        return llt_unblocked(m, size, size);
    }
    let block_size = ((size / 8 / 16) * 16).clamp(8, 128);
    let mut k = 0;
    while k < size {
        let bs = block_size.min(size - k);
        let rs = size - k - bs;
        llt_unblocked(&mut m[k + k * size..], size, bs).map_err(|r| k + r)?;
        if rs > 0 {
            let mut t = vec![0.0f64; bs * bs];
            for c in 0..bs {
                for r in c..bs {
                    t[r + c * bs] = m[(k + r) + (k + c) * size];
                }
            }
            let a21 = (k + bs) + k * size;
            trsm_right_upper(&mut m[a21..], size, rs, &t, bs);
            let mut rows = vec![0.0f64; rs * bs];
            for i in 0..rs {
                for c in 0..bs {
                    rows[i * bs + c] = m[a21 + i + c * size];
                }
            }
            let a22 = (k + bs) + (k + bs) * size;
            rank_update_lower(&mut m[a22..], size, rs, &rows, bs, bs, -1.0);
        }
        k += block_size;
    }
    Ok(())
}

/// `triangular_solve_vector<OnTheLeft, Lower, ColMajor>`, `matrixL().solve`:
/// panels of eight, the rest of each panel's columns by GEMV with `alpha` -1.
pub(crate) fn trsv_lower(l: &[f64], size: usize, r: &mut [f64]) {
    let mut pi = 0;
    while pi < size {
        let apw = PANEL.min(size - pi);
        for k in 0..apw {
            let i = pi + k;
            if r[i] != 0.0 {
                r[i] /= l[i + i * size];
                let ri = r[i];
                for t in i + 1..pi + apw {
                    r[t] -= ri * l[t + i * size];
                }
            }
        }
        let end = pi + apw;
        if size > end {
            let (head, tail) = r.split_at_mut(end);
            gemv_col(
                size - end,
                apw,
                &l[end + pi * size..],
                size,
                &head[pi..end],
                tail,
                -1.0,
            );
        }
        pi += PANEL;
    }
}

/// `triangular_solve_vector<OnTheLeft, Upper, RowMajor>` on `L'`,
/// `matrixU().solveInPlace`: panels of eight from the bottom, the rows above
/// the solved tail by row-major GEMV with `alpha` -1.
pub(crate) fn trsv_upper_of_lower(l: &[f64], size: usize, r: &mut [f64]) {
    let mut pi = size;
    while pi > 0 {
        let apw = PANEL.min(pi);
        if size > pi {
            let start = pi - apw;
            let (head, tail) = r.split_at_mut(pi);
            gemv_row_t(
                size - pi,
                apw,
                &l[pi + start * size..],
                size,
                tail,
                &mut head[start..],
                -1.0,
            );
        }
        for k in 0..apw {
            let i = pi - k - 1;
            let s0 = i + 1;
            if k > 0 {
                let mut s = l[s0 + i * size] * r[s0];
                for t in 1..k {
                    s += l[s0 + t + i * size] * r[s0 + t];
                }
                r[i] -= s;
            }
            if r[i] != 0.0 {
                r[i] /= l[i + i * size];
            }
        }
        pi -= apw;
    }
}

/// `squaredNorm()`: the first square, then each square added in order.
pub(crate) fn sum_sq(v: &[f64]) -> f64 {
    match v.split_first() {
        None => 0.0,
        Some((&first, rest)) => {
            let mut s = first * first;
            for &x in rest {
                s += x * x;
            }
            s
        }
    }
}

/// `merPredD::updateLamtUt`: `LamtUt[i, j] += Lambdat[i, k] * Ut[k, j]`
/// fused, walking `LamtUt`'s column forward from its start for every entry of
/// `Ut`'s column; `LamtUt` has `lu_p.len() - 1` columns.
#[allow(clippy::too_many_arguments)]
/// `LamtUt`'s pattern by rows: for row `i`, the columns of its entries in
/// ascending order and each entry's index into `LamtUt`'s values.
pub(crate) struct LamtUtRows {
    rp: Vec<i64>,
    rj: Vec<i64>,
    src: Vec<usize>,
}

impl LamtUtRows {
    pub(crate) fn new(q: usize, n: usize, lu_p: &[i64], lu_i: &[i64]) -> Self {
        let (rp, rj, src) = transpose_pattern(q, n, lu_p, lu_i, None);
        LamtUtRows { rp, rj, src }
    }
}

/// Columns `c0..c0 + W` of `LamtUt * V` into `out` (`q`-by-`p`,
/// column-major), each element summed in a register over its row's entries.
fn rows_times<const W: usize>(
    rows: &LamtUtRows,
    q: usize,
    n: usize,
    c0: usize,
    lu_x: &[f64],
    v: &[f64],
    out: &mut [f64],
) {
    for i in 0..q {
        let mut acc = [0.0f64; W];
        for t in rows.rp[i] as usize..rows.rp[i + 1] as usize {
            let x = lu_x[rows.src[t]];
            let j = rows.rj[t] as usize;
            for (c, a) in acc.iter_mut().enumerate() {
                *a = rfma(x, 1.0 * v[j + (c0 + c) * n], *a);
            }
        }
        for (c, a) in acc.iter().enumerate() {
            out[i + (c0 + c) * q] = *a;
        }
    }
}

/// `LamtUt * V` (`q`-by-`p`, column-major) as Eigen's
/// `sparse_time_dense_product_impl` forms `d_RZX`, and with `p = 1` as it
/// forms `d_Utr`: each element accumulates `LamtUt(i, j) * V(j, c)` from
/// zero over `j` in ascending order, one fused multiply-add each. Summing
/// each element in a register by rows keeps that order; Eigen's column
/// sweep instead updates the same row of the result for consecutive `j`, a
/// chain through memory.
pub(crate) fn lamtut_times_dense(
    rows: &LamtUtRows,
    q: usize,
    n: usize,
    p: usize,
    lu_x: &[f64],
    v: &[f64],
) -> Vec<f64> {
    let mut out = vec![0.0f64; q * p];
    let mut c0 = 0;
    while p - c0 >= 4 {
        rows_times::<4>(rows, q, n, c0, lu_x, v, &mut out);
        c0 += 4;
    }
    match p - c0 {
        3 => rows_times::<3>(rows, q, n, c0, lu_x, v, &mut out),
        2 => rows_times::<2>(rows, q, n, c0, lu_x, v, &mut out),
        1 => rows_times::<1>(rows, q, n, c0, lu_x, v, &mut out),
        _ => {}
    }
    out
}

/// `updateLamtUt`'s placement: for each product `Lambdat(i, k) * Ut(k, j)`
/// in the order it adds them (`j`, then `Ut`'s entries in column `j`, then
/// `Lambdat`'s in column `k`), the index of the entry `(i, j)` of `LamtUt`,
/// found by the same merge of row indices. The patterns are fixed for a fit,
/// so this runs once.
pub(crate) fn lamtut_targets(
    lu_p: &[i64],
    lu_i: &[i64],
    zt_p: &[i64],
    zt_i: &[i64],
    lt_p: &[i64],
    lt_i: &[i64],
) -> Result<Vec<usize>, String> {
    let mut targets = Vec::new();
    for j in 0..lu_p.len().saturating_sub(1) {
        let (lo, hi) = (lu_p[j] as usize, lu_p[j + 1] as usize);
        for &k in &zt_i[zt_p[j] as usize..zt_p[j + 1] as usize] {
            let k = k as usize;
            let mut prd = lo;
            for &i in &lt_i[lt_p[k] as usize..lt_p[k + 1] as usize] {
                while prd < hi && lu_i[prd] != i {
                    prd += 1;
                }
                if prd == hi {
                    return Err("logic error in updateLamtUt".into());
                }
                targets.push(prd);
            }
        }
    }
    Ok(targets)
}

/// `updateLamtUt`: `LamtUt = Lambdat * Ut` on the fixed pattern, each
/// product added to its entry with one fused multiply-add in
/// [`lamtut_targets`]' order.
pub(crate) fn fill_lamtut(
    lu_x: &mut [f64],
    targets: &[usize],
    zt_i: &[i64],
    ut_x: &[f64],
    lt_p: &[i64],
    lt_x: &[f64],
) {
    lu_x.iter_mut().for_each(|v| *v = 0.0);
    let mut m = 0;
    for (&k, &y) in zt_i.iter().zip(ut_x) {
        let k = k as usize;
        for &l in &lt_x[lt_p[k] as usize..lt_p[k + 1] as usize] {
            let prd = targets[m];
            m += 1;
            lu_x[prd] = rfma(l, y, lu_x[prd]);
        }
    }
}

/// The state of one LMM's `merPredD` and `lmerResp`, and `lmer_dev` on it.
#[pyclass(module = "hea._rs")]
pub struct LmerDev {
    n: usize,
    p: usize,
    q: usize,
    reml: usize,
    x: Vec<f64>,
    y: Vec<f64>,
    offset: Vec<f64>,
    sqrtrwt: Vec<f64>,
    ldw: f64,
    zt_p: Vec<i64>,
    zt_i: Vec<i64>,
    zt_x: Vec<f64>,
    ut_x: Vec<f64>,
    lt_p: Vec<i64>,
    lt_i: Vec<i64>,
    lind: Vec<usize>,
    lt_x: Vec<f64>,
    lu_p: Vec<i64>,
    lu_i: Vec<i64>,
    lu_x: Vec<f64>,
    v: Vec<f64>,
    vtv: Vec<f64>,
    wtres0: Vec<f64>,
    vtr0: Vec<f64>,
    rzx: Vec<f64>,
    rx: Vec<f64>,
    utr: Vec<f64>,
    delu: Vec<f64>,
    delb: Vec<f64>,
    mu: Vec<f64>,
    wtres: Vec<f64>,
    ldl2: f64,
    ldrx2: f64,
    wrss: f64,
    sqrl: f64,
    factor: Py<CholFactor>,
    /// What each factorization of `LamtUt` reuses from the first.
    tcache: UnsymCache,
    /// `LamtUt`'s pattern by rows.
    rows: LamtUtRows,
    /// Where each product of `updateLamtUt` lands in `LamtUt`.
    targets: Vec<usize>,
}

impl LmerDev {
    /// `merPredD::linPred(f)` at `beta0 = u0 = 0`, then `lmResp::updateMu`:
    /// `mu`, `wtres` and `wrss` (the last returned).
    fn lin_pred_mu(&self, f: f64, mu: &mut [f64], wtres: &mut [f64]) -> f64 {
        let (n, p, q) = (self.n, self.p, self.q);
        let beta: Vec<f64> = self.delb.iter().map(|&d| 0.0 + f * d).collect();
        let u: Vec<f64> = self.delu.iter().map(|&d| 0.0 + f * d).collect();
        let mut xb = vec![0.0f64; n];
        gemv_col(n, p, &self.x, n, &beta, &mut xb, 1.0);
        /* b(f) = Lambdat.adjoint() * u(f): one row of the adjoint per column */
        let mut b = vec![0.0f64; q];
        for (j, bj) in b.iter_mut().enumerate() {
            let mut tmp = 0.0f64;
            for k in self.lt_p[j] as usize..self.lt_p[j + 1] as usize {
                tmp = rfma(self.lt_x[k], u[self.lt_i[k] as usize], tmp);
            }
            *bj = rfma(1.0, tmp, *bj);
        }
        for j in 0..n {
            let mut tmp = 0.0f64;
            for k in self.zt_p[j] as usize..self.zt_p[j + 1] as usize {
                tmp = rfma(self.zt_x[k], b[self.zt_i[k] as usize], tmp);
            }
            let zb = rfma(1.0, tmp, 0.0);
            mu[j] = self.offset[j] + (xb[j] + zb);
            wtres[j] = self.sqrtrwt[j] * (self.y[j] - mu[j]);
        }
        sum_sq(wtres)
    }

    fn update_lamtut(&mut self) -> Result<(), String> {
        fill_lamtut(
            &mut self.lu_x,
            &self.targets,
            &self.zt_i,
            &self.ut_x,
            &self.lt_p,
            &self.lt_x,
        );
        Ok(())
    }

    /// `lmer_dev` up to the `Laplace` call: every intermediate refreshed.
    fn evaluate(&mut self, py: Python<'_>, theta: &[f64]) -> Result<(), String> {
        let (n, p, q) = (self.n, self.p, self.q);
        for (x, &k) in self.lt_x.iter_mut().zip(&self.lind) {
            *x = theta[k];
        }
        self.update_lamtut()?;
        let mut factor = self.factor.borrow_mut(py);
        if factor.order_n() != q {
            return Err(format!(
                "the factor has order {}, expected q = {q}",
                factor.order_n()
            ));
        }
        let a = Sparse {
            nrow: q,
            n,
            p: Cow::Borrowed(&self.lu_p),
            i: Cow::Borrowed(&self.lu_i),
            x: Cow::Borrowed(&self.lu_x),
            numeric: true,
            stype: 0,
            sorted: true,
        };
        factor.factorize_unsym(&a, 1.0, &mut self.tcache)?;
        self.ldl2 = factor.ldet_a();

        /* updateDecomp: RZX = LamtUt * V, then the P and L solves */
        let mut rzx = lamtut_times_dense(&self.rows, q, n, p, &self.lu_x, &self.v);
        if p > 0 {
            let mut t = vec![0.0f64; q * p];
            factor.solve_into(Sys::P, &rzx, p, &mut t)?;
            factor.solve_into(Sys::L, &t, p, &mut rzx)?;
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
            self.rx = down;
            let mut s = self.rx[0].abs().ln();
            for k in 1..p {
                s += self.rx[k + k * p].abs().ln();
            }
            self.ldrx2 = 2.0 * s;
        }
        self.rzx = rzx;

        /* updateMu(linPred(0)) and updateRes */
        let finite = self.delb.iter().chain(&self.delu).all(|v| v.is_finite());
        let (wtres0, vtr) = if finite {
            (self.wtres0.clone(), self.vtr0.clone())
        } else {
            let mut mu = vec![0.0f64; n];
            let mut wt = vec![0.0f64; n];
            self.lin_pred_mu(0.0, &mut mu, &mut wt);
            let mut vtr = vec![0.0f64; p];
            gemv_row_t(n, p, &self.v, n, &wt, &mut vtr, 1.0);
            (wt, vtr)
        };
        let utr = lamtut_times_dense(&self.rows, q, n, 1, &self.lu_x, &wtres0);

        /* solve() */
        let delu0: Vec<f64> = utr.iter().map(|&v| v - 0.0).collect();
        let mut t = vec![0.0f64; q];
        let mut delu = vec![0.0f64; q];
        factor.solve_into(Sys::P, &delu0, 1, &mut t)?;
        factor.solve_into(Sys::L, &t, 1, &mut delu)?;
        let mut delb = vec![0.0f64; p];
        if p > 0 {
            let mut tmp = vec![0.0f64; p];
            gemv_row_t(q, p, &self.rzx, q, &delu, &mut tmp, 1.0);
            for (d, (v, t)) in delb.iter_mut().zip(vtr.iter().zip(&tmp)) {
                *d = v - t;
            }
            trsv_lower(&self.rx, p, &mut delb);
            trsv_upper_of_lower(&self.rx, p, &mut delb);
            let mut tmp2 = vec![0.0f64; q];
            gemv_col(q, p, &self.rzx, q, &delb, &mut tmp2, 1.0);
            for (d, t) in delu.iter_mut().zip(&tmp2) {
                *d -= t;
            }
        }
        factor.solve_into(Sys::Lt, &delu, 1, &mut t)?;
        factor.solve_into(Sys::Pt, &t, 1, &mut delu)?;
        drop(factor);
        self.utr = utr;
        self.delu = delu;
        self.delb = delb;

        /* updateMu(linPred(1)) */
        let mut mu = std::mem::take(&mut self.mu);
        let mut wtres = std::mem::take(&mut self.wtres);
        self.wrss = self.lin_pred_mu(1.0, &mut mu, &mut wtres);
        self.mu = mu;
        self.wtres = wtres;
        let u1: Vec<f64> = self.delu.iter().map(|&d| 0.0 + 1.0 * d).collect();
        self.sqrl = sum_sq(&u1);
        Ok(())
    }

    /// `lmerResp::Laplace (ldL2, ldRX2, sqrL)`.
    fn laplace(&self) -> f64 {
        let n = self.n as f64;
        let lnum = (2.0 * std::f64::consts::PI * (self.wrss + self.sqrl)).ln();
        if self.reml == 0 {
            return rfma(n, 1.0 + lnum - n.ln(), self.ldl2 - self.ldw);
        }
        let nmp = n - self.reml as f64;
        rfma(
            nmp,
            1.0 + lnum - nmp.ln(),
            self.ldl2 - self.ldw + self.ldrx2,
        )
    }
}

fn vec_i64(a: PyReadonlyArray1<'_, i64>) -> PyResult<Vec<i64>> {
    Ok(a.as_slice()?.to_vec())
}

fn vec_f64(a: PyReadonlyArray1<'_, f64>) -> PyResult<Vec<f64>> {
    Ok(a.as_slice()?.to_vec())
}

#[pymethods]
impl LmerDev {
    /// `x` is the `n`-by-`p` fixed-effects model matrix, column-major; `zt_*`
    /// is `Zt` (`q`-by-`n`, CSC, sorted rows); `lt_*` is `Lambdat`'s pattern
    /// (`q`-by-`q`, CSC, sorted rows) and `lind` the 0-based index into `theta`
    /// of each of its entries; `lu_*` is `LamtUt`'s pattern, the structural
    /// product `Lambdat %*% Ut`. `factor` is a CHOLMOD factor analyzed on the
    /// formed `LamtUt LamtUt'`, `stype` -1. `reml` is `p` for REML, else 0.
    #[new]
    #[pyo3(signature = (x, n, p, y, offset, weights, zt_p, zt_i, zt_x, lt_p, lt_i, lind, lu_p, lu_i, reml, factor))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        x: PyReadonlyArray1<'_, f64>,
        n: usize,
        p: usize,
        y: PyReadonlyArray1<'_, f64>,
        offset: PyReadonlyArray1<'_, f64>,
        weights: PyReadonlyArray1<'_, f64>,
        zt_p: PyReadonlyArray1<'_, i64>,
        zt_i: PyReadonlyArray1<'_, i64>,
        zt_x: PyReadonlyArray1<'_, f64>,
        lt_p: PyReadonlyArray1<'_, i64>,
        lt_i: PyReadonlyArray1<'_, i64>,
        lind: PyReadonlyArray1<'_, i64>,
        lu_p: PyReadonlyArray1<'_, i64>,
        lu_i: PyReadonlyArray1<'_, i64>,
        reml: usize,
        factor: Py<CholFactor>,
    ) -> PyResult<LmerDev> {
        let x = vec_f64(x)?;
        let (y, offset, weights) = (vec_f64(y)?, vec_f64(offset)?, vec_f64(weights)?);
        let (zt_p, zt_i, zt_x) = (vec_i64(zt_p)?, vec_i64(zt_i)?, vec_f64(zt_x)?);
        let (lt_p, lt_i) = (vec_i64(lt_p)?, vec_i64(lt_i)?);
        let (lu_p, lu_i) = (vec_i64(lu_p)?, vec_i64(lu_i)?);
        let lind: Vec<usize> = lind.as_slice()?.iter().map(|&k| k as usize).collect();
        let q = lt_p.len().saturating_sub(1);
        let bad = |what: &str| PyValueError::new_err(format!("LmerDev: {what}"));
        if x.len() != n * p || y.len() != n || offset.len() != n || weights.len() != n {
            return Err(bad("x, y, offset and weights must match n and p"));
        }
        if zt_p.len() != n + 1 || lu_p.len() != n + 1 || lind.len() != lt_i.len() {
            return Err(bad("Zt, LamtUt and Lind must match n and Lambdat"));
        }
        let nz_lu = *lu_p.last().unwrap_or(&0) as usize;
        let rows = LamtUtRows::new(q, n, &lu_p, &lu_i);
        let targets = lamtut_targets(&lu_p, &lu_i, &zt_p, &zt_i, &lt_p, &lt_i)
            .map_err(PyValueError::new_err)?;
        if factor.borrow(py).order_n() != q {
            return Err(bad("the factor's order must be q"));
        }

        let sqrtrwt: Vec<f64> = weights.iter().map(|w| w.sqrt()).collect();
        let ldw = match weights.split_first() {
            None => 0.0,
            Some((&w0, rest)) => {
                let mut s = w0.ln();
                for &w in rest {
                    s += w.ln();
                }
                s
            }
        };
        /* updateXwts: V = diag(sqrtXwt) X, Ut = Zt diag(sqrtXwt), VtV */
        let mut v = vec![0.0f64; n * p];
        for c in 0..p {
            for i in 0..n {
                v[i + c * n] = sqrtrwt[i] * x[i + c * n];
            }
        }
        let mut ut_x = zt_x.clone();
        for j in 0..n {
            for k in zt_p[j] as usize..zt_p[j + 1] as usize {
                ut_x[k] = zt_x[k] * sqrtrwt[j];
            }
        }
        let mut vtv = vec![0.0f64; p * p];
        rank_update_upper(&mut vtv, p, &v, n, n, 1.0);

        let mut me = LmerDev {
            n,
            p,
            q,
            reml,
            x,
            y,
            offset,
            sqrtrwt,
            ldw,
            zt_p,
            zt_i,
            zt_x,
            ut_x,
            lt_p,
            lt_i,
            lt_x: vec![0.0; lind.len()],
            lind,
            lu_p,
            lu_i,
            lu_x: vec![0.0; nz_lu],
            v,
            vtv,
            wtres0: vec![0.0; n],
            vtr0: vec![0.0; p],
            rzx: vec![0.0; q * p],
            rx: vec![0.0; p * p],
            utr: vec![0.0; q],
            delu: vec![0.0; q],
            delb: vec![0.0; p],
            mu: vec![0.0; n],
            wtres: vec![0.0; n],
            ldl2: 0.0,
            ldrx2: 0.0,
            wrss: 0.0,
            sqrl: 0.0,
            factor,
            tcache: UnsymCache::default(),
            rows,
            targets,
        };
        let mut mu = vec![0.0f64; n];
        let mut wt = vec![0.0f64; n];
        me.lin_pred_mu(0.0, &mut mu, &mut wt);
        let mut vtr = vec![0.0f64; p];
        gemv_row_t(n, p, &me.v, n, &wt, &mut vtr, 1.0);
        me.wtres0 = wt;
        me.vtr0 = vtr;
        Ok(me)
    }

    /// `lmer_dev (theta)`: the REML criterion, or the deviance when `reml`
    /// is 0.
    fn dev(&mut self, py: Python<'_>, theta: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let theta = theta.as_slice()?.to_vec();
        self.evaluate(py, &theta).map_err(PyValueError::new_err)?;
        Ok(self.laplace())
    }

    /// `reml`: `p` for the REML criterion, 0 for the deviance.
    #[getter]
    fn reml(&self) -> usize {
        self.reml
    }

    /// `lmerResp::setReml`.
    #[setter]
    fn set_reml(&mut self, reml: usize) {
        self.reml = reml;
    }

    /// The offset the linear predictor adds, `lmResp::offset`.
    #[getter]
    fn offset(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        self.offset.clone().into_pyarray(py).unbind()
    }

    /// `lmResp::setOffset`: replaces the offset, and with it the residual at
    /// `linPred(0)` (the offset alone) that `dev` starts each solve from.
    #[setter]
    fn set_offset(&mut self, offset: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let o = offset.as_slice()?;
        if o.len() != self.offset.len() {
            return Err(PyValueError::new_err("setOffset: Size mismatch"));
        }
        self.offset.copy_from_slice(o);
        let (n, p) = (self.wtres0.len(), self.vtr0.len());
        let mut mu = vec![0.0f64; n];
        let mut wt = vec![0.0f64; n];
        self.lin_pred_mu(0.0, &mut mu, &mut wt);
        let mut vtr = vec![0.0f64; p];
        gemv_row_t(n, p, &self.v, n, &wt, &mut vtr, 1.0);
        self.wtres0 = wt;
        self.vtr0 = vtr;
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
    fn ldw(&self) -> f64 {
        self.ldw
    }

    #[getter]
    fn wrss(&self) -> f64 {
        self.wrss
    }

    #[getter]
    fn sqrl(&self) -> f64 {
        self.sqrl
    }

    #[getter]
    fn delu(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        self.delu.clone().into_pyarray(py).unbind()
    }

    #[getter]
    fn delb(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        self.delb.clone().into_pyarray(py).unbind()
    }

    #[getter]
    fn mu(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        self.mu.clone().into_pyarray(py).unbind()
    }

    #[getter]
    fn wtres(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        self.wtres.clone().into_pyarray(py).unbind()
    }

    #[getter]
    fn utr(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        self.utr.clone().into_pyarray(py).unbind()
    }

    #[getter]
    fn vtr(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        self.vtr0.clone().into_pyarray(py).unbind()
    }

    /// `VtV`, column-major `p`-by-`p`, upper triangle.
    #[getter]
    fn vtv(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        self.vtv.clone().into_pyarray(py).unbind()
    }

    /// `RZX`, column-major `q`-by-`p`.
    #[getter]
    fn rzx(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        self.rzx.clone().into_pyarray(py).unbind()
    }

    /// The LLT's matrix, column-major `p`-by-`p`: `L` in the lower triangle.
    #[getter]
    fn rx(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        self.rx.clone().into_pyarray(py).unbind()
    }

    /// `merPredD::unsc()` ([`unsc`]), column-major `p`-by-`p`.
    fn unsc(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        unsc(&self.rx, self.p).into_pyarray(py).unbind()
    }

    /// `LamtUt`'s values on its pattern.
    #[getter]
    fn lamtut(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        self.lu_x.clone().into_pyarray(py).unbind()
    }

    /// `Lambdat`'s values on its pattern.
    #[getter]
    fn lambdat(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        self.lt_x.clone().into_pyarray(py).unbind()
    }
}

/// The conditional variances of the random effects before `sigma^2`, one
/// array per term `(nct, nl, off)`: for each of the term's `nl` levels, the
/// `nct`-by-`nct` block of `Lambda A⁻¹ Lambdat` on the level's columns
/// `off + j nct ..`, with `A = L L'` the fitted factor, the blocks level after
/// level and each column-major. `lt_*` is `Lambdat` in compressed columns,
/// rows ascending.
///
/// `arrange = false` is `merPredD::condVar` (`predModule.cpp:98-136`), which
/// `ranef.merMod` uses when every grouping factor has one term: per level,
/// `LvT` is the level's columns of `Lambdat` as a dense matrix, solved in
/// place by `cholmod_solve(CHOLMOD_A)` with all its columns at once, and the
/// block is Eigen's `Lv * LvT`, lazy below `q + 2 nct < 20` and through GEBP
/// above. `arrange = true` is `condVar()`'s `crossprod(Lamt, solve(L, Lamt,
/// system = "A"))`, which `ranef.merMod` uses otherwise: `cholmod_spsolve`
/// solves the columns of `Lambdat` four at a time and keeps the nonzeros, and
/// `cholmod_ssmult` sums each entry over the nonzeros of the solution's
/// column in row order, contracted.
///
/// Both products read the solution only on the rows of the level's columns of
/// `Lambdat`, so a simplicial factor solves each column on those rows' reach
/// ([`ReachSolve`]); a supernodal one is solved whole, as lme4 does, its
/// blocks of columns on rayon's threads. What is skipped is exact zeros, so
/// every nonzero has lme4's bits.
#[pyfunction]
#[pyo3(signature = (factor, lt_p, lt_i, lt_x, terms, arrange))]
fn lmer_cond_var<'py>(
    py: Python<'py>,
    factor: &Bound<'py, CholFactor>,
    lt_p: PyReadonlyArray1<'_, i64>,
    lt_i: PyReadonlyArray1<'_, i64>,
    lt_x: PyReadonlyArray1<'_, f64>,
    terms: Vec<(usize, usize, usize)>,
    arrange: bool,
) -> PyResult<Vec<Bound<'py, PyArray1<f64>>>> {
    let (lt_p, lt_i, lt_x) = (lt_p.as_slice()?, lt_i.as_slice()?, lt_x.as_slice()?);
    let bad = |what: &str| PyValueError::new_err(format!("lmer_cond_var: {what}"));
    let q = lt_p.len().saturating_sub(1);
    let f = factor.borrow();
    if f.order_n() != q {
        return Err(bad("the factor's order must be Lambdat's"));
    }
    if lt_p.first().is_some_and(|&v| v != 0)
        || lt_p.windows(2).any(|w| w[1] < w[0])
        || lt_p.last().map_or(0, |&v| v as usize) != lt_i.len()
        || lt_i.len() != lt_x.len()
    {
        return Err(bad("Lambdat's column pointers do not match its entries"));
    }
    for c in 0..q {
        let ri = &lt_i[lt_p[c] as usize..lt_p[c + 1] as usize];
        if ri.iter().any(|&r| r < 0 || r as usize >= q) || ri.windows(2).any(|w| w[1] <= w[0]) {
            return Err(bad("Lambdat's rows must be in range and ascending"));
        }
    }
    if terms.iter().any(|&(nct, nl, off)| off + nct * nl > q) {
        return Err(bad("a term reaches past Lambdat's last column"));
    }
    let col = |c: usize| {
        let (a, b) = (lt_p[c] as usize, lt_p[c + 1] as usize);
        (&lt_i[a..b], &lt_x[a..b])
    };

    /* the rows of each level's columns, ascending, and for each column the
     * span of its level's rows in `lrows` and of its solution in `xs` */
    let mut lrows: Vec<usize> = Vec::new();
    let mut span = vec![(0usize, 0usize); q];
    let mut xptr = vec![0usize; q];
    let mut nxs = 0usize;
    for &(nct, nl, off) in &terms {
        for j in 0..nl {
            let c0 = off + j * nct;
            let start = lrows.len();
            for c in c0..c0 + nct {
                lrows.extend(col(c).0.iter().map(|&r| r as usize));
            }
            lrows[start..].sort_unstable();
            let mut m = start;
            for t in start..lrows.len() {
                if t == start || lrows[t] != lrows[m - 1] {
                    lrows[m] = lrows[t];
                    m += 1;
                }
            }
            lrows.truncate(m);
            for c in c0..c0 + nct {
                span[c] = (start, m - start);
                xptr[c] = nxs;
                nxs += m - start;
            }
        }
    }

    /* x = A⁻¹ Lambdat[, c] on its level's rows, for every column c */
    let mut xs = vec![0.0f64; nxs];
    let four = |c: usize, c0: usize, ncols: usize| ncols - ((c - c0) / 4) * 4 >= 4;
    let simplicial = match f.simplicial() {
        Some(l) => {
            let mut rs = ReachSolve::new(l).map_err(|e| bad(&e.to_string()))?;
            for &(nct, nl, off) in &terms {
                for j in 0..nl {
                    let c0 = off + j * nct;
                    let (start, m) = span[c0];
                    let rows = &lrows[start..start + m];
                    rs.set_rows(rows);
                    for c in c0..c0 + nct {
                        let (ri, rx) = col(c);
                        /* lme4 solves the level's columns together, spsolve
                         * Lambdat's four at a time */
                        let rank4 = if arrange {
                            four(c, 0, q)
                        } else {
                            four(c, c0, nct)
                        };
                        rs.solve_a(ri, rx, rank4, rows, &mut xs[xptr[c]..xptr[c] + m]);
                    }
                }
            }
            true
        }
        None => false,
    };
    if !simplicial {
        let sf = f
            .supernodal()
            .ok_or_else(|| bad("the factor is neither simplicial nor supernodal"))?;
        let ncols = 4.max(terms.iter().map(|t| t.0).max().unwrap_or(0));
        /* the blocks of columns lme4 hands cholmod_solve */
        let mut blocks: Vec<(usize, usize)> = Vec::new();
        if arrange {
            blocks.extend((0..q).step_by(4).map(|jf| (jf, (jf + 4).min(q))));
        } else {
            for &(nct, nl, off) in &terms {
                blocks.extend((0..nl).map(|j| (off + j * nct, off + (j + 1) * nct)));
            }
        }
        /* each block solved on its own, the levels' rows of its solution in
         * column order; blocks share nothing, so they run in parallel */
        let solve_block = |(work, b, x): &mut (SuperSolveWork, Vec<f64>, Vec<f64>),
                           &(jf, jl): &(usize, usize)|
         -> Result<Vec<f64>, String> {
            let w = jl - jf;
            for c in jf..jl {
                let (ri, rx) = col(c);
                for (&r, &v) in ri.iter().zip(rx) {
                    b[r as usize + (c - jf) * q] = v;
                }
            }
            super_solve(Sys::A, sf, &b[..q * w], w, &mut x[..q * w], work)
                .map_err(|e| e.to_string())?;
            let mut vals = Vec::new();
            for c in jf..jl {
                let (ri, _) = col(c);
                for &r in ri {
                    b[r as usize + (c - jf) * q] = 0.0;
                }
                let (start, m) = span[c];
                vals.extend(lrows[start..start + m].iter().map(|&r| x[r + (c - jf) * q]));
            }
            Ok(vals)
        };
        let init = || {
            (
                SuperSolveWork::new(),
                vec![0.0f64; q * ncols],
                vec![0.0f64; q * ncols],
            )
        };
        let solved: Vec<Result<Vec<f64>, String>> =
            py.allow_threads(|| blocks.par_iter().map_init(init, solve_block).collect());
        for (&(jf, jl), vals) in blocks.iter().zip(solved) {
            let vals = vals.map_err(|e| bad(&e))?;
            let mut t = 0;
            for c in jf..jl {
                let m = span[c].1;
                xs[xptr[c]..xptr[c] + m].copy_from_slice(&vals[t..t + m]);
                t += m;
            }
        }
    }
    drop(f);

    let mut out = Vec::with_capacity(terms.len());
    for &(nct, nl, off) in &terms {
        let mut v = vec![0.0f64; nct * nct * nl];
        let (kc, _) = blocking_sizes(q, nct, nct, 1);
        let lazy = q + nct + nct < 20;
        let packet_cols4 = (nct / 4) * 4;
        for j in 0..nl {
            let c0 = off + j * nct;
            let (start, m) = span[c0];
            let rows = &lrows[start..start + m];
            let blk = &mut v[j * nct * nct..(j + 1) * nct * nct];
            for a in 0..nct {
                let (ri, rx) = col(c0 + a);
                let pos: Vec<usize> = ri
                    .iter()
                    .map(|&r| rows.binary_search(&(r as usize)).unwrap())
                    .collect();
                for bcol in 0..nct {
                    let xb = &xs[xptr[c0 + bcol]..xptr[c0 + bcol] + m];
                    blk[a + bcol * nct] = if arrange {
                        /* cholmod_ssmult: over the nonzeros of LL[, c] that meet
                         * Lambdat[, r], in row order */
                        let mut acc = 0.0f64;
                        for (t, &v) in rx.iter().enumerate() {
                            let xv = xb[pos[t]];
                            if xv != 0.0 {
                                acc = rfma(xv, v, acc);
                            }
                        }
                        acc
                    } else if lazy {
                        let mut acc = 0.0f64;
                        for (t, &v) in rx.iter().enumerate() {
                            acc += v * xb[pos[t]];
                        }
                        acc
                    } else {
                        gemm_entry(ri, rx, &pos, xb, q, kc, bcol < packet_cols4)
                    };
                }
            }
        }
        out.push(v.into_pyarray(py));
    }
    Ok(out)
}

/// One entry of [`lmer_cond_var`]'s GEMM `Lv * LvT`: [`gebp`]'s sum over the
/// depth `q` in panels of `kc`, over the rows `ri` where `Lv`'s row is
/// nonzero (values `rx`; `xb[pos[t]]` the solved column at row `ri[t]`). Every
/// other product is an exact zero, which leaves each accumulator as it was.
fn gemm_entry(
    ri: &[i64],
    rx: &[f64],
    pos: &[usize],
    xb: &[f64],
    q: usize,
    kc: usize,
    split: bool,
) -> f64 {
    let mut out = 0.0f64;
    let mut t = 0;
    while t < ri.len() {
        let k2 = (ri[t] as usize / kc) * kc;
        let pk = ((k2 + kc).min(q) - k2) & !7;
        let mut end = t;
        while end < ri.len() && (ri[end] as usize) < k2 + kc {
            end += 1;
        }
        let acc = if split {
            /* gebp_acc: even depth offsets in one register, odd in another,
             * over the 8-peeled depth, then the tail */
            let (mut c, mut d) = (0.0f64, 0.0f64);
            let mut tail = t;
            for s in t..end {
                let o = ri[s] as usize - k2;
                if o < pk {
                    if o.is_multiple_of(2) {
                        c += rx[s] * xb[pos[s]];
                    } else {
                        d += rx[s] * xb[pos[s]];
                    }
                    tail = s + 1;
                }
            }
            c += d;
            for s in tail..end {
                c += rx[s] * xb[pos[s]];
            }
            c
        } else {
            let mut c = 0.0f64;
            for s in t..end {
                c += rx[s] * xb[pos[s]];
            }
            c
        };
        out = acc * 1.0 + out;
        t = end;
    }
    out
}

/// The structural product `Lambdat %*% Ut` in compressed columns: for each
/// column of `Zt`, the sorted union of the row indices of the `Lambdat`
/// columns its rows name. `q` is the number of rows of both.
pub(crate) fn lamtut_pattern_impl(
    lt_p: &[i64],
    lt_i: &[i64],
    zt_p: &[i64],
    zt_i: &[i64],
    q: usize,
) -> Result<(Vec<i64>, Vec<i64>), String> {
    let n = zt_p.len().checked_sub(1).ok_or("zt_p is empty")?;
    if lt_p.len() != q + 1 {
        return Err(format!(
            "lt_p has length {}, expected q + 1 = {}",
            lt_p.len(),
            q + 1
        ));
    }
    let mut mark = vec![usize::MAX; q];
    let mut lu_p = Vec::with_capacity(n + 1);
    let mut lu_i: Vec<i64> = Vec::with_capacity(zt_i.len());
    lu_p.push(0i64);
    for j in 0..n {
        let start = lu_i.len();
        let (a, b) = (zt_p[j] as usize, zt_p[j + 1] as usize);
        for &k in zt_i.get(a..b).ok_or("zt_p out of range")? {
            let k = usize::try_from(k)
                .ok()
                .filter(|&k| k < q)
                .ok_or("zt_i out of range")?;
            let (c, d) = (lt_p[k] as usize, lt_p[k + 1] as usize);
            for &r in lt_i.get(c..d).ok_or("lt_p out of range")? {
                let ru = usize::try_from(r)
                    .ok()
                    .filter(|&r| r < q)
                    .ok_or("lt_i out of range")?;
                if mark[ru] != j {
                    mark[ru] = j;
                    lu_i.push(r);
                }
            }
        }
        lu_i[start..].sort_unstable();
        lu_p.push(lu_i.len() as i64);
    }
    Ok((lu_p, lu_i))
}

#[pyfunction]
#[pyo3(signature = (lt_p, lt_i, zt_p, zt_i, q))]
fn lamtut_pattern<'py>(
    py: Python<'py>,
    lt_p: PyReadonlyArray1<'_, i64>,
    lt_i: PyReadonlyArray1<'_, i64>,
    zt_p: PyReadonlyArray1<'_, i64>,
    zt_i: PyReadonlyArray1<'_, i64>,
    q: usize,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
    let (lt_p, lt_i) = (lt_p.as_slice()?, lt_i.as_slice()?);
    let (zt_p, zt_i) = (zt_p.as_slice()?, zt_i.as_slice()?);
    let (lu_p, lu_i) = py
        .allow_threads(|| lamtut_pattern_impl(lt_p, lt_i, zt_p, zt_i, q))
        .map_err(|e| PyValueError::new_err(format!("lamtut_pattern: {e}")))?;
    Ok((lu_p.into_pyarray(py), lu_i.into_pyarray(py)))
}

/// lme4's `quad.tdiag(M, x)`, `rowSums(tcrossprod(x, M) * x)`, for the CSR
/// `x` with each row's columns ascending and the symmetric `M`, `n` by `n`
/// and row-major, of `vcov_full` with its stored `pattern`. `cholmod_ssmult`
/// forms `T = x M'` entry by entry, folding `x[r, k] * M[k, j]` over the
/// ascending `k` that both store with multiply-adds from zero; `rowSums` of
/// the elementwise product adds each row's stored `T[r, j] * x[r, j]`,
/// rounded, in column order from zero. Only those entries of `T` are formed.
fn quad_tdiag_impl(
    m: &[f64],
    pattern: &[bool],
    n: usize,
    xp: &[i64],
    xj: &[i64],
    xv: &[f64],
) -> Vec<f64> {
    let nrow = xp.len().saturating_sub(1);
    let mut out = vec![0.0f64; nrow];
    for (r, o) in out.iter_mut().enumerate() {
        let (lo, hi) = (xp[r] as usize, xp[r + 1] as usize);
        let (cols, z) = (&xj[lo..hi], &xv[lo..hi]);
        let mut acc = 0.0f64;
        for (&j, &za) in cols.iter().zip(z) {
            let j = j as usize;
            let mut t = 0.0f64;
            for (&k, &zb) in cols.iter().zip(z) {
                let pos = k as usize * n + j;
                if pattern[pos] {
                    t = rfma(zb, m[pos], t);
                }
            }
            acc += t * za;
        }
        *o = acc;
    }
    out
}

#[pyfunction]
fn quad_tdiag<'py>(
    py: Python<'py>,
    m: PyReadonlyArray2<'py, f64>,
    pattern: PyReadonlyArray2<'py, bool>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i64>,
    data: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let n = m.shape()[0];
    if m.shape()[1] != n || pattern.shape() != m.shape() {
        return Err(PyValueError::new_err(
            "quad_tdiag: M and its pattern must be n by n",
        ));
    }
    let (mv, pv) = (m.as_slice()?, pattern.as_slice()?);
    let (xp, xj, xv) = (indptr.as_slice()?, indices.as_slice()?, data.as_slice()?);
    if xj.len() != xv.len()
        || xp.last().is_some_and(|&e| e as usize > xj.len())
        || xj.iter().any(|&j| j < 0 || j as usize >= n)
    {
        return Err(PyValueError::new_err("quad_tdiag: inconsistent CSR arrays"));
    }
    let out = py.allow_threads(|| quad_tdiag_impl(mv, pv, n, xp, xj, xv));
    Ok(out.into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<LmerDev>()?;
    m.add_function(wrap_pyfunction!(lmer_cond_var, m)?)?;
    m.add_function(wrap_pyfunction!(lamtut_pattern, m)?)?;
    m.add_function(wrap_pyfunction!(quad_tdiag, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocking_matches_the_heuristic_by_hand() {
        /* below 48 in every dimension nothing is blocked */
        assert_eq!(blocking_sizes(40, 2, 2, 1), (40, 2));
        /* max_kc = ((16384 - 32) / 40) & !7 = 408; 1000 % 408 = 184, so
         * kc = 408 - 8 * ((407 - 184) / (8 * 3)) = 336 */
        assert_eq!(blocking_sizes(1000, 6, 6, 1).0, 336);
        assert_eq!(blocking_sizes(100000, 5, 5, 1).0, 408);
        /* a triangular solve: max_kc = ((16384 - 32) / 160) & !7 = 96 */
        assert_eq!(blocking_sizes(96, 96, 96, 4).0, 96);
        assert_eq!(blocking_sizes(100, 100, 100, 4).0, 96 - 8 * ((95 - 4) / 16));
    }

    #[test]
    fn a_two_column_panel_sums_in_order() {
        let a: Vec<f64> = (0..20).map(|i| 1.0 + i as f64 * 1e-3).collect();
        let b: Vec<f64> = (0..20).map(|i| 0.5 - i as f64 * 1e-4).collect();
        let mut s = 0.0;
        for k in 0..20 {
            s += a[k] * b[k];
        }
        assert_eq!(gebp_acc(&a, &b, false), s);
    }

    #[test]
    fn the_triangular_solves_invert_the_factor() {
        for p in [1usize, 3, 8, 9, 17] {
            let mut m = vec![0.0f64; p * p];
            for j in 0..p {
                for i in 0..p {
                    m[i + j * p] = if i == j {
                        4.0 + i as f64
                    } else {
                        0.25 / (1 + i + j) as f64
                    };
                }
            }
            llt_unblocked(&mut m, p, p).unwrap();
            let b: Vec<f64> = (0..p).map(|i| 1.0 + i as f64).collect();
            let mut r = b.clone();
            trsv_lower(&m, p, &mut r);
            trsv_upper_of_lower(&m, p, &mut r);
            /* A r == b with A = L L' */
            for i in 0..p {
                let mut s = 0.0;
                for j in 0..p {
                    let mut aij = 0.0;
                    for k in 0..=i.min(j) {
                        aij += m[i + k * p] * m[j + k * p];
                    }
                    s += aij * r[j];
                }
                assert!((s - b[i]).abs() < 1e-12 * (1.0 + b[i].abs()), "p={p} i={i}");
            }
        }
    }
}
