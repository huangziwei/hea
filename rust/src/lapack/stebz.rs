//! `DSTEBZ` for `RANGE = 'A'` and `DSTEIN`: bisection for the eigenvalues
//! of a symmetric tridiagonal matrix and inverse iteration for its
//! eigenvectors, the pair `DSYEVR` falls back to when `DSTEMR` (or, without
//! vectors, `DSTERF`) fails. `ILAENV(1, 'DSTEBZ')` is 1, which `DSTEBZ`
//! turns into `NB = 0`, so `DLAEBZ` runs its serial loop.

use super::blas::{daxpy, dcopy, ddot, dnrm2, dscal, idamax};
use super::stemr::dlarnv2;
use super::{fma, sign, EPS, PREC, SAFMIN};

/// `DLAEBZ` with `NBMIN = 0`, for `IJOB = 1` (count, at both ends of each
/// of the `minp` intervals in `ab`, the eigenvalues at or below it, into
/// `nab`; `mout` gets the number in the intervals) and `IJOB = 2` (bisect
/// the intervals at most `nitmax` times; `mout` gets the number of
/// intervals). `ab` and `nab` are `mmax`-by-2, column-major; `c` holds the
/// midpoints; `e2` the squared off-diagonals. Returns `INFO`. When `IJOB =
/// 2` runs out of room it returns `mmax + 1` with `mout` untouched.
#[allow(clippy::too_many_arguments)]
unsafe fn dlaebz(
    ijob: i32,
    nitmax: i32,
    n: i32,
    mmax: i32,
    minp: i32,
    abstol: f64,
    reltol: f64,
    pivmin: f64,
    d: *const f64,
    e2: *const f64,
    ab: *mut f64,
    c: *mut f64,
    mout: &mut i32,
    nab: *mut i32,
) -> i32 {
    if ijob == 1 {
        *mout = 0;
        for ji in 1..=minp {
            for jp in 1..=2 {
                let mut tmp1 = v!(d, 1) - m!(ab, mmax, ji, jp);
                if tmp1.abs() < pivmin {
                    tmp1 = -pivmin;
                }
                m!(nab, mmax, ji, jp) = 0;
                if tmp1 <= 0.0 {
                    m!(nab, mmax, ji, jp) = 1;
                }
                for j in 2..=n {
                    tmp1 = v!(d, j) - v!(e2, j - 1) / tmp1 - m!(ab, mmax, ji, jp);
                    if tmp1.abs() < pivmin {
                        tmp1 = -pivmin;
                    }
                    if tmp1 <= 0.0 {
                        m!(nab, mmax, ji, jp) += 1;
                    }
                }
            }
            *mout += m!(nab, mmax, ji, 2) - m!(nab, mmax, ji, 1);
        }
        return 0;
    }
    let mut kf = 1;
    let mut kl = minp;
    for ji in 1..=minp {
        v!(c, ji) = 0.5 * (m!(ab, mmax, ji, 1) + m!(ab, mmax, ji, 2));
    }
    for _jit in 1..=nitmax {
        let mut klnew = kl;
        for ji in kf..=kl {
            let tmp1 = v!(c, ji);
            let mut tmp2 = v!(d, 1) - tmp1;
            let mut itmp1 = 0;
            if tmp2 <= pivmin {
                itmp1 = 1;
                tmp2 = tmp2.min(-pivmin);
            }
            for j in 2..=n {
                tmp2 = v!(d, j) - v!(e2, j - 1) / tmp2 - tmp1;
                if tmp2 <= pivmin {
                    itmp1 += 1;
                    tmp2 = tmp2.min(-pivmin);
                }
            }
            itmp1 = m!(nab, mmax, ji, 2).min(m!(nab, mmax, ji, 1).max(itmp1));
            if itmp1 == m!(nab, mmax, ji, 2) {
                m!(ab, mmax, ji, 2) = tmp1;
            } else if itmp1 == m!(nab, mmax, ji, 1) {
                m!(ab, mmax, ji, 1) = tmp1;
            } else if klnew < mmax {
                klnew += 1;
                m!(ab, mmax, klnew, 2) = m!(ab, mmax, ji, 2);
                m!(nab, mmax, klnew, 2) = m!(nab, mmax, ji, 2);
                m!(ab, mmax, klnew, 1) = tmp1;
                m!(nab, mmax, klnew, 1) = itmp1;
                m!(ab, mmax, ji, 2) = tmp1;
                m!(nab, mmax, ji, 2) = itmp1;
            } else {
                return mmax + 1;
            }
        }
        kl = klnew;

        // Check for convergence.
        let mut kfnew = kf;
        for ji in kf..=kl {
            let tmp1 = (m!(ab, mmax, ji, 2) - m!(ab, mmax, ji, 1)).abs();
            let tmp2 = m!(ab, mmax, ji, 2).abs().max(m!(ab, mmax, ji, 1).abs());
            if tmp1 < abstol.max(pivmin).max(reltol * tmp2)
                || m!(nab, mmax, ji, 1) >= m!(nab, mmax, ji, 2)
            {
                if ji > kfnew {
                    let tmp1 = m!(ab, mmax, ji, 1);
                    let tmp2 = m!(ab, mmax, ji, 2);
                    let itmp1 = m!(nab, mmax, ji, 1);
                    let itmp2 = m!(nab, mmax, ji, 2);
                    m!(ab, mmax, ji, 1) = m!(ab, mmax, kfnew, 1);
                    m!(ab, mmax, ji, 2) = m!(ab, mmax, kfnew, 2);
                    m!(nab, mmax, ji, 1) = m!(nab, mmax, kfnew, 1);
                    m!(nab, mmax, ji, 2) = m!(nab, mmax, kfnew, 2);
                    m!(ab, mmax, kfnew, 1) = tmp1;
                    m!(ab, mmax, kfnew, 2) = tmp2;
                    m!(nab, mmax, kfnew, 1) = itmp1;
                    m!(nab, mmax, kfnew, 2) = itmp2;
                }
                kfnew += 1;
            }
        }
        kf = kfnew;

        // Choose midpoints.
        for ji in kf..=kl {
            v!(c, ji) = 0.5 * (m!(ab, mmax, ji, 1) + m!(ab, mmax, ji, 2));
        }
        if kf > kl {
            break;
        }
    }
    *mout = kl;
    (kl + 1 - kf).max(0)
}

/// `DSTEBZ('A', ORDER, ...)`: every eigenvalue of the tridiagonal matrix
/// with diagonal `d` and off-diagonal `e`, by bisection to `abstol` (a
/// value `<= 0` asks for `ULP * max |bound|` per block), into `w`, with
/// `iblock` the block of each and `isplit` the end of each block. `order_b`
/// (`ORDER = 'B'`) leaves them grouped by block, otherwise (`'E'`) they are
/// sorted. `work` holds `4 n` entries, `iwork` `3 n`. Returns `(m, nsplit,
/// INFO)`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dstebz_all(
    order_b: bool,
    n: i32,
    abstol: f64,
    d: *const f64,
    e: *const f64,
    w: *mut f64,
    iblock: *mut i32,
    isplit: *mut i32,
    work: *mut f64,
    iwork: *mut i32,
) -> (i32, i32, i32) {
    let mut ncnvrg = false;
    if n == 0 {
        return (0, 0, 0);
    }
    let safemn = SAFMIN;
    let ulp = PREC;
    let rtoli = ulp * 2.0;
    if n == 1 {
        v!(isplit, 1) = 1;
        v!(w, 1) = v!(d, 1);
        v!(iblock, 1) = 1;
        return (1, 1, 0);
    }

    // Compute splitting points.
    let mut nsplit = 1;
    v!(work, n) = 0.0;
    let mut pivmin = 1.0f64;
    for j in 2..=n {
        let tmp1 = v!(e, j - 1) * v!(e, j - 1);
        if fma((v!(d, j) * v!(d, j - 1)).abs(), ulp * ulp, safemn) > tmp1 {
            v!(isplit, nsplit) = j - 1;
            nsplit += 1;
            v!(work, j - 1) = 0.0;
        } else {
            v!(work, j - 1) = tmp1;
            pivmin = pivmin.max(tmp1);
        }
    }
    v!(isplit, nsplit) = n;
    pivmin *= safemn;

    // Loop over the blocks; `RANGE = 'A'` takes every eigenvalue.
    let mut m = 0;
    let mut iend = 0;
    let mut iout = 0;
    for jb in 1..=nsplit {
        let ioff = iend;
        let ibegin = ioff + 1;
        iend = v!(isplit, jb);
        let in_ = iend - ioff;
        if in_ == 1 {
            m += 1;
            v!(w, m) = v!(d, ibegin);
            v!(iblock, m) = jb;
            continue;
        }

        // General case: Gershgorin bounds for the block.
        let mut gu = v!(d, ibegin);
        let mut gl = v!(d, ibegin);
        let mut tmp1 = 0.0;
        for j in ibegin..iend {
            let tmp2 = v!(e, j).abs();
            gu = gu.max(v!(d, j) + tmp1 + tmp2);
            gl = gl.min(v!(d, j) - tmp1 - tmp2);
            tmp1 = tmp2;
        }
        gu = gu.max(v!(d, iend) + tmp1);
        gl = gl.min(v!(d, iend) - tmp1);
        let bnorm = gl.abs().max(gu.abs());
        let spread = bnorm * 2.1 * ulp;
        let fin = in_ as f64;
        gl = fma(-pivmin, 2.1, fma(-spread, fin, gl));
        gu = fma(pivmin, 2.1, fma(spread, fin, gu));
        let atoli = if abstol <= 0.0 {
            ulp * gl.abs().max(gu.abs())
        } else {
            abstol
        };

        // Set up the initial interval and count the eigenvalues in it.
        v!(work, n + 1) = gl;
        v!(work, n + in_ + 1) = gu;
        let mut im = 0;
        dlaebz(
            1,
            0,
            in_,
            in_,
            1,
            atoli,
            rtoli,
            pivmin,
            pv!(d, ibegin),
            pv!(work, ibegin),
            pv!(work, n + 1),
            pv!(work, n + 2 * in_ + 1),
            &mut im,
            iwork,
        );
        let iwoff = m - v!(iwork, 1);

        // Compute the eigenvalues.
        let itmax = (((gu - gl + pivmin).ln() - pivmin.ln()) / 2.0f64.ln()) as i32 + 2;
        let iinfo = dlaebz(
            2,
            itmax,
            in_,
            in_,
            1,
            atoli,
            rtoli,
            pivmin,
            pv!(d, ibegin),
            pv!(work, ibegin),
            pv!(work, n + 1),
            pv!(work, n + 2 * in_ + 1),
            &mut iout,
            iwork,
        );

        // Copy the eigenvalues into W and set IBLOCK; a negative block
        // number marks an interval that did not converge.
        for j in 1..=iout {
            let tmp1 = 0.5 * (v!(work, j + n) + v!(work, j + in_ + n));
            let ib = if j > iout - iinfo {
                ncnvrg = true;
                -jb
            } else {
                jb
            };
            for je in (v!(iwork, j) + 1 + iwoff)..=(v!(iwork, j + in_) + iwoff) {
                v!(w, je) = tmp1;
                v!(iblock, je) = ib;
            }
        }
        m += im;
    }

    // If ORDER = 'E', sort the eigenvalues from smallest to largest.
    if !order_b && nsplit > 1 {
        for je in 1..m {
            let mut ie = 0;
            let mut tmp1 = v!(w, je);
            for j in (je + 1)..=m {
                if v!(w, j) < tmp1 {
                    ie = j;
                    tmp1 = v!(w, j);
                }
            }
            if ie != 0 {
                let itmp1 = v!(iblock, ie);
                v!(w, ie) = v!(w, je);
                v!(iblock, ie) = v!(iblock, je);
                v!(w, je) = tmp1;
                v!(iblock, je) = itmp1;
            }
        }
    }
    (m, nsplit, if ncnvrg { 1 } else { 0 })
}

/// `DLAGTF`: factorize `T - lambda I` for the tridiagonal `T` with diagonal
/// `a`, superdiagonal `b` and subdiagonal `c`, by Gaussian elimination with
/// partial pivoting, in place; `d` gets the second superdiagonal of `U`,
/// `in_` the interchanges and in `in_(n)` the first near-singular pivot.
#[allow(clippy::too_many_arguments)]
unsafe fn dlagtf(
    n: i32,
    a: *mut f64,
    lambda: f64,
    b: *mut f64,
    c: *mut f64,
    tol: f64,
    d: *mut f64,
    in_: *mut i32,
) {
    if n == 0 {
        return;
    }
    v!(a, 1) -= lambda;
    v!(in_, n) = 0;
    if n == 1 {
        if v!(a, 1) == 0.0 {
            v!(in_, 1) = 1;
        }
        return;
    }
    let tl = tol.max(EPS);
    let mut scale1 = v!(a, 1).abs() + v!(b, 1).abs();
    for k in 1..n {
        v!(a, k + 1) -= lambda;
        let mut scale2 = v!(c, k).abs() + v!(a, k + 1).abs();
        if k < n - 1 {
            scale2 += v!(b, k + 1).abs();
        }
        let piv1 = if v!(a, k) == 0.0 {
            0.0
        } else {
            v!(a, k).abs() / scale1
        };
        let piv2;
        if v!(c, k) == 0.0 {
            v!(in_, k) = 0;
            piv2 = 0.0;
            scale1 = scale2;
            if k < n - 1 {
                v!(d, k) = 0.0;
            }
        } else {
            piv2 = v!(c, k).abs() / scale2;
            if piv2 <= piv1 {
                v!(in_, k) = 0;
                scale1 = scale2;
                v!(c, k) /= v!(a, k);
                v!(a, k + 1) = fma(-v!(c, k), v!(b, k), v!(a, k + 1));
                if k < n - 1 {
                    v!(d, k) = 0.0;
                }
            } else {
                v!(in_, k) = 1;
                let mult = v!(a, k) / v!(c, k);
                v!(a, k) = v!(c, k);
                let temp = v!(a, k + 1);
                v!(a, k + 1) = fma(-mult, temp, v!(b, k));
                if k < n - 1 {
                    v!(d, k) = v!(b, k + 1);
                    v!(b, k + 1) = -mult * v!(d, k);
                }
                v!(b, k) = temp;
                v!(c, k) = mult;
            }
        }
        if piv1.max(piv2) <= tl && v!(in_, n) == 0 {
            v!(in_, n) = k;
        }
    }
    if v!(a, n).abs() <= scale1 * tl && v!(in_, n) == 0 {
        v!(in_, n) = n;
    }
}

/// `DLAGTS` with `JOB = -1`: solve `(T - lambda I) x = y` from
/// [`dlagtf`]'s factorization, overwriting `y`, perturbing a tiny pivot by
/// multiples of `tol` (a `tol <= 0` is replaced by `EPS` times the largest
/// element of `U`, as on entry `DSTEIN` gives it).
#[allow(clippy::too_many_arguments)]
unsafe fn dlagts_m1(
    n: i32,
    a: *const f64,
    b: *const f64,
    c: *const f64,
    d: *const f64,
    in_: *const i32,
    y: *mut f64,
    tol: &mut f64,
) {
    if n == 0 {
        return;
    }
    let sfmin = SAFMIN;
    let bignum = 1.0 / sfmin;
    if *tol <= 0.0 {
        *tol = v!(a, 1).abs();
        if n > 1 {
            *tol = tol.max(v!(a, 2).abs()).max(v!(b, 1).abs());
        }
        for k in 3..=n {
            *tol = tol
                .max(v!(a, k).abs())
                .max(v!(b, k - 1).abs())
                .max(v!(d, k - 2).abs());
        }
        *tol *= EPS;
        if *tol == 0.0 {
            *tol = EPS;
        }
    }
    for k in 2..=n {
        if v!(in_, k - 1) == 0 {
            v!(y, k) = fma(-v!(c, k - 1), v!(y, k - 1), v!(y, k));
        } else {
            let temp = v!(y, k - 1);
            v!(y, k - 1) = v!(y, k);
            v!(y, k) = fma(-v!(c, k - 1), v!(y, k - 1), temp);
        }
    }
    for k in (1..=n).rev() {
        let mut temp = if k <= n - 2 {
            fma(
                -v!(d, k),
                v!(y, k + 2),
                fma(-v!(b, k), v!(y, k + 1), v!(y, k)),
            )
        } else if k == n - 1 {
            fma(-v!(b, k), v!(y, k + 1), v!(y, k))
        } else {
            v!(y, k)
        };
        let mut ak = v!(a, k);
        let mut pert = sign(*tol, ak);
        loop {
            let absak = ak.abs();
            if absak < 1.0 {
                if absak < sfmin {
                    if absak == 0.0 || temp.abs() * sfmin > absak {
                        ak += pert;
                        pert *= 2.0;
                        continue;
                    }
                    temp *= bignum;
                    ak *= bignum;
                } else if temp.abs() > absak * bignum {
                    ak += pert;
                    pert *= 2.0;
                    continue;
                }
            }
            break;
        }
        v!(y, k) = temp / ak;
    }
}

/// `DSTEIN`: the eigenvectors of the tridiagonal matrix with diagonal `d`
/// and off-diagonal `e` for the `m` eigenvalues `w` that [`dstebz_all`]
/// returned with `ORDER = 'B'` (`iblock`, `isplit` as it set them), by
/// inverse iteration from `DLARNV` starting vectors, reorthogonalized
/// within each cluster, into the columns of `z`. `work` holds `5 n`
/// entries, `iwork` `n`, `ifail` `m`. Returns `INFO`: the number of
/// vectors that did not converge (listed in `ifail`), or `-5`/`-6` when
/// `w` or `iblock` are out of order, as `XERBLA` would report.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dstein(
    n: i32,
    d: *const f64,
    e: *const f64,
    m: i32,
    w: *const f64,
    iblock: *const i32,
    isplit: *const i32,
    z: *mut f64,
    ldz: i32,
    work: *mut f64,
    iwork: *mut i32,
    ifail: *mut i32,
) -> i32 {
    const MAXITS: i32 = 5;
    const EXTRA: i32 = 2;
    let mut info = 0;
    for i in 1..=m {
        v!(ifail, i) = 0;
    }
    for j in 2..=m {
        if v!(iblock, j) < v!(iblock, j - 1) {
            return -6;
        }
        if v!(iblock, j) == v!(iblock, j - 1) && v!(w, j) < v!(w, j - 1) {
            return -5;
        }
    }
    if n == 0 || m == 0 {
        return 0;
    } else if n == 1 {
        m!(z, ldz, 1, 1) = 1.0;
        return 0;
    }
    let eps = PREC;
    let mut iseed = [1i32; 4];
    let indrv1 = 0;
    let indrv2 = indrv1 + n;
    let indrv3 = indrv2 + n;
    let indrv4 = indrv3 + n;
    let indrv5 = indrv4 + n;

    let mut j1 = 1;
    let mut xjm = 0.0;
    let mut onenrm = 0.0;
    let mut ortol = 0.0;
    let mut dtpcrt = 0.0;
    let mut gpind = 0;
    'blocks: for nblk in 1..=v!(iblock, m) {
        let b1 = if nblk == 1 {
            1
        } else {
            v!(isplit, nblk - 1) + 1
        };
        let bn = v!(isplit, nblk);
        let blksiz = bn - b1 + 1;
        if blksiz != 1 {
            gpind = j1;
            onenrm = v!(d, b1).abs() + v!(e, b1).abs();
            onenrm = onenrm.max(v!(d, bn).abs() + v!(e, bn - 1).abs());
            for i in (b1 + 1)..bn {
                onenrm = onenrm.max(v!(d, i).abs() + v!(e, i - 1).abs() + v!(e, i).abs());
            }
            ortol = 1.0e-3 * onenrm;
            dtpcrt = (1.0e-1 / blksiz as f64).sqrt();
        }

        // Loop through the eigenvalues of block NBLK.
        let mut jblk = 0;
        for j in j1..=m {
            if v!(iblock, j) != nblk {
                j1 = j;
                continue 'blocks;
            }
            jblk += 1;
            let mut xj = v!(w, j);
            if blksiz == 1 {
                v!(work, indrv1 + 1) = 1.0;
            } else {
                // Skip all the work if the block size is one.
                if jblk > 1 {
                    let eps1 = (eps * xj).abs();
                    let pertol = 10.0 * eps1;
                    let sep = xj - xjm;
                    if sep < pertol {
                        xj = xjm + pertol;
                    }
                }
                let mut its = 0;
                let mut nrmchk = 0;

                // Random starting vector, then the LU factorization of
                // (T - XJ I) with partial pivoting.
                dlarnv2(&mut iseed, blksiz, pv!(work, indrv1 + 1));
                dcopy(blksiz, pv!(d, b1), 1, pv!(work, indrv4 + 1), 1);
                dcopy(blksiz - 1, pv!(e, b1), 1, pv!(work, indrv2 + 2), 1);
                dcopy(blksiz - 1, pv!(e, b1), 1, pv!(work, indrv3 + 1), 1);
                let mut tol = 0.0;
                dlagtf(
                    blksiz,
                    pv!(work, indrv4 + 1),
                    xj,
                    pv!(work, indrv2 + 2),
                    pv!(work, indrv3 + 1),
                    tol,
                    pv!(work, indrv5 + 1),
                    iwork,
                );

                // Inverse iteration.
                let converged = loop {
                    its += 1;
                    if its > MAXITS {
                        break false;
                    }
                    let jmax = idamax(blksiz, pv!(work, indrv1 + 1), 1);
                    let scl = blksiz as f64 * onenrm * eps.max(v!(work, indrv4 + blksiz).abs())
                        / v!(work, indrv1 + jmax).abs();
                    dscal(blksiz, scl, pv!(work, indrv1 + 1), 1);
                    dlagts_m1(
                        blksiz,
                        pv!(work, indrv4 + 1),
                        pv!(work, indrv2 + 2),
                        pv!(work, indrv3 + 1),
                        pv!(work, indrv5 + 1),
                        iwork,
                        pv!(work, indrv1 + 1),
                        &mut tol,
                    );

                    // Reorthogonalize by modified Gram-Schmidt if the
                    // eigenvalues are close enough.
                    if jblk != 1 {
                        if (xj - xjm).abs() > ortol {
                            gpind = j;
                        }
                        if gpind != j {
                            for i in gpind..j {
                                let ztr =
                                    -ddot(blksiz, pv!(work, indrv1 + 1), 1, pm!(z, ldz, b1, i), 1);
                                daxpy(blksiz, ztr, pm!(z, ldz, b1, i), 1, pv!(work, indrv1 + 1), 1);
                            }
                        }
                    }

                    // Check the infinity norm of the iterate.
                    let jmax = idamax(blksiz, pv!(work, indrv1 + 1), 1);
                    let nrm = v!(work, indrv1 + jmax).abs();
                    if nrm < dtpcrt {
                        continue;
                    }
                    nrmchk += 1;
                    if nrmchk < EXTRA + 1 {
                        continue;
                    }
                    break true;
                };
                if !converged {
                    info += 1;
                    v!(ifail, info) = j;
                }

                // Accept the iterate as the eigenvector, normalized to
                // unit length with its largest entry positive.
                let mut scl = 1.0 / dnrm2(blksiz, pv!(work, indrv1 + 1), 1);
                let jmax = idamax(blksiz, pv!(work, indrv1 + 1), 1);
                if v!(work, indrv1 + jmax) < 0.0 {
                    scl = -scl;
                }
                dscal(blksiz, scl, pv!(work, indrv1 + 1), 1);
            }
            for i in 1..=n {
                m!(z, ldz, i, j) = 0.0;
            }
            for i in 1..=blksiz {
                m!(z, ldz, b1 + i - 1, j) = v!(work, indrv1 + i);
            }
            xjm = xj;
        }
    }
    info
}
