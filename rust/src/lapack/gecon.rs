//! `DGECON`: the estimate of the reciprocal condition number that base R's
//! `solve()` (`La_solve`) takes from the LU factors `DGESV` leaves, with
//! `DLACN2` (the 1-norm estimator, by reverse communication), `DLATRS` (the
//! triangular solves, scaled against overflow) and `DRSCL`.

use super::blas::{dasum, daxpy, dcopy, ddot, dscal, dtrsv, idamax};
use super::{disnan, fma, lsame, HUGEVAL, PREC, SAFMIN};

/// `DLANGE('M', M, 1, A, LDA, WORK)` on one column: the largest `|A(I)|`,
/// NaN once one is NaN, 0 when `m` is 0.
unsafe fn dlange_m_col(m: i32, a: *const f64) -> f64 {
    let mut value = 0.0f64;
    if m == 0 {
        return value;
    }
    for i in 1..=m {
        let temp = v!(a, i).abs();
        if value < temp || disnan(temp) {
            value = temp;
        }
    }
    value
}

/// `DRSCL`: `x` multiplied by `1 / sa`, in steps that neither overflow nor
/// underflow.
pub(crate) unsafe fn drscl(n: i32, sa: f64, sx: *mut f64, incx: i32) {
    if n <= 0 {
        return;
    }
    let smlnum = SAFMIN;
    let bignum = 1.0 / smlnum;
    let mut cden = sa;
    let mut cnum = 1.0f64;
    loop {
        let cden1 = cden * smlnum;
        let cnum1 = cnum / bignum;
        let mul;
        let done;
        if cden1.abs() > cnum.abs() && cnum != 0.0 {
            mul = smlnum;
            done = false;
            cden = cden1;
        } else if cnum1.abs() > cden.abs() {
            mul = bignum;
            done = false;
            cnum = cnum1;
        } else {
            mul = cnum / cden;
            done = true;
        }
        dscal(n, mul, sx, incx);
        if done {
            return;
        }
    }
}

/// Fortran's `NINT` of a value that is +1 or -1.
#[inline(always)]
fn nint_unit(x: f64) -> i32 {
    x.round() as i32
}

/// `DLACN2`: one step of the estimate of the 1-norm of a matrix known only
/// through products (`kase` 1: `x := A x`, 2: `x := A' x`, 0: done, `est`
/// the estimate). `isave` keeps the state between calls.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dlacn2(
    n: i32,
    v: *mut f64,
    x: *mut f64,
    isgn: *mut i32,
    est: &mut f64,
    kase: &mut i32,
    isave: &mut [i32; 3],
) {
    const ITMAX: i32 = 5;
    if *kase == 0 {
        for i in 1..=n {
            v!(x, i) = 1.0 / n as f64;
        }
        *kase = 1;
        isave[0] = 1;
        return;
    }
    // GO TO ( 20, 40, 70, 110, 140 ) ISAVE( 1 )
    let mut label = match isave[0] {
        2 => 40,
        3 => 70,
        4 => 110,
        5 => 140,
        _ => 20,
    };
    loop {
        match label {
            20 => {
                if n == 1 {
                    v!(v, 1) = v!(x, 1);
                    *est = v!(v, 1).abs();
                    label = 150;
                    continue;
                }
                *est = dasum(n, x, 1);
                for i in 1..=n {
                    if v!(x, i) >= 0.0 {
                        v!(x, i) = 1.0;
                    } else {
                        v!(x, i) = -1.0;
                    }
                    v!(isgn, i) = nint_unit(v!(x, i));
                }
                *kase = 2;
                isave[0] = 2;
                return;
            }
            40 => {
                isave[1] = idamax(n, x, 1);
                isave[2] = 2;
                label = 50;
            }
            50 => {
                for i in 1..=n {
                    v!(x, i) = 0.0;
                }
                v!(x, isave[1]) = 1.0;
                *kase = 1;
                isave[0] = 3;
                return;
            }
            70 => {
                dcopy(n, x, 1, v, 1);
                let estold = *est;
                *est = dasum(n, v, 1);
                label = 120;
                for i in 1..=n {
                    let xs = if v!(x, i) >= 0.0 { 1.0 } else { -1.0 };
                    if nint_unit(xs) != v!(isgn, i) {
                        label = 90;
                        break;
                    }
                }
                if label == 90 {
                    // 90: repeated sign vector detected, hence algorithm
                    // has converged unless the estimate grew
                    if *est <= estold {
                        label = 120;
                        continue;
                    }
                    for i in 1..=n {
                        if v!(x, i) >= 0.0 {
                            v!(x, i) = 1.0;
                        } else {
                            v!(x, i) = -1.0;
                        }
                        v!(isgn, i) = nint_unit(v!(x, i));
                    }
                    *kase = 2;
                    isave[0] = 4;
                    return;
                }
            }
            110 => {
                let jlast = isave[1];
                isave[1] = idamax(n, x, 1);
                if v!(x, jlast) != v!(x, isave[1]).abs() && isave[2] < ITMAX {
                    isave[2] += 1;
                    label = 50;
                    continue;
                }
                label = 120;
            }
            120 => {
                let mut altsgn = 1.0f64;
                for i in 1..=n {
                    v!(x, i) = altsgn * (1.0 + (i - 1) as f64 / (n - 1) as f64);
                    altsgn = -altsgn;
                }
                *kase = 1;
                isave[0] = 5;
                return;
            }
            140 => {
                let temp = 2.0 * (dasum(n, x, 1) / (3 * n) as f64);
                if temp > *est {
                    dcopy(n, x, 1, v, 1);
                    *est = temp;
                }
                label = 150;
            }
            _ => {
                // 150
                *kase = 0;
                return;
            }
        }
    }
}

/// `DLATRS`: `x := inv(op(A)) * s * x` for the triangular `A` (`uplo`,
/// `trans`, `diag`), `s` (`scale`) chosen so no entry of `x` overflows.
/// `cnorm` holds the off-diagonal column norms, computed here when
/// `normin` is 'N'. Returns `INFO`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dlatrs(
    uplo: u8,
    trans: u8,
    diag: u8,
    normin: u8,
    n: i32,
    a: *const f64,
    lda: i32,
    x: *mut f64,
    scale: &mut f64,
    cnorm: *mut f64,
) -> i32 {
    let upper = lsame(uplo, b'U');
    let notran = lsame(trans, b'N');
    let nounit = lsame(diag, b'N');
    if !upper && !lsame(uplo, b'L') {
        return -1;
    } else if !notran && !lsame(trans, b'T') && !lsame(trans, b'C') {
        return -2;
    } else if !nounit && !lsame(diag, b'U') {
        return -3;
    } else if !lsame(normin, b'Y') && !lsame(normin, b'N') {
        return -4;
    } else if n < 0 {
        return -5;
    } else if lda < n.max(1) {
        return -7;
    }
    *scale = 1.0;
    if n == 0 {
        return 0;
    }
    let smlnum = SAFMIN / PREC;
    let bignum = 1.0 / smlnum;

    if lsame(normin, b'N') {
        if upper {
            for j in 1..=n {
                v!(cnorm, j) = dasum(j - 1, pm!(a, lda, 1, j), 1);
            }
        } else {
            for j in 1..=n - 1 {
                v!(cnorm, j) = dasum(n - j, pm!(a, lda, j + 1, j), 1);
            }
            v!(cnorm, n) = 0.0;
        }
    }

    // Scale the column norms by TSCAL if the largest exceeds BIGNUM.
    let imax = idamax(n, cnorm, 1);
    let mut tmax = v!(cnorm, imax);
    let tscal;
    if tmax <= bignum {
        tscal = 1.0;
    } else if tmax <= HUGEVAL {
        tscal = 1.0 / (smlnum * tmax);
        dscal(n, tscal, cnorm, 1);
    } else {
        tmax = 0.0;
        if upper {
            for j in 2..=n {
                tmax = dlange_m_col(j - 1, pm!(a, lda, 1, j)).max(tmax);
            }
        } else {
            for j in 1..=n - 1 {
                tmax = dlange_m_col(n - j, pm!(a, lda, j + 1, j)).max(tmax);
            }
        }
        if tmax <= HUGEVAL {
            tscal = 1.0 / (smlnum * tmax);
            for j in 1..=n {
                if v!(cnorm, j) <= HUGEVAL {
                    v!(cnorm, j) *= tscal;
                } else {
                    v!(cnorm, j) = 0.0;
                    if upper {
                        for i in 1..=j - 1 {
                            v!(cnorm, j) = fma(tscal, m!(a, lda, i, j).abs(), v!(cnorm, j));
                        }
                    } else {
                        for i in j + 1..=n {
                            v!(cnorm, j) = fma(tscal, m!(a, lda, i, j).abs(), v!(cnorm, j));
                        }
                    }
                }
            }
        } else {
            dtrsv(uplo, trans, diag, n, a, lda, x, 1);
            return 0;
        }
    }

    // A bound on the size of x: the growth in the elements of x
    // (GROW), up to the largest element so far (XBND).
    let j = idamax(n, x, 1);
    let mut xmax = v!(x, j).abs();
    let mut xbnd = xmax;
    let (jfirst, jlast, jinc);
    let mut grow;
    // the trip count of DO J = JFIRST, JLAST, JINC
    let trips = |f: i32, l: i32, s: i32| ((l - f + s) / s).max(0);
    if notran {
        if upper {
            (jfirst, jlast, jinc) = (n, 1, -1);
        } else {
            (jfirst, jlast, jinc) = (1, n, 1);
        }
        'l50: {
            if tscal != 1.0 {
                grow = 0.0;
                break 'l50;
            }
            if nounit {
                grow = 1.0 / xbnd.max(smlnum);
                xbnd = grow;
                let mut j = jfirst;
                for _ in 0..trips(jfirst, jlast, jinc) {
                    if grow <= smlnum {
                        break 'l50;
                    }
                    let tjj = m!(a, lda, j, j).abs();
                    xbnd = xbnd.min(1.0f64.min(tjj) * grow);
                    if tjj + v!(cnorm, j) >= smlnum {
                        grow *= tjj / (tjj + v!(cnorm, j));
                    } else {
                        grow = 0.0;
                    }
                    j += jinc;
                }
                grow = xbnd;
            } else {
                grow = 1.0f64.min(1.0 / xbnd.max(smlnum));
                let mut j = jfirst;
                for _ in 0..trips(jfirst, jlast, jinc) {
                    if grow <= smlnum {
                        break 'l50;
                    }
                    grow *= 1.0 / (1.0 + v!(cnorm, j));
                    j += jinc;
                }
            }
        }
    } else {
        if upper {
            (jfirst, jlast, jinc) = (1, n, 1);
        } else {
            (jfirst, jlast, jinc) = (n, 1, -1);
        }
        'l80: {
            if tscal != 1.0 {
                grow = 0.0;
                break 'l80;
            }
            if nounit {
                grow = 1.0 / xbnd.max(smlnum);
                xbnd = grow;
                let mut j = jfirst;
                for _ in 0..trips(jfirst, jlast, jinc) {
                    if grow <= smlnum {
                        break 'l80;
                    }
                    let xj = 1.0 + v!(cnorm, j);
                    grow = grow.min(xbnd / xj);
                    let tjj = m!(a, lda, j, j).abs();
                    if xj > tjj {
                        xbnd *= tjj / xj;
                    }
                    j += jinc;
                }
                grow = grow.min(xbnd);
            } else {
                grow = 1.0f64.min(1.0 / xbnd.max(smlnum));
                let mut j = jfirst;
                for _ in 0..trips(jfirst, jlast, jinc) {
                    if grow <= smlnum {
                        break 'l80;
                    }
                    let xj = 1.0 + v!(cnorm, j);
                    grow /= xj;
                    j += jinc;
                }
            }
        }
    }

    if (grow * tscal) > smlnum {
        // The growth is bounded: the Level 2 BLAS solve.
        dtrsv(uplo, trans, diag, n, a, lda, x, 1);
    } else {
        if xmax > bignum {
            *scale = bignum / xmax;
            dscal(n, *scale, x, 1);
            xmax = bignum;
        }
        let mut tjjs = 0.0f64;
        if notran {
            // x := inv(A) * x
            let mut j = jfirst;
            for _ in 0..trips(jfirst, jlast, jinc) {
                let mut xj = v!(x, j).abs();
                'l100: {
                    if nounit {
                        tjjs = m!(a, lda, j, j) * tscal;
                    } else {
                        tjjs = tscal;
                        if tscal == 1.0 {
                            break 'l100;
                        }
                    }
                    let tjj = tjjs.abs();
                    if tjj > smlnum {
                        if tjj < 1.0 && xj > tjj * bignum {
                            let rec = 1.0 / xj;
                            dscal(n, rec, x, 1);
                            *scale *= rec;
                            xmax *= rec;
                        }
                        v!(x, j) /= tjjs;
                        xj = v!(x, j).abs();
                    } else if tjj > 0.0 {
                        if xj > tjj * bignum {
                            let mut rec = (tjj * bignum) / xj;
                            if v!(cnorm, j) > 1.0 {
                                rec /= v!(cnorm, j);
                            }
                            dscal(n, rec, x, 1);
                            *scale *= rec;
                            xmax *= rec;
                        }
                        v!(x, j) /= tjjs;
                        xj = v!(x, j).abs();
                    } else {
                        for i in 1..=n {
                            v!(x, i) = 0.0;
                        }
                        v!(x, j) = 1.0;
                        xj = 1.0;
                        *scale = 0.0;
                        xmax = 0.0;
                    }
                }
                // 100: scale x when the update could overflow it
                if xj > 1.0 {
                    let mut rec = 1.0 / xj;
                    if v!(cnorm, j) > (bignum - xmax) * rec {
                        rec *= 0.5;
                        dscal(n, rec, x, 1);
                        *scale *= rec;
                    }
                } else if xj * v!(cnorm, j) > (bignum - xmax) {
                    dscal(n, 0.5, x, 1);
                    *scale *= 0.5;
                }
                if upper {
                    if j > 1 {
                        daxpy(j - 1, -v!(x, j) * tscal, pm!(a, lda, 1, j), 1, x, 1);
                        let i = idamax(j - 1, x, 1);
                        xmax = v!(x, i).abs();
                    }
                } else if j < n {
                    daxpy(
                        n - j,
                        -v!(x, j) * tscal,
                        pm!(a, lda, j + 1, j),
                        1,
                        pv!(x, j + 1),
                        1,
                    );
                    let i = j + idamax(n - j, pv!(x, j + 1), 1);
                    xmax = v!(x, i).abs();
                }
                j += jinc;
            }
        } else {
            // x := inv(A') * x
            let mut j = jfirst;
            for _ in 0..trips(jfirst, jlast, jinc) {
                let mut xj = v!(x, j).abs();
                let mut uscal = tscal;
                let mut rec = 1.0 / xmax.max(1.0);
                if v!(cnorm, j) > (bignum - xj) * rec {
                    rec *= 0.5;
                    if nounit {
                        tjjs = m!(a, lda, j, j) * tscal;
                    } else {
                        tjjs = tscal;
                    }
                    let tjj = tjjs.abs();
                    if tjj > 1.0 {
                        rec = 1.0f64.min(rec * tjj);
                        uscal /= tjjs;
                    }
                    if rec < 1.0 {
                        dscal(n, rec, x, 1);
                        *scale *= rec;
                        xmax *= rec;
                    }
                }
                let mut sumj = 0.0f64;
                if uscal == 1.0 {
                    if upper {
                        sumj = ddot(j - 1, pm!(a, lda, 1, j), 1, x, 1);
                    } else if j < n {
                        sumj = ddot(n - j, pm!(a, lda, j + 1, j), 1, pv!(x, j + 1), 1);
                    }
                } else if upper {
                    for i in 1..=j - 1 {
                        sumj = fma(m!(a, lda, i, j) * uscal, v!(x, i), sumj);
                    }
                } else if j < n {
                    for i in j + 1..=n {
                        sumj = fma(m!(a, lda, i, j) * uscal, v!(x, i), sumj);
                    }
                }
                if uscal == tscal {
                    v!(x, j) -= sumj;
                    xj = v!(x, j).abs();
                    'l150: {
                        if nounit {
                            tjjs = m!(a, lda, j, j) * tscal;
                        } else {
                            tjjs = tscal;
                            if tscal == 1.0 {
                                break 'l150;
                            }
                        }
                        let tjj = tjjs.abs();
                        if tjj > smlnum {
                            if tjj < 1.0 && xj > tjj * bignum {
                                let rec = 1.0 / xj;
                                dscal(n, rec, x, 1);
                                *scale *= rec;
                                xmax *= rec;
                            }
                            v!(x, j) /= tjjs;
                        } else if tjj > 0.0 {
                            if xj > tjj * bignum {
                                let rec = (tjj * bignum) / xj;
                                dscal(n, rec, x, 1);
                                *scale *= rec;
                                xmax *= rec;
                            }
                            v!(x, j) /= tjjs;
                        } else {
                            for i in 1..=n {
                                v!(x, i) = 0.0;
                            }
                            v!(x, j) = 1.0;
                            *scale = 0.0;
                            xmax = 0.0;
                        }
                    }
                } else {
                    v!(x, j) = v!(x, j) / tjjs - sumj;
                }
                xmax = xmax.max(v!(x, j).abs());
                j += jinc;
            }
        }
        *scale /= tscal;
    }
    if tscal != 1.0 {
        dscal(n, 1.0 / tscal, cnorm, 1);
    }
    0
}

/// `DGECON`: the reciprocal of the condition number of `A` in the 1-norm
/// (`norm` '1' or 'O') or the infinity norm ('I'), from its LU factors
/// (`DGETRF`'s) and the norm `anorm` of `A` itself. `work` holds `4 n`,
/// `iwork` `n`. Returns `INFO`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dgecon(
    norm: u8,
    n: i32,
    a: *const f64,
    lda: i32,
    anorm: f64,
    rcond: &mut f64,
    work: *mut f64,
    iwork: *mut i32,
) -> i32 {
    let onenrm = norm == b'1' || lsame(norm, b'O');
    if !onenrm && !lsame(norm, b'I') {
        return -1;
    } else if n < 0 {
        return -2;
    } else if lda < n.max(1) {
        return -4;
    } else if anorm < 0.0 {
        return -5;
    }
    *rcond = 0.0;
    if n == 0 {
        *rcond = 1.0;
        return 0;
    } else if anorm == 0.0 {
        return 0;
    } else if disnan(anorm) {
        *rcond = anorm;
        return -5;
    } else if anorm > HUGEVAL {
        return -5;
    }
    let smlnum = SAFMIN;

    // Estimate the norm of inv(A).
    let mut info = 0;
    let mut ainvnm = 0.0f64;
    let mut normin = b'N';
    let kase1 = if onenrm { 1 } else { 2 };
    let mut kase = 0;
    let mut isave = [0i32; 3];
    let mut sl = 0.0f64;
    let mut su = 0.0f64;
    loop {
        dlacn2(
            n,
            pv!(work, n + 1),
            work,
            iwork,
            &mut ainvnm,
            &mut kase,
            &mut isave,
        );
        if kase == 0 {
            break;
        }
        if kase == kase1 {
            // inv(L), then inv(U); INFO is the second call's
            let _ = dlatrs(
                b'L',
                b'N',
                b'U',
                normin,
                n,
                a,
                lda,
                work,
                &mut sl,
                pv!(work, 2 * n + 1),
            );
            info = dlatrs(
                b'U',
                b'N',
                b'N',
                normin,
                n,
                a,
                lda,
                work,
                &mut su,
                pv!(work, 3 * n + 1),
            );
        } else {
            // inv(U'), then inv(L'); INFO is the second call's
            let _ = dlatrs(
                b'U',
                b'T',
                b'N',
                normin,
                n,
                a,
                lda,
                work,
                &mut su,
                pv!(work, 3 * n + 1),
            );
            info = dlatrs(
                b'L',
                b'T',
                b'U',
                normin,
                n,
                a,
                lda,
                work,
                &mut sl,
                pv!(work, 2 * n + 1),
            );
        }
        // Divide X by 1/(SL*SU) if doing so will not cause overflow.
        let scale = sl * su;
        normin = b'Y';
        if scale != 1.0 {
            let ix = idamax(n, work, 1);
            if scale < v!(work, ix).abs() * smlnum || scale == 0.0 {
                return info;
            }
            drscl(n, scale, work, 1);
        }
    }

    if ainvnm != 0.0 {
        *rcond = (1.0 / ainvnm) / anorm;
    } else {
        return 1;
    }
    if disnan(*rcond) || *rcond > HUGEVAL {
        info = 1;
    }
    info
}
