//! `DGEEV('N', 'N', ...)`: the eigenvalues of a general real matrix, as
//! R's `La_rg` computes them for `eigen(symmetric = FALSE, only.values =
//! TRUE)`. The matrix is scaled into range when its largest entry is not,
//! balanced (`DGEBAL('B')`), reduced to Hessenberg form (`DGEHRD`, blocked
//! by `DLAHR2` past `NX = 128` rows when the workspace allows) and handed to
//! `DHSEQR('E', 'N')`.

use super::auxiliary::{dlacpy, dlascl_g};
use super::blas::{daxpy, dcopy, dgemm, dgemv, dnrm2, dscal, dswap, dtrmm, dtrmv, idamax};
use super::gesdd::dlange_m;
use super::hseqr::dhseqr_en;
use super::ormtr::{dlarf1f_left, dlarf1f_right, dlarfb_lfc};
use super::sytrd::dlarfg;
use super::{disnan, PREC, SAFMIN};

/// `ILAENV(1, 'DGEHRD', ...)`, `ILAENV(2, ...)` and `ILAENV(3, ...)`.
const GEHRD_NB: i32 = 32;
const GEHRD_NBMIN: i32 = 2;
const GEHRD_NX: i32 = 128;
/// `DGEHRD`'s `NBMAX`, `LDT = NBMAX + 1` and `TSIZE = LDT * NBMAX`.
const NBMAX: i32 = 64;
const LDT: i32 = NBMAX + 1;
const TSIZE: i32 = LDT * NBMAX;

/// `DGEBAL('B', ...)`: permutes `a` to isolate eigenvalues in rows and
/// columns outside `ilo..ihi` and scales the rest by powers of 2 to make
/// the row and column norms close, recording both in `scale`. Returns
/// `INFO`: -3 when a norm is NaN, which `XERBLA` reports.
pub(crate) unsafe fn dgebal_b(
    n: i32,
    a: *mut f64,
    lda: i32,
    ilo: &mut i32,
    ihi: &mut i32,
    scale: *mut f64,
) -> i32 {
    const SCLFAC: f64 = 2.0;
    const FACTOR: f64 = 0.95;
    // Quick returns.
    if n == 0 {
        *ilo = 1;
        *ihi = 0;
        return 0;
    }
    // Permutation to isolate eigenvalues if possible.
    let mut k = 1;
    let mut l = n;
    // Row and column exchange.
    let mut noconv = true;
    while noconv {
        // Search for rows isolating an eigenvalue and push them down.
        noconv = false;
        let ltrip = l;
        for i in (1..=ltrip).rev() {
            let mut canswap = true;
            for j in 1..=l {
                if i != j && m!(a, lda, i, j) != 0.0 {
                    canswap = false;
                    break;
                }
            }
            if canswap {
                v!(scale, l) = i as f64;
                if i != l {
                    dswap(l, pm!(a, lda, 1, i), 1, pm!(a, lda, 1, l), 1);
                    dswap(n - k + 1, pm!(a, lda, i, k), lda, pm!(a, lda, l, k), lda);
                }
                noconv = true;
                if l == 1 {
                    *ilo = 1;
                    *ihi = 1;
                    return 0;
                }
                l -= 1;
            }
        }
    }
    noconv = true;
    while noconv {
        // Search for columns isolating an eigenvalue and push them left.
        noconv = false;
        let (kstart, ltrip) = (k, l);
        for j in kstart..=ltrip {
            let mut canswap = true;
            for i in k..=l {
                if i != j && m!(a, lda, i, j) != 0.0 {
                    canswap = false;
                    break;
                }
            }
            if canswap {
                v!(scale, k) = j as f64;
                if j != k {
                    dswap(l, pm!(a, lda, 1, j), 1, pm!(a, lda, 1, k), 1);
                    dswap(n - k + 1, pm!(a, lda, j, k), lda, pm!(a, lda, k, k), lda);
                }
                noconv = true;
                k += 1;
            }
        }
    }
    // Initialize SCALE for non-permuted submatrix.
    for i in k..=l {
        v!(scale, i) = 1.0;
    }
    // Balance the submatrix in rows K to L.
    //
    // Iterative loop for norm reduction.
    let sfmin1 = SAFMIN / PREC;
    let sfmax1 = 1.0 / sfmin1;
    let sfmin2 = sfmin1 * SCLFAC;
    let sfmax2 = 1.0 / sfmin2;
    noconv = true;
    while noconv {
        noconv = false;
        for i in k..=l {
            let mut c = dnrm2(l - k + 1, pm!(a, lda, k, i), 1);
            let mut r = dnrm2(l - k + 1, pm!(a, lda, i, k), lda);
            let ica = idamax(l, pm!(a, lda, 1, i), 1);
            let mut ca = m!(a, lda, ica, i).abs();
            let ira = idamax(n - k + 1, pm!(a, lda, i, k), lda);
            let mut ra = m!(a, lda, i, ira + k - 1).abs();
            // Guard against zero C or R due to underflow.
            if c == 0.0 || r == 0.0 {
                continue;
            }
            // Exit if NaN to avoid infinite loop
            if disnan(c + ca + r + ra) {
                return -3;
            }
            let mut g = r / SCLFAC;
            let mut f: f64 = 1.0;
            let s = c + r;
            while c < g && f.max(c).max(ca) < sfmax2 && r.min(g).min(ra) > sfmin2 {
                f *= SCLFAC;
                c *= SCLFAC;
                ca *= SCLFAC;
                r /= SCLFAC;
                g /= SCLFAC;
                ra /= SCLFAC;
            }
            g = c / SCLFAC;
            while g >= r && r.max(ra) < sfmax2 && f.min(c).min(g).min(ca) > sfmin2 {
                f /= SCLFAC;
                c /= SCLFAC;
                g /= SCLFAC;
                ca /= SCLFAC;
                r *= SCLFAC;
                ra *= SCLFAC;
            }
            // Now balance.
            if (c + r) >= FACTOR * s {
                continue;
            }
            if f < 1.0 && v!(scale, i) < 1.0 {
                if f * v!(scale, i) <= sfmin1 {
                    continue;
                }
            }
            if f > 1.0 && v!(scale, i) > 1.0 {
                if v!(scale, i) >= sfmax1 / f {
                    continue;
                }
            }
            g = 1.0 / f;
            v!(scale, i) *= f;
            noconv = true;
            dscal(n - k + 1, g, pm!(a, lda, i, k), lda);
            dscal(l, f, pm!(a, lda, 1, i), 1);
        }
    }
    *ilo = k;
    *ihi = l;
    0
}

/// `DGEHD2`: unblocked reduction of rows and columns `ilo..ihi` of `a` to
/// upper Hessenberg form, the reflectors below the subdiagonal and their
/// scalars in `tau`. `work` holds `n` doubles.
pub(crate) unsafe fn dgehd2(
    n: i32,
    ilo: i32,
    ihi: i32,
    a: *mut f64,
    lda: i32,
    tau: *mut f64,
    work: *mut f64,
) {
    for i in ilo..=ihi - 1 {
        // Compute elementary reflector H(i) to annihilate A(i+2:ihi,i)
        v!(tau, i) = dlarfg(
            ihi - i,
            pm!(a, lda, i + 1, i),
            pm!(a, lda, (i + 2).min(n), i),
            1,
        );
        // Apply H(i) to A(1:ihi,i+1:ihi) from the right
        dlarf1f_right(
            ihi,
            ihi - i,
            pm!(a, lda, i + 1, i),
            1,
            v!(tau, i),
            pm!(a, lda, 1, i + 1),
            lda,
            work,
        );
        // Apply H(i) to A(i+1:ihi,i+1:n) from the left
        dlarf1f_left(
            ihi - i,
            n - i,
            pm!(a, lda, i + 1, i),
            1,
            v!(tau, i),
            pm!(a, lda, i + 1, i + 1),
            lda,
            work,
        );
    }
}

/// `DLAHR2`: reduces the first `nb` columns of the `n`-by-(`n - k + 1`)
/// general `a` so that elements below the `k`-th subdiagonal are zero,
/// returning the block reflector's upper triangular `T` and `Y = A V T`.
#[allow(clippy::too_many_arguments)]
unsafe fn dlahr2(
    n: i32,
    k: i32,
    nb: i32,
    a: *mut f64,
    lda: i32,
    tau: *mut f64,
    t: *mut f64,
    ldt: i32,
    y: *mut f64,
    ldy: i32,
) {
    // Quick return if possible
    if n <= 1 {
        return;
    }
    let mut ei = 0.0;
    for i in 1..=nb {
        if i > 1 {
            // Update A(K+1:N,I)
            //
            // Update I-th column of A - Y * V**T
            dgemv(
                b'N',
                n - k,
                i - 1,
                -1.0,
                pm!(y, ldy, k + 1, 1),
                ldy,
                pm!(a, lda, k + i - 1, 1),
                lda,
                1.0,
                pm!(a, lda, k + 1, i),
                1,
            );
            // Apply I - V * T**T * V**T to this column (call it b) from the
            // left, using the last column of T as workspace
            //
            // Let  V = ( V1 )   and   b = ( b1 )   (first I-1 rows)
            //          ( V2 )             ( b2 )
            //
            // where V1 is unit lower triangular
            //
            // w := V1**T * b1
            dcopy(i - 1, pm!(a, lda, k + 1, i), 1, pm!(t, ldt, 1, nb), 1);
            dtrmv(
                b'L',
                b'T',
                b'U',
                i - 1,
                pm!(a, lda, k + 1, 1),
                lda,
                pm!(t, ldt, 1, nb),
                1,
            );
            // w := w + V2**T * b2
            dgemv(
                b'T',
                n - k - i + 1,
                i - 1,
                1.0,
                pm!(a, lda, k + i, 1),
                lda,
                pm!(a, lda, k + i, i),
                1,
                1.0,
                pm!(t, ldt, 1, nb),
                1,
            );
            // w := T**T * w
            dtrmv(b'U', b'T', b'N', i - 1, t, ldt, pm!(t, ldt, 1, nb), 1);
            // b2 := b2 - V2*w
            dgemv(
                b'N',
                n - k - i + 1,
                i - 1,
                -1.0,
                pm!(a, lda, k + i, 1),
                lda,
                pm!(t, ldt, 1, nb),
                1,
                1.0,
                pm!(a, lda, k + i, i),
                1,
            );
            // b1 := b1 - V1*w
            dtrmv(
                b'L',
                b'N',
                b'U',
                i - 1,
                pm!(a, lda, k + 1, 1),
                lda,
                pm!(t, ldt, 1, nb),
                1,
            );
            daxpy(i - 1, -1.0, pm!(t, ldt, 1, nb), 1, pm!(a, lda, k + 1, i), 1);
            m!(a, lda, k + i - 1, i - 1) = ei;
        }
        // Generate the elementary reflector H(I) to annihilate
        // A(K+I+1:N,I)
        v!(tau, i) = dlarfg(
            n - k - i + 1,
            pm!(a, lda, k + i, i),
            pm!(a, lda, (k + i + 1).min(n), i),
            1,
        );
        ei = m!(a, lda, k + i, i);
        m!(a, lda, k + i, i) = 1.0;
        // Compute  Y(K+1:N,I)
        dgemv(
            b'N',
            n - k,
            n - k - i + 1,
            1.0,
            pm!(a, lda, k + 1, i + 1),
            lda,
            pm!(a, lda, k + i, i),
            1,
            0.0,
            pm!(y, ldy, k + 1, i),
            1,
        );
        dgemv(
            b'T',
            n - k - i + 1,
            i - 1,
            1.0,
            pm!(a, lda, k + i, 1),
            lda,
            pm!(a, lda, k + i, i),
            1,
            0.0,
            pm!(t, ldt, 1, i),
            1,
        );
        dgemv(
            b'N',
            n - k,
            i - 1,
            -1.0,
            pm!(y, ldy, k + 1, 1),
            ldy,
            pm!(t, ldt, 1, i),
            1,
            1.0,
            pm!(y, ldy, k + 1, i),
            1,
        );
        dscal(n - k, v!(tau, i), pm!(y, ldy, k + 1, i), 1);
        // Compute T(1:I,I)
        dscal(i - 1, -v!(tau, i), pm!(t, ldt, 1, i), 1);
        dtrmv(b'U', b'N', b'N', i - 1, t, ldt, pm!(t, ldt, 1, i), 1);
        m!(t, ldt, i, i) = v!(tau, i);
    }
    m!(a, lda, k + nb, nb) = ei;
    // Compute Y(1:K,1:NB)
    dlacpy(b'A', k, nb, pm!(a, lda, 1, 2), lda, y, ldy);
    dtrmm(
        b'R',
        b'L',
        b'N',
        b'U',
        k,
        nb,
        1.0,
        pm!(a, lda, k + 1, 1),
        lda,
        y,
        ldy,
    );
    if n > k + nb {
        dgemm(
            b'N',
            b'N',
            k,
            nb,
            n - k - nb,
            1.0,
            pm!(a, lda, 1, 2 + nb),
            lda,
            pm!(a, lda, k + 1 + nb, 1),
            lda,
            1.0,
            y,
            ldy,
        );
    }
    dtrmm(b'R', b'U', b'N', b'N', k, nb, 1.0, t, ldt, y, ldy);
}

/// `DGEHRD`: reduction of rows and columns `ilo..ihi` of `a` to upper
/// Hessenberg form, blocked by `DLAHR2` while more than `NX` columns remain
/// and the workspace allows `NB >= NBMIN` (`NB = (lwork - TSIZE) / n` when
/// `lwork` is short of the optimal size), the rest by `DGEHD2`. With
/// `lwork = -1` only the workspace query runs, into `work(1)`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dgehrd(
    n: i32,
    ilo: i32,
    ihi: i32,
    a: *mut f64,
    lda: i32,
    tau: *mut f64,
    work: *mut f64,
    lwork: i32,
) {
    let nh = ihi - ilo + 1;
    // Compute the workspace requirements
    let lwkopt = if nh <= 1 {
        1
    } else {
        n * NBMAX.min(GEHRD_NB) + TSIZE
    };
    v!(work, 1) = lwkopt as f64;
    if lwork == -1 {
        return;
    }
    // Set elements 1:ILO-1 and IHI:N-1 of TAU to zero
    for i in 1..=ilo - 1 {
        v!(tau, i) = 0.0;
    }
    for i in 1.max(ihi)..=n - 1 {
        v!(tau, i) = 0.0;
    }
    // Quick return if possible
    if nh <= 1 {
        v!(work, 1) = 1.0;
        return;
    }
    // Determine the block size
    let mut nb = NBMAX.min(GEHRD_NB);
    let mut nbmin = 2;
    let mut nx = 0;
    if nb > 1 && nb < nh {
        // Determine when to cross over from blocked to unblocked code (last
        // block is always handled by unblocked code)
        nx = nb.max(GEHRD_NX);
        if nx < nh {
            // Determine if workspace is large enough for blocked code
            if lwork < lwkopt {
                // Not enough workspace to use optimal NB:  determine the
                // minimum value of NB, and reduce NB or force use of
                // unblocked code
                nbmin = 2.max(GEHRD_NBMIN);
                if lwork >= n * nbmin + TSIZE {
                    nb = (lwork - TSIZE) / n;
                } else {
                    nb = 1;
                }
            }
        }
    }
    let ldwork = n;
    let mut i;
    if nb < nbmin || nb >= nh {
        // Use unblocked code below
        i = ilo;
    } else {
        // Use blocked code
        let iwt = 1 + n * nb;
        i = ilo;
        while i <= ihi - 1 - nx {
            let ib = nb.min(ihi - i);
            // Reduce columns i:i+ib-1 to Hessenberg form, returning the
            // matrices V and T of the block reflector H = I - V*T*V**T
            // which performs the reduction, and also the matrix Y = A*V*T
            dlahr2(
                ihi,
                i,
                ib,
                pm!(a, lda, 1, i),
                lda,
                pv!(tau, i),
                pv!(work, iwt),
                LDT,
                work,
                ldwork,
            );
            // Apply the block reflector H to A(1:ihi,i+ib:ihi) from the
            // right, computing  A := A - Y * V**T. V(i+ib,ib-1) must be set
            // to 1
            let ei = m!(a, lda, i + ib, i + ib - 1);
            m!(a, lda, i + ib, i + ib - 1) = 1.0;
            dgemm(
                b'N',
                b'T',
                ihi,
                ihi - i - ib + 1,
                ib,
                -1.0,
                work,
                ldwork,
                pm!(a, lda, i + ib, i),
                lda,
                1.0,
                pm!(a, lda, 1, i + ib),
                lda,
            );
            m!(a, lda, i + ib, i + ib - 1) = ei;
            // Apply the block reflector H to A(1:i,i+1:i+ib-1) from the
            // right
            dtrmm(
                b'R',
                b'L',
                b'T',
                b'U',
                i,
                ib - 1,
                1.0,
                pm!(a, lda, i + 1, i),
                lda,
                work,
                ldwork,
            );
            for j in 0..=ib - 2 {
                daxpy(
                    i,
                    -1.0,
                    pv!(work, ldwork * j + 1),
                    1,
                    pm!(a, lda, 1, i + j + 1),
                    1,
                );
            }
            // Apply the block reflector H to A(i+1:ihi,i+ib:n) from the
            // left
            dlarfb_lfc(
                b'T',
                ihi - i,
                n - i - ib + 1,
                ib,
                pm!(a, lda, i + 1, i),
                lda,
                pv!(work, iwt),
                LDT,
                pm!(a, lda, i + 1, i + ib),
                lda,
                work,
                ldwork,
            );
            i += nb;
        }
    }
    // Use unblocked code to reduce the rest of the matrix
    dgehd2(n, i, ihi, a, lda, tau, work);
    v!(work, 1) = lwkopt as f64;
}

/// `DGEEV('N', 'N', ...)`: the eigenvalues of the `n`-by-`n` `a` into
/// `wr` (real parts) and `wi` (imaginary parts, complex conjugate pairs
/// adjacent, the positive one first). `a` is overwritten. With
/// `lwork = -1` only the workspace query runs, into `work(1)`. Returns
/// `INFO`: 0; `i > 0` when the QR algorithm failed and only `wr(i+1:n)`,
/// `wi(i+1:n)` converged; -3 when `DGEBAL` met a NaN norm.
pub(crate) unsafe fn dgeev_nn(
    n: i32,
    a: *mut f64,
    lda: i32,
    wr: *mut f64,
    wi: *mut f64,
    work: *mut f64,
    lwork: i32,
) -> i32 {
    // Compute workspace
    if n == 0 {
        v!(work, 1) = 1.0;
        return 0;
    }
    let mut maxwrk = 2 * n + n * GEHRD_NB;
    let minwrk = 3 * n;
    dhseqr_en(n, 1, n, a, lda, wr, wi, work, -1);
    let hswork = v!(work, 1) as i32;
    maxwrk = maxwrk.max(n + 1).max(n + hswork);
    maxwrk = maxwrk.max(minwrk);
    v!(work, 1) = maxwrk as f64;
    if lwork == -1 {
        return 0;
    }
    // Get machine constants
    let eps = PREC;
    let mut smlnum = SAFMIN;
    smlnum = smlnum.sqrt() / eps;
    let bignum = 1.0 / smlnum;
    // Scale A if max element outside range [SMLNUM,BIGNUM]
    let anrm = dlange_m(n, n, a, lda);
    let mut scalea = false;
    let mut cscale = 0.0;
    if anrm > 0.0 && anrm < smlnum {
        scalea = true;
        cscale = smlnum;
    } else if anrm > bignum {
        scalea = true;
        cscale = bignum;
    }
    if scalea {
        dlascl_g(anrm, cscale, n, n, a, lda);
    }
    // Balance the matrix
    let ibal = 1;
    let mut ilo = 0;
    let mut ihi = 0;
    let ierr = dgebal_b(n, a, lda, &mut ilo, &mut ihi, pv!(work, ibal));
    if ierr != 0 {
        return ierr;
    }
    // Reduce to upper Hessenberg form
    let itau = ibal + n;
    let mut iwrk = itau + n;
    dgehrd(
        n,
        ilo,
        ihi,
        a,
        lda,
        pv!(work, itau),
        pv!(work, iwrk),
        lwork - iwrk + 1,
    );
    // Compute eigenvalues only
    iwrk = itau;
    let info = dhseqr_en(
        n,
        ilo,
        ihi,
        a,
        lda,
        wr,
        wi,
        pv!(work, iwrk),
        lwork - iwrk + 1,
    );
    // Undo scaling if necessary
    if scalea {
        dlascl_g(
            cscale,
            anrm,
            n - info,
            1,
            pv!(wr, info + 1),
            (n - info).max(1),
        );
        dlascl_g(
            cscale,
            anrm,
            n - info,
            1,
            pv!(wi, info + 1),
            (n - info).max(1),
        );
        if info > 0 {
            dlascl_g(cscale, anrm, ilo - 1, 1, wr, n);
            dlascl_g(cscale, anrm, ilo - 1, 1, wi, n);
        }
    }
    info
}
