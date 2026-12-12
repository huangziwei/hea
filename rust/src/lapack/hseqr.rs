//! `DHSEQR('E', 'N', ...)`: the eigenvalues of an upper Hessenberg matrix,
//! as `DGEEV` computes them without eigenvectors. Up to `NMIN = 75` rows it
//! is `DLAHQR`'s double-shift QR; past that, `DLAQR0`'s small-bulge
//! multishift sweeps (`DLAQR5`) with aggressive early deflation (`DLAQR3`,
//! which reorders the deflation window's Schur form with `DTREXC`), the
//! window and the shifts computed by `DLAQR4` (`DLAQR0` with `DLAQR2`'s
//! deflation, which never recurses) once they pass `NMIN` rows.

use super::auxiliary::{dlacpy, dlapy2, dlartg, dlaset};
use super::blas::{dcopy, dgemm, drot, dswap, idamax};
use super::geev::dgehrd;
use super::gesdd::dlange_m;
use super::ormtr::{dlarf1f_left, dlarf1f_right, dormhr_rn, dormhr_rn_lwork};
use super::sytrd::dlarfg;
use super::{fma, sign, PREC, SAFMIN};

/// `IPARMQ(12, ...)`: `NMIN`, the order up to which `DHSEQR`, `DLAQR0` and
/// `DLAQR3` hand a matrix to `DLAHQR`.
const NMIN: i32 = 75;
/// `IPARMQ(14, ...)`: `NIBBLE`, the percentage of deflations in a window
/// below which a multishift sweep still runs.
const NIBBLE: i32 = 14;
/// `IPARMQ`'s `KNWSWP`, `KACMIN` and `K22MIN`.
const KNWSWP: i32 = 500;
const KACMIN: i32 = 14;
const K22MIN: i32 = 14;
/// `DLAQR0`'s and `DHSEQR`'s `NTINY`, `DLAQR0`'s `KEXNW` and `KEXSH`.
const NTINY: i32 = 15;
const KEXNW: i32 = 5;
const KEXSH0: i32 = 6;
/// `DHSEQR`'s `NL`: the order of the copy `DLAQR0` gets when `DLAHQR` fails
/// on a smaller matrix.
const NL: i32 = 49;

/// `IPARMQ`'s `NS` for an active block of `nh` rows. The logarithm is
/// `REAL` arithmetic, as in the Fortran.
fn iparmq_ns(nh: i32) -> i32 {
    let mut ns = 2;
    if nh >= 30 {
        ns = 4;
    }
    if nh >= 60 {
        ns = 10;
    }
    if nh >= 150 {
        let l = ((nh as f32).ln() / 2.0f32.ln()).round() as i32;
        ns = 10.max(nh / l);
    }
    if nh >= 590 {
        ns = 64;
    }
    if nh >= 3000 {
        ns = 128;
    }
    if nh >= 6000 {
        ns = 256;
    }
    2.max(ns - ns % 2)
}

/// `IPARMQ(13, ...)`: the deflation window size.
fn iparmq_nw(nh: i32) -> i32 {
    let ns = iparmq_ns(nh);
    if nh <= KNWSWP {
        ns
    } else {
        3 * ns / 2
    }
}

/// `IPARMQ(16, 'DLAQRn', ...)`: `KACC22`.
fn iparmq_kacc22(nh: i32) -> i32 {
    let ns = iparmq_ns(nh);
    let mut k = 0;
    if ns >= KACMIN {
        k = 1;
    }
    if ns >= K22MIN {
        k = 2;
    }
    k
}

/// `DLANV2`: the Schur factorization of the real 2-by-2 nonsymmetric
/// matrix `[a b; c d]` in standardized form, overwriting `a`, `b`, `c` and
/// `d`. Returns `(rt1r, rt1i, rt2r, rt2i, cs, sn)`.
pub(crate) fn dlanv2(
    a: &mut f64,
    b: &mut f64,
    c: &mut f64,
    d: &mut f64,
) -> (f64, f64, f64, f64, f64, f64) {
    const MULTPL: f64 = 4.0;
    let eps = PREC;
    let safmn2 = 2.0f64.powi(((SAFMIN / eps).ln() / 2.0f64.ln() / 2.0) as i32);
    let safmx2 = 1.0 / safmn2;
    let mut cs;
    let mut sn;
    if *c == 0.0 {
        cs = 1.0;
        sn = 0.0;
    } else if *b == 0.0 {
        // Swap rows and columns
        cs = 0.0;
        sn = 1.0;
        std::mem::swap(a, d);
        *b = -*c;
        *c = 0.0;
    } else if (*a - *d) == 0.0 && sign(1.0, *b) != sign(1.0, *c) {
        cs = 1.0;
        sn = 0.0;
    } else {
        let mut temp = *a - *d;
        let mut p = 0.5 * temp;
        let bcmax = b.abs().max(c.abs());
        let bcmis = b.abs().min(c.abs()) * sign(1.0, *b) * sign(1.0, *c);
        let mut scale = p.abs().max(bcmax);
        let mut z = fma(p / scale, p, (bcmax / scale) * bcmis);
        // If Z is of the order of the machine accuracy, postpone the
        // decision on the nature of eigenvalues
        if z >= MULTPL * eps {
            // Real eigenvalues. Compute A and D.
            z = p + sign(scale.sqrt() * z.sqrt(), p);
            *a = *d + z;
            *d = fma(-(bcmax / z), bcmis, *d);
            // Compute B and the rotation matrix
            let tau = dlapy2(*c, z);
            cs = z / tau;
            sn = *c / tau;
            *b -= *c;
            *c = 0.0;
        } else {
            // Complex eigenvalues, or real (almost) equal eigenvalues.
            // Make diagonal elements equal.
            let mut count = 0;
            let mut sigma = *b + *c;
            loop {
                count += 1;
                scale = temp.abs().max(sigma.abs());
                if scale >= safmx2 {
                    sigma *= safmn2;
                    temp *= safmn2;
                    if count <= 20 {
                        continue;
                    }
                }
                if scale <= safmn2 {
                    sigma *= safmx2;
                    temp *= safmx2;
                    if count <= 20 {
                        continue;
                    }
                }
                break;
            }
            p = 0.5 * temp;
            let mut tau = dlapy2(sigma, temp);
            cs = (0.5 * (1.0 + sigma.abs() / tau)).sqrt();
            sn = -(p / (tau * cs)) * sign(1.0, sigma);
            // Compute [ AA  BB ] = [ A  B ] [ CS -SN ]
            //         [ CC  DD ]   [ C  D ] [ SN  CS ]
            let aa = fma(cs, *a, sn * *b);
            let bb = fma(cs, *b, -(sn * *a));
            let cc = fma(cs, *c, sn * *d);
            let dd = fma(cs, *d, -(sn * *c));
            // Compute [ A  B ] = [ CS  SN ] [ AA  BB ]
            //         [ C  D ]   [-SN  CS ] [ CC  DD ]
            *a = fma(cs, aa, sn * cc);
            *b = (bb * cs) + (dd * sn);
            *c = -(aa * sn) + (cc * cs);
            *d = fma(cs, dd, -(sn * bb));
            temp = 0.5 * (*a + *d);
            *a = temp;
            *d = temp;
            if *c != 0.0 {
                if *b != 0.0 {
                    if sign(1.0, *b) == sign(1.0, *c) {
                        // Real eigenvalues: reduce to upper triangular form
                        let sab = b.abs().sqrt();
                        let sac = c.abs().sqrt();
                        p = sign(sab * sac, *c);
                        tau = 1.0 / (*b + *c).abs().sqrt();
                        *a = temp + p;
                        *d = temp - p;
                        *b -= *c;
                        *c = 0.0;
                        let cs1 = sab * tau;
                        let sn1 = sac * tau;
                        temp = fma(cs, cs1, -(sn * sn1));
                        sn = fma(cs, sn1, sn * cs1);
                        cs = temp;
                    }
                } else {
                    *b = -*c;
                    *c = 0.0;
                    temp = cs;
                    cs = -sn;
                    sn = temp;
                }
            }
        }
    }
    // Store eigenvalues in (RT1R,RT1I) and (RT2R,RT2I).
    let rt1r = *a;
    let rt2r = *d;
    let (rt1i, rt2i) = if *c == 0.0 {
        (0.0, 0.0)
    } else {
        let r = b.abs().sqrt() * c.abs().sqrt();
        (r, -r)
    };
    (rt1r, rt1i, rt2r, rt2i, cs, sn)
}

/// `DLANV2` on four entries of a matrix, the eigenvalues into
/// `(wr1, wi1)` and `(wr2, wi2)`. Returns `(cs, sn)`.
#[allow(clippy::too_many_arguments)]
unsafe fn dlanv2_at(
    a: *mut f64,
    b: *mut f64,
    c: *mut f64,
    d: *mut f64,
    wr1: *mut f64,
    wi1: *mut f64,
    wr2: *mut f64,
    wi2: *mut f64,
) -> (f64, f64) {
    let (rt1r, rt1i, rt2r, rt2i, cs, sn) = dlanv2(&mut *a, &mut *b, &mut *c, &mut *d);
    *wr1 = rt1r;
    *wi1 = rt1i;
    *wr2 = rt2r;
    *wi2 = rt2i;
    (cs, sn)
}

/// Three doubles on a 16-byte boundary, where gfortran puts a local
/// `DOUBLE PRECISION V( 3 )`.
#[repr(C, align(16))]
struct Local3([f64; 3]);

/// `DLAHQR`: the eigenvalues of the Hessenberg submatrix in rows and
/// columns `ilo..ihi` of `h` by the double-shift QR algorithm, into `wr`,
/// `wi`; with `wantt` the Schur form in `h`, with `wantz` the rotations
/// applied to rows `iloz..ihiz` of `z`. Returns `INFO`: 0, or the `i` above
/// which the eigenvalues converged when it ran out of iterations.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dlahqr(
    wantt: bool,
    wantz: bool,
    n: i32,
    ilo: i32,
    ihi: i32,
    h: *mut f64,
    ldh: i32,
    wr: *mut f64,
    wi: *mut f64,
    iloz: i32,
    ihiz: i32,
    z: *mut f64,
    ldz: i32,
) -> i32 {
    const DAT1: f64 = 3.0 / 4.0;
    const DAT2: f64 = -0.4375;
    const KEXSH: i32 = 10;
    let mut vbuf = Local3([0.0; 3]);
    let v = vbuf.0.as_mut_ptr();
    if n == 0 {
        return 0;
    }
    if ilo == ihi {
        v!(wr, ilo) = m!(h, ldh, ilo, ilo);
        v!(wi, ilo) = 0.0;
        return 0;
    }
    // ==== clear out the trash ====
    for j in ilo..=ihi - 3 {
        m!(h, ldh, j + 2, j) = 0.0;
        m!(h, ldh, j + 3, j) = 0.0;
    }
    if ilo <= ihi - 2 {
        m!(h, ldh, ihi, ihi - 2) = 0.0;
    }
    let nh = ihi - ilo + 1;
    let nz = ihiz - iloz + 1;
    // Set machine-dependent constants for the stopping criterion.
    let ulp = PREC;
    let smlnum = SAFMIN * (nh as f64 / ulp);
    // I1 and I2 are the indices of the first row and last column of H to
    // which transformations must be applied. If eigenvalues only are being
    // computed, I1 and I2 are set inside the main loop.
    let mut i1 = 0;
    let mut i2 = 0;
    if wantt {
        i1 = 1;
        i2 = n;
    }
    // ITMAX is the total number of QR iterations allowed.
    let itmax = 30 * 10.max(nh);
    // KDEFL counts the number of iterations since a deflation
    let mut kdefl = 0;
    // The main loop begins here. I is the loop index and decreases from
    // IHI to ILO in steps of 1 or 2.
    let mut i = ihi;
    loop {
        let mut l = ilo;
        if i < ilo {
            return 0;
        }
        // Perform QR iterations on rows and columns ILO to I until a
        // submatrix of order 1 or 2 splits off at the bottom because a
        // subdiagonal element has become negligible.
        let mut its = 0;
        while its <= itmax {
            // Look for a single small subdiagonal element.
            let mut k = i;
            while k >= l + 1 {
                if m!(h, ldh, k, k - 1).abs() <= smlnum {
                    break;
                }
                let mut tst = m!(h, ldh, k - 1, k - 1).abs() + m!(h, ldh, k, k).abs();
                if tst == 0.0 {
                    if k - 2 >= ilo {
                        tst += m!(h, ldh, k - 1, k - 2).abs();
                    }
                    if k + 1 <= ihi {
                        tst += m!(h, ldh, k + 1, k).abs();
                    }
                }
                // ==== The following is a conservative small subdiagonal
                // .    deflation  criterion due to Ahues & Kressner (2004).
                // .    It has better mathematical foundation and improves
                // .    accuracy in some cases.  ====
                if m!(h, ldh, k, k - 1).abs() <= ulp * tst {
                    let ab = m!(h, ldh, k, k - 1).abs().max(m!(h, ldh, k - 1, k).abs());
                    let ba = m!(h, ldh, k, k - 1).abs().min(m!(h, ldh, k - 1, k).abs());
                    let aa = m!(h, ldh, k, k)
                        .abs()
                        .max((m!(h, ldh, k - 1, k - 1) - m!(h, ldh, k, k)).abs());
                    let bb = m!(h, ldh, k, k)
                        .abs()
                        .min((m!(h, ldh, k - 1, k - 1) - m!(h, ldh, k, k)).abs());
                    let s = aa + ab;
                    if ba * (ab / s) <= smlnum.max(ulp * (bb * (aa / s))) {
                        break;
                    }
                }
                k -= 1;
            }
            l = k;
            if l > ilo {
                // H(L,L-1) is negligible
                m!(h, ldh, l, l - 1) = 0.0;
            }
            // Exit from loop if a submatrix of order 1 or 2 has split off.
            if l >= i - 1 {
                break;
            }
            kdefl += 1;
            // Now the active submatrix is in rows and columns L to I. If
            // eigenvalues only are being computed, only the active
            // submatrix need be transformed.
            if !wantt {
                i1 = l;
                i2 = i;
            }
            let (mut h11, mut h12, mut h21, mut h22);
            if kdefl % (2 * KEXSH) == 0 {
                // Exceptional shift.
                let s = m!(h, ldh, i, i - 1).abs() + m!(h, ldh, i - 1, i - 2).abs();
                h11 = fma(s, DAT1, m!(h, ldh, i, i));
                h12 = DAT2 * s;
                h21 = s;
                h22 = h11;
            } else if kdefl % KEXSH == 0 {
                // Exceptional shift.
                let s = m!(h, ldh, l + 1, l).abs() + m!(h, ldh, l + 2, l + 1).abs();
                h11 = fma(s, DAT1, m!(h, ldh, l, l));
                h12 = DAT2 * s;
                h21 = s;
                h22 = h11;
            } else {
                // Prepare to use Francis' double shift (i.e. 2nd degree
                // generalized Rayleigh quotient)
                h11 = m!(h, ldh, i - 1, i - 1);
                h21 = m!(h, ldh, i, i - 1);
                h12 = m!(h, ldh, i - 1, i);
                h22 = m!(h, ldh, i, i);
            }
            let s = h11.abs() + h12.abs() + h21.abs() + h22.abs();
            let (rt1r, rt1i, rt2r, rt2i);
            if s == 0.0 {
                rt1r = 0.0;
                rt1i = 0.0;
                rt2r = 0.0;
                rt2i = 0.0;
            } else {
                h11 /= s;
                h21 /= s;
                h12 /= s;
                h22 /= s;
                let tr = (h11 + h22) / 2.0;
                let det = fma(h11 - tr, h22 - tr, -(h21 * h12));
                let rtdisc = det.abs().sqrt();
                if det >= 0.0 {
                    // ==== complex conjugate shifts ====
                    rt1r = tr * s;
                    rt2r = rt1r;
                    rt1i = rtdisc * s;
                    rt2i = -rt1i;
                } else {
                    // ==== real shifts (use only one of them)  ====
                    let r1 = tr + rtdisc;
                    let r2 = tr - rtdisc;
                    if (r1 - h22).abs() <= (r2 - h22).abs() {
                        rt1r = r1 * s;
                        rt2r = rt1r;
                    } else {
                        rt2r = r2 * s;
                        rt1r = rt2r;
                    }
                    rt1i = 0.0;
                    rt2i = 0.0;
                }
            }
            // Look for two consecutive small subdiagonal elements.
            let mut mm = i - 2;
            loop {
                // Determine the effect of starting the double-shift QR
                // iteration at row M, and see if this would make H(M,M-1)
                // negligible.  (The following uses scaling to avoid
                // overflows and most underflows.)
                let h21s0 = m!(h, ldh, mm + 1, mm);
                let s = (m!(h, ldh, mm, mm) - rt2r).abs() + rt2i.abs() + h21s0.abs();
                let h21s = m!(h, ldh, mm + 1, mm) / s;
                v!(v, 1) = fma(
                    -(rt2i / s),
                    rt1i,
                    fma(
                        m!(h, ldh, mm, mm + 1),
                        h21s,
                        (m!(h, ldh, mm, mm) - rt1r) * ((m!(h, ldh, mm, mm) - rt2r) / s),
                    ),
                );
                v!(v, 2) = h21s * (m!(h, ldh, mm, mm) + m!(h, ldh, mm + 1, mm + 1) - rt1r - rt2r);
                v!(v, 3) = h21s * m!(h, ldh, mm + 2, mm + 1);
                let s = v!(v, 1).abs() + v!(v, 2).abs() + v!(v, 3).abs();
                v!(v, 1) /= s;
                v!(v, 2) /= s;
                v!(v, 3) /= s;
                if mm == l {
                    break;
                }
                let h00 = m!(h, ldh, mm, mm - 1).abs() * (v!(v, 2).abs() + v!(v, 3).abs());
                let h01 = ulp
                    * v!(v, 1).abs()
                    * (m!(h, ldh, mm - 1, mm - 1).abs()
                        + m!(h, ldh, mm, mm).abs()
                        + m!(h, ldh, mm + 1, mm + 1).abs());
                if h00 <= h01 {
                    break;
                }
                mm -= 1;
            }
            // Double-shift QR step
            for k in mm..=i - 1 {
                // The first iteration of this loop determines a reflection
                // G from the vector V and applies it from left and right to
                // H, thus creating a nonzero bulge below the subdiagonal.
                //
                // Each subsequent iteration determines a reflection G to
                // restore the Hessenberg form in the (K-1)th column, and
                // thus chases the bulge one step toward the bottom of the
                // active submatrix. NR is the order of G.
                let nr = 3.min(i - k + 1);
                if k > mm {
                    dcopy(nr, pm!(h, ldh, k, k - 1), 1, v, 1);
                }
                let t1 = dlarfg(nr, pv!(v, 1), pv!(v, 2), 1);
                if k > mm {
                    m!(h, ldh, k, k - 1) = v!(v, 1);
                    m!(h, ldh, k + 1, k - 1) = 0.0;
                    if k < i - 1 {
                        m!(h, ldh, k + 2, k - 1) = 0.0;
                    }
                } else if mm > l {
                    // ==== Use the following instead of
                    // .    H( K, K-1 ) = -H( K, K-1 ) to
                    // .    avoid a bug when v(2) and v(3)
                    // .    underflow. ====
                    m!(h, ldh, k, k - 1) *= 1.0 - t1;
                }
                let v2 = v!(v, 2);
                let t2 = t1 * v2;
                if nr == 3 {
                    let v3 = v!(v, 3);
                    let t3 = t1 * v3;
                    // Apply G from the left to transform the rows of the
                    // matrix in columns K to I2.
                    for j in k..=i2 {
                        let sum = fma(
                            m!(h, ldh, k + 2, j),
                            v3,
                            fma(m!(h, ldh, k + 1, j), v2, m!(h, ldh, k, j)),
                        );
                        m!(h, ldh, k, j) = fma(-t1, sum, m!(h, ldh, k, j));
                        m!(h, ldh, k + 1, j) = fma(-sum, t2, m!(h, ldh, k + 1, j));
                        m!(h, ldh, k + 2, j) = fma(-t3, sum, m!(h, ldh, k + 2, j));
                    }
                    // Apply G from the right to transform the columns of
                    // the matrix in rows I1 to min(K+3,I).
                    for j in i1..=(k + 3).min(i) {
                        let sum = fma(
                            m!(h, ldh, j, k + 2),
                            v3,
                            fma(m!(h, ldh, j, k + 1), v2, m!(h, ldh, j, k)),
                        );
                        m!(h, ldh, j, k) = fma(-t1, sum, m!(h, ldh, j, k));
                        m!(h, ldh, j, k + 1) = fma(-sum, t2, m!(h, ldh, j, k + 1));
                        m!(h, ldh, j, k + 2) = fma(-t3, sum, m!(h, ldh, j, k + 2));
                    }
                    if wantz {
                        // Accumulate transformations in the matrix Z
                        for j in iloz..=ihiz {
                            let sum = fma(
                                m!(z, ldz, j, k + 2),
                                v3,
                                fma(m!(z, ldz, j, k + 1), v2, m!(z, ldz, j, k)),
                            );
                            m!(z, ldz, j, k) = fma(-t1, sum, m!(z, ldz, j, k));
                            m!(z, ldz, j, k + 1) = fma(-sum, t2, m!(z, ldz, j, k + 1));
                            m!(z, ldz, j, k + 2) = fma(-t3, sum, m!(z, ldz, j, k + 2));
                        }
                    }
                } else if nr == 2 {
                    // Apply G from the left to transform the rows of the
                    // matrix in columns K to I2.
                    for j in k..=i2 {
                        let sum = fma(m!(h, ldh, k + 1, j), v2, m!(h, ldh, k, j));
                        m!(h, ldh, k, j) = fma(-t1, sum, m!(h, ldh, k, j));
                        m!(h, ldh, k + 1, j) = fma(-sum, t2, m!(h, ldh, k + 1, j));
                    }
                    // Apply G from the right to transform the columns of
                    // the matrix in rows I1 to min(K+3,I).
                    for j in i1..=i {
                        let sum = fma(m!(h, ldh, j, k + 1), v2, m!(h, ldh, j, k));
                        m!(h, ldh, j, k) = fma(-t1, sum, m!(h, ldh, j, k));
                        m!(h, ldh, j, k + 1) = fma(-sum, t2, m!(h, ldh, j, k + 1));
                    }
                    if wantz {
                        // Accumulate transformations in the matrix Z
                        for j in iloz..=ihiz {
                            let sum = fma(m!(z, ldz, j, k + 1), v2, m!(z, ldz, j, k));
                            m!(z, ldz, j, k) = fma(-t1, sum, m!(z, ldz, j, k));
                            m!(z, ldz, j, k + 1) = fma(-sum, t2, m!(z, ldz, j, k + 1));
                        }
                    }
                }
            }
            its += 1;
        }
        if l < i - 1 {
            // Failure to converge in remaining number of iterations
            return i;
        }
        if l == i {
            // H(I,I-1) is negligible: one eigenvalue has converged.
            v!(wr, i) = m!(h, ldh, i, i);
            v!(wi, i) = 0.0;
        } else if l == i - 1 {
            // H(I-1,I-2) is negligible: a pair of eigenvalues have
            // converged.
            //
            // Transform the 2-by-2 submatrix to standard Schur form, and
            // compute and store the eigenvalues.
            let (cs, sn) = dlanv2_at(
                pm!(h, ldh, i - 1, i - 1),
                pm!(h, ldh, i - 1, i),
                pm!(h, ldh, i, i - 1),
                pm!(h, ldh, i, i),
                pv!(wr, i - 1),
                pv!(wi, i - 1),
                pv!(wr, i),
                pv!(wi, i),
            );
            if wantt {
                // Apply the transformation to the rest of H.
                if i2 > i {
                    drot(
                        i2 - i,
                        pm!(h, ldh, i - 1, i + 1),
                        ldh,
                        pm!(h, ldh, i, i + 1),
                        ldh,
                        cs,
                        sn,
                    );
                }
                drot(
                    i - i1 - 1,
                    pm!(h, ldh, i1, i - 1),
                    1,
                    pm!(h, ldh, i1, i),
                    1,
                    cs,
                    sn,
                );
            }
            if wantz {
                // Apply the transformation to Z.
                drot(
                    nz,
                    pm!(z, ldz, iloz, i - 1),
                    1,
                    pm!(z, ldz, iloz, i),
                    1,
                    cs,
                    sn,
                );
            }
        }
        // reset deflation counter
        kdefl = 0;
        // return to start of the main loop with new value of I.
        i = l - 1;
    }
}

/// `DLAQR1`: a scalar multiple of the first column of
/// `(H - (sr1 + i si1) I)(H - (sr2 + i si2) I)` for the 2-by-2 or 3-by-3
/// `h`, into `v`.
#[allow(clippy::too_many_arguments)]
unsafe fn dlaqr1(
    n: i32,
    h: *const f64,
    ldh: i32,
    sr1: f64,
    si1: f64,
    sr2: f64,
    si2: f64,
    v: *mut f64,
) {
    // Quick return if possible
    if n != 2 && n != 3 {
        return;
    }
    if n == 2 {
        let s = (m!(h, ldh, 1, 1) - sr2).abs() + si2.abs() + m!(h, ldh, 2, 1).abs();
        if s == 0.0 {
            v!(v, 1) = 0.0;
            v!(v, 2) = 0.0;
        } else {
            let h21s = m!(h, ldh, 2, 1) / s;
            v!(v, 1) = fma(
                -si1,
                si2 / s,
                fma(
                    m!(h, ldh, 1, 2),
                    h21s,
                    (m!(h, ldh, 1, 1) - sr1) * ((m!(h, ldh, 1, 1) - sr2) / s),
                ),
            );
            v!(v, 2) = h21s * (m!(h, ldh, 1, 1) + m!(h, ldh, 2, 2) - sr1 - sr2);
        }
    } else {
        let s = (m!(h, ldh, 1, 1) - sr2).abs()
            + si2.abs()
            + m!(h, ldh, 2, 1).abs()
            + m!(h, ldh, 3, 1).abs();
        if s == 0.0 {
            v!(v, 1) = 0.0;
            v!(v, 2) = 0.0;
            v!(v, 3) = 0.0;
        } else {
            let h21s = m!(h, ldh, 2, 1) / s;
            let h31s = m!(h, ldh, 3, 1) / s;
            v!(v, 1) = fma(
                m!(h, ldh, 1, 3),
                h31s,
                fma(
                    m!(h, ldh, 1, 2),
                    h21s,
                    fma(
                        m!(h, ldh, 1, 1) - sr1,
                        (m!(h, ldh, 1, 1) - sr2) / s,
                        -(si1 * (si2 / s)),
                    ),
                ),
            );
            v!(v, 2) = fma(
                m!(h, ldh, 1, 1) + m!(h, ldh, 2, 2) - sr1 - sr2,
                h21s,
                m!(h, ldh, 2, 3) * h31s,
            );
            v!(v, 3) = fma(
                m!(h, ldh, 1, 1) + m!(h, ldh, 3, 3) - sr1 - sr2,
                h31s,
                h21s * m!(h, ldh, 3, 2),
            );
        }
    }
}

/// `DLAQR5`'s test after a reflection is applied at row `k`: sets
/// `H(K+1,K)` to zero when it is negligible (the traditional criterion and
/// Ahues & Kressner's both met).
#[allow(clippy::too_many_arguments)]
unsafe fn dlaqr5_deflate(
    h: *mut f64,
    ldh: i32,
    k: i32,
    ktop: i32,
    kbot: i32,
    smlnum: f64,
    ulp: f64,
) {
    if m!(h, ldh, k + 1, k) != 0.0 {
        let mut tst1 = m!(h, ldh, k, k).abs() + m!(h, ldh, k + 1, k + 1).abs();
        if tst1 == 0.0 {
            if k >= ktop + 1 {
                tst1 += m!(h, ldh, k, k - 1).abs();
            }
            if k >= ktop + 2 {
                tst1 += m!(h, ldh, k, k - 2).abs();
            }
            if k >= ktop + 3 {
                tst1 += m!(h, ldh, k, k - 3).abs();
            }
            if k <= kbot - 2 {
                tst1 += m!(h, ldh, k + 2, k + 1).abs();
            }
            if k <= kbot - 3 {
                tst1 += m!(h, ldh, k + 3, k + 1).abs();
            }
            if k <= kbot - 4 {
                tst1 += m!(h, ldh, k + 4, k + 1).abs();
            }
        }
        if m!(h, ldh, k + 1, k).abs() <= smlnum.max(ulp * tst1) {
            let h12 = m!(h, ldh, k + 1, k).abs().max(m!(h, ldh, k, k + 1).abs());
            let h21 = m!(h, ldh, k + 1, k).abs().min(m!(h, ldh, k, k + 1).abs());
            let h11 = m!(h, ldh, k + 1, k + 1)
                .abs()
                .max((m!(h, ldh, k, k) - m!(h, ldh, k + 1, k + 1)).abs());
            let h22 = m!(h, ldh, k + 1, k + 1)
                .abs()
                .min((m!(h, ldh, k, k) - m!(h, ldh, k + 1, k + 1)).abs());
            let scl = h11 + h12;
            let tst2 = h22 * (h11 / scl);
            if tst2 == 0.0 || h21 * (h12 / scl) <= smlnum.max(ulp * tst2) {
                m!(h, ldh, k + 1, k) = 0.0;
            }
        }
    }
}

/// `DLAQR5`: one small-bulge multishift QR sweep over rows and columns
/// `ktop..kbot` of `h` with the `nshfts` shifts `(sr, si)`, the reflections
/// accumulated in `u` and applied by `DGEMM` when `kacc22` is 1 or 2.
#[allow(clippy::too_many_arguments)]
unsafe fn dlaqr5(
    wantt: bool,
    wantz: bool,
    kacc22: i32,
    n: i32,
    ktop: i32,
    kbot: i32,
    nshfts: i32,
    sr: *mut f64,
    si: *mut f64,
    h: *mut f64,
    ldh: i32,
    iloz: i32,
    ihiz: i32,
    z: *mut f64,
    ldz: i32,
    v: *mut f64,
    ldv: i32,
    u: *mut f64,
    ldu: i32,
    nv: i32,
    wv: *mut f64,
    ldwv: i32,
    nh: i32,
    wh: *mut f64,
    ldwh: i32,
) {
    let mut vtbuf = Local3([0.0; 3]);
    let vt = vtbuf.0.as_mut_ptr();
    // ==== If there are no shifts, then there is nothing to do. ====
    if nshfts < 2 {
        return;
    }
    // ==== If the active block is empty or 1-by-1, then there is nothing to
    // .    do. ====
    if ktop >= kbot {
        return;
    }
    // ==== Shuffle shifts into pairs of real shifts and pairs of complex
    // .    conjugate shifts assuming complex conjugate shifts are already
    // .    adjacent to one another. ====
    let mut i = 1;
    while i <= nshfts - 2 {
        if v!(si, i) != -v!(si, i + 1) {
            let swap = v!(sr, i);
            v!(sr, i) = v!(sr, i + 1);
            v!(sr, i + 1) = v!(sr, i + 2);
            v!(sr, i + 2) = swap;
            let swap = v!(si, i);
            v!(si, i) = v!(si, i + 1);
            v!(si, i + 1) = v!(si, i + 2);
            v!(si, i + 2) = swap;
        }
        i += 2;
    }
    // ==== NSHFTS is supposed to be even, but if it is odd, then simply
    // .    reduce it by one.  The shuffle above ensures that the dropped
    // .    shift is real and that the remaining shifts are paired. ====
    let ns = nshfts - nshfts % 2;
    // ==== Machine constants for deflation ====
    let ulp = PREC;
    let smlnum = SAFMIN * (n as f64 / ulp);
    // ==== Use accumulated reflections to update far-from-diagonal
    // .    entries ? ====
    let accum = kacc22 == 1 || kacc22 == 2;
    // ==== clear trash ====
    if ktop + 2 <= kbot {
        m!(h, ldh, ktop + 2, ktop) = 0.0;
    }
    // ==== NBMPS = number of 2-shift bulges in the chain ====
    let nbmps = ns / 2;
    // ==== KDU = width of slab ====
    let kdu = 4 * nbmps;
    // ==== Create and chase chains of NBMPS bulges ====
    let mut incol = ktop - 2 * nbmps + 1;
    while incol <= kbot - 2 {
        // JTOP = Index from which updates from the right start.
        let mut jtop = if accum {
            ktop.max(incol)
        } else if wantt {
            1
        } else {
            ktop
        };
        let ndcol = incol + kdu;
        if accum {
            dlaset(b'A', kdu, kdu, 0.0, 1.0, u, ldu);
        }
        // ==== Near-the-diagonal bulge chase.  The following loop performs
        // .    the near-the-diagonal part of a small bulge multi-shift QR
        // .    sweep.  Each 4*NBMPS column diagonal chunk extends from
        // .    column INCOL to column NDCOL (including both column INCOL
        // .    and column NDCOL). The rows of a 4*NBMPS by 4*NBMPS
        // .    upper triangular matrix U accumulate the reflections
        // .    applied to columns INCOL+1 to INCOL+4*NBMPS-1. ====
        for krcol in incol..=(incol + 2 * nbmps - 1).min(kbot - 2) {
            // ==== Bulges number MTOP to MBOT are active double implicit
            // .    shift bulges.  There may or may not also be small
            // .    2-by-2 bulge, if there is room.  The inactive bulges
            // .    (if any) must wait until the active bulges have moved
            // .    down the diagonal to make room.  The phantom matrix
            // .    paradigm described above helps keep track.  ====
            let mtop = 1.max((ktop - krcol) / 2 + 1);
            let mbot = nbmps.min((kbot - krcol - 1) / 2);
            let m22 = mbot + 1;
            let bmp22 = (mbot < nbmps) && (krcol + 2 * (m22 - 1)) == (kbot - 2);
            // ==== Generate reflections to chase the chain right one
            // .    column.  (The minimum value of K is KTOP-1.) ====
            if bmp22 {
                // ==== Special case: 2-by-2 reflection at bottom treated
                // .    separately ====
                let k = krcol + 2 * (m22 - 1);
                if k == ktop - 1 {
                    dlaqr1(
                        2,
                        pm!(h, ldh, k + 1, k + 1),
                        ldh,
                        v!(sr, 2 * m22 - 1),
                        v!(si, 2 * m22 - 1),
                        v!(sr, 2 * m22),
                        v!(si, 2 * m22),
                        pm!(v, ldv, 1, m22),
                    );
                    let mut beta = m!(v, ldv, 1, m22);
                    m!(v, ldv, 1, m22) = dlarfg(2, &mut beta, pm!(v, ldv, 2, m22), 1);
                } else {
                    let mut beta = m!(h, ldh, k + 1, k);
                    m!(v, ldv, 2, m22) = m!(h, ldh, k + 2, k);
                    m!(v, ldv, 1, m22) = dlarfg(2, &mut beta, pm!(v, ldv, 2, m22), 1);
                    m!(h, ldh, k + 1, k) = beta;
                    m!(h, ldh, k + 2, k) = 0.0;
                }
                // ==== Perform update from right within computational
                // .    window. ====
                let t1 = m!(v, ldv, 1, m22);
                let t2 = t1 * m!(v, ldv, 2, m22);
                for j in jtop..=kbot.min(k + 3) {
                    let refsum = fma(
                        m!(v, ldv, 2, m22),
                        m!(h, ldh, j, k + 2),
                        m!(h, ldh, j, k + 1),
                    );
                    m!(h, ldh, j, k + 1) = fma(-t1, refsum, m!(h, ldh, j, k + 1));
                    m!(h, ldh, j, k + 2) = fma(-t2, refsum, m!(h, ldh, j, k + 2));
                }
                // ==== Perform update from left within computational
                // .    window. ====
                let jbot = if accum {
                    ndcol.min(kbot)
                } else if wantt {
                    n
                } else {
                    kbot
                };
                let t1 = m!(v, ldv, 1, m22);
                let t2 = t1 * m!(v, ldv, 2, m22);
                for j in k + 1..=jbot {
                    let refsum = fma(
                        m!(v, ldv, 2, m22),
                        m!(h, ldh, k + 2, j),
                        m!(h, ldh, k + 1, j),
                    );
                    m!(h, ldh, k + 1, j) = fma(-t1, refsum, m!(h, ldh, k + 1, j));
                    m!(h, ldh, k + 2, j) = fma(-t2, refsum, m!(h, ldh, k + 2, j));
                }
                // ==== The following convergence test requires that the
                // .    tradition small-compared-to-nearby-diagonals
                // .    criterion and the Ahues & Kressner criterion both be
                // .    satisfied.  The latter improves accuracy in some
                // .    examples. Falling back on an alternate convergence
                // .    criterion when TST1 or TST2 is zero (as done here) is
                // .    traditional but probably unnecessary. ====
                if k >= ktop {
                    dlaqr5_deflate(h, ldh, k, ktop, kbot, smlnum, ulp);
                }
                // ==== Accumulate orthogonal transformations. ====
                if accum {
                    let kms = k - incol;
                    let t1 = m!(v, ldv, 1, m22);
                    let t2 = t1 * m!(v, ldv, 2, m22);
                    for j in 1.max(ktop - incol)..=kdu {
                        let refsum = fma(
                            m!(v, ldv, 2, m22),
                            m!(u, ldu, j, kms + 2),
                            m!(u, ldu, j, kms + 1),
                        );
                        m!(u, ldu, j, kms + 1) = fma(-t1, refsum, m!(u, ldu, j, kms + 1));
                        m!(u, ldu, j, kms + 2) = fma(-t2, refsum, m!(u, ldu, j, kms + 2));
                    }
                } else if wantz {
                    let t1 = m!(v, ldv, 1, m22);
                    let t2 = t1 * m!(v, ldv, 2, m22);
                    for j in iloz..=ihiz {
                        let refsum = fma(
                            m!(v, ldv, 2, m22),
                            m!(z, ldz, j, k + 2),
                            m!(z, ldz, j, k + 1),
                        );
                        m!(z, ldz, j, k + 1) = fma(-t1, refsum, m!(z, ldz, j, k + 1));
                        m!(z, ldz, j, k + 2) = fma(-t2, refsum, m!(z, ldz, j, k + 2));
                    }
                }
            }
            // ==== Normal case: Chain of 3-by-3 reflections ====
            let mut mm = mbot;
            while mm >= mtop {
                let k = krcol + 2 * (mm - 1);
                if k == ktop - 1 {
                    dlaqr1(
                        3,
                        pm!(h, ldh, ktop, ktop),
                        ldh,
                        v!(sr, 2 * mm - 1),
                        v!(si, 2 * mm - 1),
                        v!(sr, 2 * mm),
                        v!(si, 2 * mm),
                        pm!(v, ldv, 1, mm),
                    );
                    let mut alpha = m!(v, ldv, 1, mm);
                    m!(v, ldv, 1, mm) = dlarfg(3, &mut alpha, pm!(v, ldv, 2, mm), 1);
                } else {
                    // ==== Perform delayed transformation of row below Mth
                    // .    bulge. Exploit fact that first two elements of row
                    // .    are actually zero. ====
                    let t1 = m!(v, ldv, 1, mm);
                    let t2 = t1 * m!(v, ldv, 2, mm);
                    let t3 = t1 * m!(v, ldv, 3, mm);
                    let refsum = m!(v, ldv, 3, mm) * m!(h, ldh, k + 3, k + 2);
                    m!(h, ldh, k + 3, k) = -refsum * t1;
                    m!(h, ldh, k + 3, k + 1) = -refsum * t2;
                    m!(h, ldh, k + 3, k + 2) = fma(-t3, refsum, m!(h, ldh, k + 3, k + 2));
                    // ==== Calculate reflection to move Mth bulge one step.
                    // ====
                    let mut beta = m!(h, ldh, k + 1, k);
                    m!(v, ldv, 2, mm) = m!(h, ldh, k + 2, k);
                    m!(v, ldv, 3, mm) = m!(h, ldh, k + 3, k);
                    m!(v, ldv, 1, mm) = dlarfg(3, &mut beta, pm!(v, ldv, 2, mm), 1);
                    // ==== A Bulge may collapse because of vigilant
                    // .    deflation or destructive underflow.  In the
                    // .    underflow case, try the two-small-subdiagonals
                    // .    trick to try to reinflate the bulge.  ====
                    if m!(h, ldh, k + 3, k) != 0.0
                        || m!(h, ldh, k + 3, k + 1) != 0.0
                        || m!(h, ldh, k + 3, k + 2) == 0.0
                    {
                        // ==== Typical case: not collapsed (yet). ====
                        m!(h, ldh, k + 1, k) = beta;
                        m!(h, ldh, k + 2, k) = 0.0;
                        m!(h, ldh, k + 3, k) = 0.0;
                    } else {
                        // ==== Atypical case: collapsed.  Attempt to
                        // .    reintroduce ignoring H(K+1,K) and H(K+2,K).
                        // .    If the fill resulting from the new
                        // .    reflector is too large, then abandon it.
                        // .    Otherwise, use the new one. ====
                        dlaqr1(
                            3,
                            pm!(h, ldh, k + 1, k + 1),
                            ldh,
                            v!(sr, 2 * mm - 1),
                            v!(si, 2 * mm - 1),
                            v!(sr, 2 * mm),
                            v!(si, 2 * mm),
                            vt,
                        );
                        let mut alpha = v!(vt, 1);
                        v!(vt, 1) = dlarfg(3, &mut alpha, pv!(vt, 2), 1);
                        let t1 = v!(vt, 1);
                        let t2 = t1 * v!(vt, 2);
                        let t3 = t1 * v!(vt, 3);
                        let refsum = fma(v!(vt, 2), m!(h, ldh, k + 2, k), m!(h, ldh, k + 1, k));
                        if fma(-t2, refsum, m!(h, ldh, k + 2, k)).abs() + (refsum * t3).abs()
                            > ulp
                                * (m!(h, ldh, k, k).abs()
                                    + m!(h, ldh, k + 1, k + 1).abs()
                                    + m!(h, ldh, k + 2, k + 2).abs())
                        {
                            // ==== Starting a new bulge here would create
                            // .    non-negligible fill.  Keep the reflector
                            // .    computed above, with trepidation. ====
                            m!(h, ldh, k + 1, k) = beta;
                            m!(h, ldh, k + 2, k) = 0.0;
                            m!(h, ldh, k + 3, k) = 0.0;
                        } else {
                            // ==== Starting a new bulge here would create
                            // .    only negligible fill.  Replace the
                            // .    reflector computed above with the new
                            // .    one. ====
                            m!(h, ldh, k + 1, k) = fma(-t1, refsum, m!(h, ldh, k + 1, k));
                            m!(h, ldh, k + 2, k) = 0.0;
                            m!(h, ldh, k + 3, k) = 0.0;
                            m!(v, ldv, 1, mm) = v!(vt, 1);
                            m!(v, ldv, 2, mm) = v!(vt, 2);
                            m!(v, ldv, 3, mm) = v!(vt, 3);
                        }
                    }
                }
                // ====  Apply reflection from the right and the first
                // .     column of update from the left. These updates are
                // .     required for the vigilant deflation check. We still
                // .     delay most of the updates from the left for
                // .     efficiency. ====
                let t1 = m!(v, ldv, 1, mm);
                let t2 = t1 * m!(v, ldv, 2, mm);
                let t3 = t1 * m!(v, ldv, 3, mm);
                for j in jtop..=kbot.min(k + 3) {
                    let refsum = fma(
                        m!(v, ldv, 3, mm),
                        m!(h, ldh, j, k + 3),
                        fma(
                            m!(v, ldv, 2, mm),
                            m!(h, ldh, j, k + 2),
                            m!(h, ldh, j, k + 1),
                        ),
                    );
                    m!(h, ldh, j, k + 1) = fma(-t1, refsum, m!(h, ldh, j, k + 1));
                    m!(h, ldh, j, k + 2) = fma(-t2, refsum, m!(h, ldh, j, k + 2));
                    m!(h, ldh, j, k + 3) = fma(-t3, refsum, m!(h, ldh, j, k + 3));
                }
                // ==== Perform update from left for subsequent column. ====
                let refsum = fma(
                    m!(v, ldv, 3, mm),
                    m!(h, ldh, k + 3, k + 1),
                    fma(
                        m!(v, ldv, 2, mm),
                        m!(h, ldh, k + 2, k + 1),
                        m!(h, ldh, k + 1, k + 1),
                    ),
                );
                m!(h, ldh, k + 1, k + 1) = fma(-t1, refsum, m!(h, ldh, k + 1, k + 1));
                m!(h, ldh, k + 2, k + 1) = fma(-t2, refsum, m!(h, ldh, k + 2, k + 1));
                m!(h, ldh, k + 3, k + 1) = fma(-t3, refsum, m!(h, ldh, k + 3, k + 1));
                // ==== The following convergence test requires that the
                // .    tradition small-compared-to-nearby-diagonals
                // .    criterion and the Ahues & Kressner criterion both be
                // .    satisfied.  The latter improves accuracy in some
                // .    examples. Falling back on an alternate convergence
                // .    criterion when TST1 or TST2 is zero (as done here) is
                // .    traditional but probably unnecessary. ====
                if k >= ktop {
                    dlaqr5_deflate(h, ldh, k, ktop, kbot, smlnum, ulp);
                }
                mm -= 1;
            }
            // ==== Multiply H by reflections from the left ====
            let jbot = if accum {
                ndcol.min(kbot)
            } else if wantt {
                n
            } else {
                kbot
            };
            let mut mm = mbot;
            while mm >= mtop {
                let k = krcol + 2 * (mm - 1);
                let t1 = m!(v, ldv, 1, mm);
                let t2 = t1 * m!(v, ldv, 2, mm);
                let t3 = t1 * m!(v, ldv, 3, mm);
                for j in ktop.max(krcol + 2 * mm)..=jbot {
                    let refsum = fma(
                        m!(v, ldv, 3, mm),
                        m!(h, ldh, k + 3, j),
                        fma(
                            m!(v, ldv, 2, mm),
                            m!(h, ldh, k + 2, j),
                            m!(h, ldh, k + 1, j),
                        ),
                    );
                    m!(h, ldh, k + 1, j) = fma(-t1, refsum, m!(h, ldh, k + 1, j));
                    m!(h, ldh, k + 2, j) = fma(-t2, refsum, m!(h, ldh, k + 2, j));
                    m!(h, ldh, k + 3, j) = fma(-t3, refsum, m!(h, ldh, k + 3, j));
                }
                mm -= 1;
            }
            // ==== Accumulate orthogonal transformations. ====
            if accum {
                // ==== Accumulate U. (If needed, update Z later with an
                // .    efficient matrix-matrix multiply.) ====
                let mut mm = mbot;
                while mm >= mtop {
                    let k = krcol + 2 * (mm - 1);
                    let kms = k - incol;
                    let mut i2 = 1.max(ktop - incol);
                    i2 = i2.max(kms - (krcol - incol) + 1);
                    let i4 = kdu.min(krcol + 2 * (mbot - 1) - incol + 5);
                    let t1 = m!(v, ldv, 1, mm);
                    let t2 = t1 * m!(v, ldv, 2, mm);
                    let t3 = t1 * m!(v, ldv, 3, mm);
                    for j in i2..=i4 {
                        let refsum = fma(
                            m!(v, ldv, 3, mm),
                            m!(u, ldu, j, kms + 3),
                            fma(
                                m!(v, ldv, 2, mm),
                                m!(u, ldu, j, kms + 2),
                                m!(u, ldu, j, kms + 1),
                            ),
                        );
                        m!(u, ldu, j, kms + 1) = fma(-t1, refsum, m!(u, ldu, j, kms + 1));
                        m!(u, ldu, j, kms + 2) = fma(-t2, refsum, m!(u, ldu, j, kms + 2));
                        m!(u, ldu, j, kms + 3) = fma(-t3, refsum, m!(u, ldu, j, kms + 3));
                    }
                    mm -= 1;
                }
            } else if wantz {
                // ==== U is not accumulated, so update Z now by multiplying
                // .    by reflections from the right. ====
                let mut mm = mbot;
                while mm >= mtop {
                    let k = krcol + 2 * (mm - 1);
                    let t1 = m!(v, ldv, 1, mm);
                    let t2 = t1 * m!(v, ldv, 2, mm);
                    let t3 = t1 * m!(v, ldv, 3, mm);
                    for j in iloz..=ihiz {
                        let refsum = fma(
                            m!(v, ldv, 3, mm),
                            m!(z, ldz, j, k + 3),
                            fma(
                                m!(v, ldv, 2, mm),
                                m!(z, ldz, j, k + 2),
                                m!(z, ldz, j, k + 1),
                            ),
                        );
                        m!(z, ldz, j, k + 1) = fma(-t1, refsum, m!(z, ldz, j, k + 1));
                        m!(z, ldz, j, k + 2) = fma(-t2, refsum, m!(z, ldz, j, k + 2));
                        m!(z, ldz, j, k + 3) = fma(-t3, refsum, m!(z, ldz, j, k + 3));
                    }
                    mm -= 1;
                }
            }
            // ==== End of near-the-diagonal bulge chase. ====
        }
        // ==== Use U (if accumulated) to update far-from-diagonal entries in
        // .    H.  If required, use U to update Z as well. ====
        if accum {
            let jbot;
            if wantt {
                jtop = 1;
                jbot = n;
            } else {
                jtop = ktop;
                jbot = kbot;
            }
            let k1 = 1.max(ktop - incol);
            let nu = (kdu - 0.max(ndcol - kbot)) - k1 + 1;
            // ==== Horizontal Multiply ====
            let mut jcol = ndcol.min(kbot) + 1;
            while jcol <= jbot {
                let jlen = nh.min(jbot - jcol + 1);
                dgemm(
                    b'C',
                    b'N',
                    nu,
                    jlen,
                    nu,
                    1.0,
                    pm!(u, ldu, k1, k1),
                    ldu,
                    pm!(h, ldh, incol + k1, jcol),
                    ldh,
                    0.0,
                    wh,
                    ldwh,
                );
                dlacpy(b'A', nu, jlen, wh, ldwh, pm!(h, ldh, incol + k1, jcol), ldh);
                jcol += nh;
            }
            // ==== Vertical multiply ====
            let mut jrow = jtop;
            while jrow <= ktop.max(incol) - 1 {
                let jlen = nv.min(ktop.max(incol) - jrow);
                dgemm(
                    b'N',
                    b'N',
                    jlen,
                    nu,
                    nu,
                    1.0,
                    pm!(h, ldh, jrow, incol + k1),
                    ldh,
                    pm!(u, ldu, k1, k1),
                    ldu,
                    0.0,
                    wv,
                    ldwv,
                );
                dlacpy(b'A', jlen, nu, wv, ldwv, pm!(h, ldh, jrow, incol + k1), ldh);
                jrow += nv;
            }
            // ==== Z multiply (also vertical) ====
            if wantz {
                let mut jrow = iloz;
                while jrow <= ihiz {
                    let jlen = nv.min(ihiz - jrow + 1);
                    dgemm(
                        b'N',
                        b'N',
                        jlen,
                        nu,
                        nu,
                        1.0,
                        pm!(z, ldz, jrow, incol + k1),
                        ldz,
                        pm!(u, ldu, k1, k1),
                        ldu,
                        0.0,
                        wv,
                        ldwv,
                    );
                    dlacpy(b'A', jlen, nu, wv, ldwv, pm!(z, ldz, jrow, incol + k1), ldz);
                    jrow += nv;
                }
            }
        }
        incol += 2 * nbmps;
    }
}

/// `DLARFX` with `SIDE = 'L'` and `H = I - tau v v'` of order 3:
/// `C := H C` for the 3-by-`n` `c`.
unsafe fn dlarfx_l3(n: i32, v: *const f64, tau: f64, c: *mut f64, ldc: i32) {
    if tau == 0.0 {
        return;
    }
    let v1 = v!(v, 1);
    let t1 = tau * v1;
    let v2 = v!(v, 2);
    let t2 = tau * v2;
    let v3 = v!(v, 3);
    let t3 = tau * v3;
    for j in 1..=n {
        let sum = fma(
            m!(c, ldc, 3, j),
            v3,
            fma(m!(c, ldc, 1, j), v1, m!(c, ldc, 2, j) * v2),
        );
        m!(c, ldc, 1, j) = fma(-t1, sum, m!(c, ldc, 1, j));
        m!(c, ldc, 2, j) = fma(-t2, sum, m!(c, ldc, 2, j));
        m!(c, ldc, 3, j) = fma(-t3, sum, m!(c, ldc, 3, j));
    }
}

/// `DLARFX` with `SIDE = 'R'` and `H = I - tau v v'` of order 3:
/// `C := C H` for the `m`-by-3 `c`.
unsafe fn dlarfx_r3(m: i32, v: *const f64, tau: f64, c: *mut f64, ldc: i32) {
    if tau == 0.0 {
        return;
    }
    let v1 = v!(v, 1);
    let t1 = tau * v1;
    let v2 = v!(v, 2);
    let t2 = tau * v2;
    let v3 = v!(v, 3);
    let t3 = tau * v3;
    for j in 1..=m {
        let sum = fma(
            m!(c, ldc, j, 3),
            v3,
            fma(m!(c, ldc, j, 1), v1, m!(c, ldc, j, 2) * v2),
        );
        m!(c, ldc, j, 1) = fma(-t1, sum, m!(c, ldc, j, 1));
        m!(c, ldc, j, 2) = fma(-t2, sum, m!(c, ldc, j, 2));
        m!(c, ldc, j, 3) = fma(-t3, sum, m!(c, ldc, j, 3));
    }
}

/// Sixteen doubles on a 16-byte boundary, gfortran's local `T16( 4, 4 )`
/// and `D( 4, 4 )`; [`Local4`] its local `TMP( 4 )`, `BTMP( 4 )` and
/// `X( 2, 2 )`.
#[repr(C, align(16))]
struct Local16([f64; 16]);
#[repr(C, align(16))]
struct Local4([f64; 4]);

/// `DLASY2`: the `n1`-by-`n2` `X` of `op(TL) X + isgn X op(TR) = scale B`
/// (`op` the transpose when `ltranl`/`ltranr`), `n1` and `n2` 1 or 2, by
/// Gaussian elimination with complete pivoting. Returns
/// `(scale, xnorm, INFO)`; `INFO` is 1 when a pivot was perturbed.
#[allow(clippy::too_many_arguments)]
unsafe fn dlasy2(
    ltranl: bool,
    ltranr: bool,
    isgn: i32,
    n1: i32,
    n2: i32,
    tl: *const f64,
    ldtl: i32,
    tr: *const f64,
    ldtr: i32,
    b: *const f64,
    ldb: i32,
    x: *mut f64,
    ldx: i32,
) -> (f64, f64, i32) {
    const LOCU12: [i32; 4] = [3, 4, 1, 2];
    const LOCL21: [i32; 4] = [2, 1, 4, 3];
    const LOCU22: [i32; 4] = [4, 3, 2, 1];
    const XSWPIV: [bool; 4] = [false, false, true, true];
    const BSWPIV: [bool; 4] = [false, true, false, true];
    let mut info = 0;
    // Quick return if possible
    if n1 == 0 || n2 == 0 {
        return (0.0, 0.0, info);
    }
    // Set constants to control overflow
    let eps = PREC;
    let smlnum = SAFMIN / eps;
    let sgn = isgn as f64;
    let k = n1 + n1 + n2 - 2;
    let mut tmpbuf = Local4([0.0; 4]);
    let tmp = tmpbuf.0.as_mut_ptr();
    let mut btmpbuf = Local4([0.0; 4]);
    let btmp = btmpbuf.0.as_mut_ptr();
    let scale;
    let xnorm;
    match k {
        1 => {
            // 1 by 1: TL11*X + SGN*X*TR11 = B11
            let mut tau1 = fma(sgn, m!(tr, ldtr, 1, 1), m!(tl, ldtl, 1, 1));
            let mut bet = tau1.abs();
            if bet <= smlnum {
                tau1 = smlnum;
                bet = smlnum;
                info = 1;
            }
            let mut sc = 1.0;
            let gam = m!(b, ldb, 1, 1).abs();
            if smlnum * gam > bet {
                sc = 1.0 / gam;
            }
            m!(x, ldx, 1, 1) = (m!(b, ldb, 1, 1) * sc) / tau1;
            return (sc, m!(x, ldx, 1, 1).abs(), info);
        }
        2 | 3 => {
            let smin;
            if k == 2 {
                // 1 by 2:
                // TL11*[X11 X12] + ISGN*[X11 X12]*op[TR11 TR12]  = [B11 B12]
                //                                   [TR21 TR22]
                smin = (eps
                    * m!(tl, ldtl, 1, 1)
                        .abs()
                        .max(m!(tr, ldtr, 1, 1).abs())
                        .max(m!(tr, ldtr, 1, 2).abs())
                        .max(m!(tr, ldtr, 2, 1).abs())
                        .max(m!(tr, ldtr, 2, 2).abs()))
                .max(smlnum);
                v!(tmp, 1) = fma(sgn, m!(tr, ldtr, 1, 1), m!(tl, ldtl, 1, 1));
                v!(tmp, 4) = fma(m!(tr, ldtr, 2, 2), sgn, m!(tl, ldtl, 1, 1));
                if ltranr {
                    v!(tmp, 2) = sgn * m!(tr, ldtr, 2, 1);
                    v!(tmp, 3) = sgn * m!(tr, ldtr, 1, 2);
                } else {
                    v!(tmp, 2) = sgn * m!(tr, ldtr, 1, 2);
                    v!(tmp, 3) = sgn * m!(tr, ldtr, 2, 1);
                }
                v!(btmp, 1) = m!(b, ldb, 1, 1);
                v!(btmp, 2) = m!(b, ldb, 1, 2);
            } else {
                // 2 by 1:
                //      op[TL11 TL12]*[X11] + ISGN* [X11]*TR11  = [B11]
                //        [TL21 TL22] [X21]         [X21]         [B21]
                smin = (eps
                    * m!(tr, ldtr, 1, 1)
                        .abs()
                        .max(m!(tl, ldtl, 1, 1).abs())
                        .max(m!(tl, ldtl, 1, 2).abs())
                        .max(m!(tl, ldtl, 2, 1).abs())
                        .max(m!(tl, ldtl, 2, 2).abs()))
                .max(smlnum);
                v!(tmp, 1) = fma(sgn, m!(tr, ldtr, 1, 1), m!(tl, ldtl, 1, 1));
                v!(tmp, 4) = fma(sgn, m!(tr, ldtr, 1, 1), m!(tl, ldtl, 2, 2));
                if ltranl {
                    v!(tmp, 2) = m!(tl, ldtl, 1, 2);
                    v!(tmp, 3) = m!(tl, ldtl, 2, 1);
                } else {
                    v!(tmp, 2) = m!(tl, ldtl, 2, 1);
                    v!(tmp, 3) = m!(tl, ldtl, 1, 2);
                }
                v!(btmp, 1) = m!(b, ldb, 1, 1);
                v!(btmp, 2) = m!(b, ldb, 2, 1);
            }
            // Solve 2 by 2 system using complete pivoting.
            // Set pivots near SMIN.
            let ipiv = idamax(4, tmp, 1);
            let mut u11 = v!(tmp, ipiv);
            if u11.abs() <= smin {
                info = 1;
                u11 = smin;
            }
            let u12 = v!(tmp, LOCU12[(ipiv - 1) as usize]);
            let l21 = v!(tmp, LOCL21[(ipiv - 1) as usize]) / u11;
            let mut u22 = fma(-u12, l21, v!(tmp, LOCU22[(ipiv - 1) as usize]));
            let xswap = XSWPIV[(ipiv - 1) as usize];
            let bswap = BSWPIV[(ipiv - 1) as usize];
            if u22.abs() <= smin {
                info = 1;
                u22 = smin;
            }
            if bswap {
                let temp = v!(btmp, 2);
                v!(btmp, 2) = fma(-l21, temp, v!(btmp, 1));
                v!(btmp, 1) = temp;
            } else {
                v!(btmp, 2) = fma(-l21, v!(btmp, 1), v!(btmp, 2));
            }
            let mut sc = 1.0;
            if (2.0 * smlnum) * v!(btmp, 2).abs() > u22.abs()
                || (2.0 * smlnum) * v!(btmp, 1).abs() > u11.abs()
            {
                sc = 0.5 / v!(btmp, 1).abs().max(v!(btmp, 2).abs());
                v!(btmp, 1) *= sc;
                v!(btmp, 2) *= sc;
            }
            let mut x22 = v!(btmp, 2) / u22;
            let mut x21 = fma(-(u12 / u11), x22, v!(btmp, 1) / u11);
            if xswap {
                std::mem::swap(&mut x21, &mut x22);
            }
            m!(x, ldx, 1, 1) = x21;
            if n1 == 1 {
                m!(x, ldx, 1, 2) = x22;
                xnorm = m!(x, ldx, 1, 1).abs() + m!(x, ldx, 1, 2).abs();
            } else {
                m!(x, ldx, 2, 1) = x22;
                xnorm = m!(x, ldx, 1, 1).abs().max(m!(x, ldx, 2, 1).abs());
            }
            scale = sc;
        }
        _ => {
            // 2 by 2:
            // op[TL11 TL12]*[X11 X12] +ISGN* [X11 X12]*op[TR11 TR12] = [B11 B12]
            //   [TL21 TL22] [X21 X22]        [X21 X22]   [TR21 TR22]   [B21 B22]
            //
            // Solve equivalent 4 by 4 system using complete pivoting.
            // Set pivots near SMIN.
            let mut t16buf = Local16([0.0; 16]);
            let t16 = t16buf.0.as_mut_ptr();
            let mut jpiv = [0i32; 4];
            let mut smin = m!(tr, ldtr, 1, 1)
                .abs()
                .max(m!(tr, ldtr, 1, 2).abs())
                .max(m!(tr, ldtr, 2, 1).abs())
                .max(m!(tr, ldtr, 2, 2).abs());
            smin = smin
                .max(m!(tl, ldtl, 1, 1).abs())
                .max(m!(tl, ldtl, 1, 2).abs())
                .max(m!(tl, ldtl, 2, 1).abs())
                .max(m!(tl, ldtl, 2, 2).abs());
            smin = (eps * smin).max(smlnum);
            v!(btmp, 1) = 0.0;
            dcopy(16, btmp, 0, t16, 1);
            m!(t16, 4, 1, 1) = fma(m!(tr, ldtr, 1, 1), sgn, m!(tl, ldtl, 1, 1));
            m!(t16, 4, 2, 2) = fma(m!(tr, ldtr, 1, 1), sgn, m!(tl, ldtl, 2, 2));
            m!(t16, 4, 3, 3) = fma(m!(tr, ldtr, 2, 2), sgn, m!(tl, ldtl, 1, 1));
            m!(t16, 4, 4, 4) = fma(m!(tr, ldtr, 2, 2), sgn, m!(tl, ldtl, 2, 2));
            if ltranl {
                m!(t16, 4, 1, 2) = m!(tl, ldtl, 2, 1);
                m!(t16, 4, 2, 1) = m!(tl, ldtl, 1, 2);
                m!(t16, 4, 3, 4) = m!(tl, ldtl, 2, 1);
                m!(t16, 4, 4, 3) = m!(tl, ldtl, 1, 2);
            } else {
                m!(t16, 4, 1, 2) = m!(tl, ldtl, 1, 2);
                m!(t16, 4, 2, 1) = m!(tl, ldtl, 2, 1);
                m!(t16, 4, 3, 4) = m!(tl, ldtl, 1, 2);
                m!(t16, 4, 4, 3) = m!(tl, ldtl, 2, 1);
            }
            if ltranr {
                m!(t16, 4, 1, 3) = sgn * m!(tr, ldtr, 1, 2);
                m!(t16, 4, 2, 4) = sgn * m!(tr, ldtr, 1, 2);
                m!(t16, 4, 3, 1) = sgn * m!(tr, ldtr, 2, 1);
                m!(t16, 4, 4, 2) = sgn * m!(tr, ldtr, 2, 1);
            } else {
                m!(t16, 4, 1, 3) = sgn * m!(tr, ldtr, 2, 1);
                m!(t16, 4, 2, 4) = sgn * m!(tr, ldtr, 2, 1);
                m!(t16, 4, 3, 1) = sgn * m!(tr, ldtr, 1, 2);
                m!(t16, 4, 4, 2) = sgn * m!(tr, ldtr, 1, 2);
            }
            v!(btmp, 1) = m!(b, ldb, 1, 1);
            v!(btmp, 2) = m!(b, ldb, 2, 1);
            v!(btmp, 3) = m!(b, ldb, 1, 2);
            v!(btmp, 4) = m!(b, ldb, 2, 2);
            // Perform elimination. IPSV and JPSV keep their values from
            // one elimination step to the next when no entry compares
            // `>= XMAX` (all NaN); before the first step they start at 1.
            let mut ipsv = 1;
            let mut jpsv = 1;
            for i in 1..=3 {
                let mut xmax = 0.0;
                for ip in i..=4 {
                    for jp in i..=4 {
                        if m!(t16, 4, ip, jp).abs() >= xmax {
                            xmax = m!(t16, 4, ip, jp).abs();
                            ipsv = ip;
                            jpsv = jp;
                        }
                    }
                }
                if ipsv != i {
                    dswap(4, pm!(t16, 4, ipsv, 1), 4, pm!(t16, 4, i, 1), 4);
                    let temp = v!(btmp, i);
                    v!(btmp, i) = v!(btmp, ipsv);
                    v!(btmp, ipsv) = temp;
                }
                if jpsv != i {
                    dswap(4, pm!(t16, 4, 1, jpsv), 1, pm!(t16, 4, 1, i), 1);
                }
                jpiv[(i - 1) as usize] = jpsv;
                if m!(t16, 4, i, i).abs() < smin {
                    info = 1;
                    m!(t16, 4, i, i) = smin;
                }
                for j in i + 1..=4 {
                    m!(t16, 4, j, i) /= m!(t16, 4, i, i);
                    v!(btmp, j) = fma(-m!(t16, 4, j, i), v!(btmp, i), v!(btmp, j));
                    for kk in i + 1..=4 {
                        m!(t16, 4, j, kk) =
                            fma(-m!(t16, 4, j, i), m!(t16, 4, i, kk), m!(t16, 4, j, kk));
                    }
                }
            }
            if m!(t16, 4, 4, 4).abs() < smin {
                info = 1;
                m!(t16, 4, 4, 4) = smin;
            }
            let mut sc = 1.0;
            if (8.0 * smlnum) * v!(btmp, 1).abs() > m!(t16, 4, 1, 1).abs()
                || (8.0 * smlnum) * v!(btmp, 2).abs() > m!(t16, 4, 2, 2).abs()
                || (8.0 * smlnum) * v!(btmp, 3).abs() > m!(t16, 4, 3, 3).abs()
                || (8.0 * smlnum) * v!(btmp, 4).abs() > m!(t16, 4, 4, 4).abs()
            {
                sc = (1.0 / 8.0)
                    / v!(btmp, 1)
                        .abs()
                        .max(v!(btmp, 2).abs())
                        .max(v!(btmp, 3).abs())
                        .max(v!(btmp, 4).abs());
                v!(btmp, 1) *= sc;
                v!(btmp, 2) *= sc;
                v!(btmp, 3) *= sc;
                v!(btmp, 4) *= sc;
            }
            for i in 1..=4 {
                let kk = 5 - i;
                let temp = 1.0 / m!(t16, 4, kk, kk);
                v!(tmp, kk) = v!(btmp, kk) * temp;
                for j in kk + 1..=4 {
                    v!(tmp, kk) = fma(-(temp * m!(t16, 4, kk, j)), v!(tmp, j), v!(tmp, kk));
                }
            }
            for i in 1..=3 {
                let jp = jpiv[(4 - i - 1) as usize];
                if jp != 4 - i {
                    let temp = v!(tmp, 4 - i);
                    v!(tmp, 4 - i) = v!(tmp, jp);
                    v!(tmp, jp) = temp;
                }
            }
            m!(x, ldx, 1, 1) = v!(tmp, 1);
            m!(x, ldx, 2, 1) = v!(tmp, 2);
            m!(x, ldx, 1, 2) = v!(tmp, 3);
            m!(x, ldx, 2, 2) = v!(tmp, 4);
            xnorm = (v!(tmp, 1).abs() + v!(tmp, 3).abs()).max(v!(tmp, 2).abs() + v!(tmp, 4).abs());
            scale = sc;
        }
    }
    (scale, xnorm, info)
}

/// `DLAEXC`: swaps the adjacent diagonal blocks `T11` (order `n1`) and
/// `T22` (order `n2`, each 1 or 2) starting at row `j1` of the upper
/// quasi-triangular `t` by an orthogonal similarity, accumulated into `q`
/// when `wantq`. Returns `INFO`: 1 when the swap was rejected because the
/// result would be too far from quasi-triangular.
#[allow(clippy::too_many_arguments)]
unsafe fn dlaexc(
    wantq: bool,
    n: i32,
    t: *mut f64,
    ldt: i32,
    q: *mut f64,
    ldq: i32,
    j1: i32,
    n1: i32,
    n2: i32,
) -> i32 {
    const LDD: i32 = 4;
    const LDX: i32 = 2;
    let mut dbuf = Local16([0.0; 16]);
    let d = dbuf.0.as_mut_ptr();
    let mut xbuf = Local4([0.0; 4]);
    let x = xbuf.0.as_mut_ptr();
    let mut ubuf = Local3([0.0; 3]);
    let u = ubuf.0.as_mut_ptr();
    let mut u1buf = Local3([0.0; 3]);
    let u1 = u1buf.0.as_mut_ptr();
    let mut u2buf = Local3([0.0; 3]);
    let u2 = u2buf.0.as_mut_ptr();
    // Quick return if possible
    if n == 0 || n1 == 0 || n2 == 0 {
        return 0;
    }
    if j1 + n1 > n {
        return 0;
    }
    let j2 = j1 + 1;
    let mut j3 = j1 + 2;
    let mut j4 = j1 + 3;
    if n1 == 1 && n2 == 1 {
        // Swap two 1-by-1 blocks.
        let t11 = m!(t, ldt, j1, j1);
        let t22 = m!(t, ldt, j2, j2);
        // Determine the transformation to perform the interchange.
        let (cs, sn, _temp) = dlartg(m!(t, ldt, j1, j2), t22 - t11);
        // Apply transformation to the matrix T.
        if j3 <= n {
            drot(
                n - j1 - 1,
                pm!(t, ldt, j1, j3),
                ldt,
                pm!(t, ldt, j2, j3),
                ldt,
                cs,
                sn,
            );
        }
        drot(j1 - 1, pm!(t, ldt, 1, j1), 1, pm!(t, ldt, 1, j2), 1, cs, sn);
        m!(t, ldt, j1, j1) = t22;
        m!(t, ldt, j2, j2) = t11;
        if wantq {
            // Accumulate transformation in the matrix Q.
            drot(n, pm!(q, ldq, 1, j1), 1, pm!(q, ldq, 1, j2), 1, cs, sn);
        }
    } else {
        // Swapping involves at least one 2-by-2 block.
        //
        // Copy the diagonal block of order N1+N2 to the local array D and
        // compute its norm.
        let nd = n1 + n2;
        dlacpy(b'F', nd, nd, pm!(t, ldt, j1, j1), ldt, d, LDD);
        let dnorm = dlange_m(nd, nd, d, LDD);
        // Compute machine-dependent threshold for test for accepting swap.
        let eps = PREC;
        let smlnum = SAFMIN / eps;
        let thresh = (10.0 * eps * dnorm).max(smlnum);
        // Solve T11*X - X*T22 = scale*T12 for X.
        let (scale, _xnorm, _ierr) = dlasy2(
            false,
            false,
            -1,
            n1,
            n2,
            d,
            LDD,
            pm!(d, LDD, n1 + 1, n1 + 1),
            LDD,
            pm!(d, LDD, 1, n1 + 1),
            LDD,
            x,
            LDX,
        );
        // Swap the adjacent diagonal blocks.
        match n1 + n1 + n2 - 3 {
            1 => {
                // N1 = 1, N2 = 2: generate elementary reflector H so that:
                //
                // ( scale, X11, X12 ) H = ( 0, 0, * )
                v!(u, 1) = scale;
                v!(u, 2) = m!(x, LDX, 1, 1);
                v!(u, 3) = m!(x, LDX, 1, 2);
                let tau = dlarfg(3, pv!(u, 3), u, 1);
                v!(u, 3) = 1.0;
                let t11 = m!(t, ldt, j1, j1);
                // Perform swap provisionally on diagonal block in D.
                dlarfx_l3(3, u, tau, d, LDD);
                dlarfx_r3(3, u, tau, d, LDD);
                // Test whether to reject swap.
                if m!(d, LDD, 3, 1)
                    .abs()
                    .max(m!(d, LDD, 3, 2).abs())
                    .max((m!(d, LDD, 3, 3) - t11).abs())
                    > thresh
                {
                    return 1;
                }
                // Accept swap: apply transformation to the entire matrix T.
                dlarfx_l3(n - j1 + 1, u, tau, pm!(t, ldt, j1, j1), ldt);
                dlarfx_r3(j2, u, tau, pm!(t, ldt, 1, j1), ldt);
                m!(t, ldt, j3, j1) = 0.0;
                m!(t, ldt, j3, j2) = 0.0;
                m!(t, ldt, j3, j3) = t11;
                if wantq {
                    // Accumulate transformation in the matrix Q.
                    dlarfx_r3(n, u, tau, pm!(q, ldq, 1, j1), ldq);
                }
            }
            2 => {
                // N1 = 2, N2 = 1: generate elementary reflector H so that:
                //
                // H (  -X11 ) = ( * )
                //   (  -X21 ) = ( 0 )
                //   ( scale ) = ( 0 )
                v!(u, 1) = -m!(x, LDX, 1, 1);
                v!(u, 2) = -m!(x, LDX, 2, 1);
                v!(u, 3) = scale;
                let tau = dlarfg(3, u, pv!(u, 2), 1);
                v!(u, 1) = 1.0;
                let t33 = m!(t, ldt, j3, j3);
                // Perform swap provisionally on diagonal block in D.
                dlarfx_l3(3, u, tau, d, LDD);
                dlarfx_r3(3, u, tau, d, LDD);
                // Test whether to reject swap.
                if m!(d, LDD, 2, 1)
                    .abs()
                    .max(m!(d, LDD, 3, 1).abs())
                    .max((m!(d, LDD, 1, 1) - t33).abs())
                    > thresh
                {
                    return 1;
                }
                // Accept swap: apply transformation to the entire matrix T.
                dlarfx_r3(j3, u, tau, pm!(t, ldt, 1, j1), ldt);
                dlarfx_l3(n - j1, u, tau, pm!(t, ldt, j1, j2), ldt);
                m!(t, ldt, j1, j1) = t33;
                m!(t, ldt, j2, j1) = 0.0;
                m!(t, ldt, j3, j1) = 0.0;
                if wantq {
                    // Accumulate transformation in the matrix Q.
                    dlarfx_r3(n, u, tau, pm!(q, ldq, 1, j1), ldq);
                }
            }
            _ => {
                // N1 = 2, N2 = 2: generate elementary reflectors H(1) and
                // H(2) so that:
                //
                // H(2) H(1) (  -X11  -X12 ) = (  *  * )
                //           (  -X21  -X22 )   (  0  * )
                //           ( scale    0  )   (  0  0 )
                //           (    0  scale )   (  0  0 )
                v!(u1, 1) = -m!(x, LDX, 1, 1);
                v!(u1, 2) = -m!(x, LDX, 2, 1);
                v!(u1, 3) = scale;
                let tau1 = dlarfg(3, u1, pv!(u1, 2), 1);
                v!(u1, 1) = 1.0;
                // TEMP = -TAU1*( X( 1, 2 )+U1( 2 )*X( 2, 2 ) ); -TEMP is
                // TAU1 times the fused sum.
                let neg_temp = fma(m!(x, LDX, 2, 2), v!(u1, 2), m!(x, LDX, 1, 2)) * tau1;
                v!(u2, 1) = fma(neg_temp, v!(u1, 2), -m!(x, LDX, 2, 2));
                v!(u2, 2) = neg_temp * v!(u1, 3);
                v!(u2, 3) = scale;
                let tau2 = dlarfg(3, u2, pv!(u2, 2), 1);
                v!(u2, 1) = 1.0;
                // Perform swap provisionally on diagonal block in D.
                dlarfx_l3(4, u1, tau1, d, LDD);
                dlarfx_r3(4, u1, tau1, d, LDD);
                dlarfx_l3(4, u2, tau2, pm!(d, LDD, 2, 1), LDD);
                dlarfx_r3(4, u2, tau2, pm!(d, LDD, 1, 2), LDD);
                // Test whether to reject swap.
                if m!(d, LDD, 3, 1)
                    .abs()
                    .max(m!(d, LDD, 3, 2).abs())
                    .max(m!(d, LDD, 4, 1).abs())
                    .max(m!(d, LDD, 4, 2).abs())
                    > thresh
                {
                    return 1;
                }
                // Accept swap: apply transformation to the entire matrix T.
                dlarfx_l3(n - j1 + 1, u1, tau1, pm!(t, ldt, j1, j1), ldt);
                dlarfx_r3(j4, u1, tau1, pm!(t, ldt, 1, j1), ldt);
                dlarfx_l3(n - j1 + 1, u2, tau2, pm!(t, ldt, j2, j1), ldt);
                dlarfx_r3(j4, u2, tau2, pm!(t, ldt, 1, j2), ldt);
                m!(t, ldt, j3, j1) = 0.0;
                m!(t, ldt, j3, j2) = 0.0;
                m!(t, ldt, j4, j1) = 0.0;
                m!(t, ldt, j4, j2) = 0.0;
                if wantq {
                    // Accumulate transformation in the matrix Q.
                    dlarfx_r3(n, u1, tau1, pm!(q, ldq, 1, j1), ldq);
                    dlarfx_r3(n, u2, tau2, pm!(q, ldq, 1, j2), ldq);
                }
            }
        }
        if n2 == 2 {
            // Standardize new 2-by-2 block T11
            let (_, _, _, _, cs, sn) = dlanv2(
                &mut m!(t, ldt, j1, j1),
                &mut m!(t, ldt, j1, j2),
                &mut m!(t, ldt, j2, j1),
                &mut m!(t, ldt, j2, j2),
            );
            drot(
                n - j1 - 1,
                pm!(t, ldt, j1, j1 + 2),
                ldt,
                pm!(t, ldt, j2, j1 + 2),
                ldt,
                cs,
                sn,
            );
            drot(j1 - 1, pm!(t, ldt, 1, j1), 1, pm!(t, ldt, 1, j2), 1, cs, sn);
            if wantq {
                drot(n, pm!(q, ldq, 1, j1), 1, pm!(q, ldq, 1, j2), 1, cs, sn);
            }
        }
        if n1 == 2 {
            // Standardize new 2-by-2 block T22
            j3 = j1 + n2;
            j4 = j3 + 1;
            let (_, _, _, _, cs, sn) = dlanv2(
                &mut m!(t, ldt, j3, j3),
                &mut m!(t, ldt, j3, j4),
                &mut m!(t, ldt, j4, j3),
                &mut m!(t, ldt, j4, j4),
            );
            if j3 + 2 <= n {
                drot(
                    n - j3 - 1,
                    pm!(t, ldt, j3, j3 + 2),
                    ldt,
                    pm!(t, ldt, j4, j3 + 2),
                    ldt,
                    cs,
                    sn,
                );
            }
            drot(j3 - 1, pm!(t, ldt, 1, j3), 1, pm!(t, ldt, 1, j4), 1, cs, sn);
            if wantq {
                drot(n, pm!(q, ldq, 1, j3), 1, pm!(q, ldq, 1, j4), 1, cs, sn);
            }
        }
    }
    0
}

/// `DTREXC`: moves the diagonal block of the upper quasi-triangular `t`
/// at row `ifst` to row `ilst` by adjacent swaps (`DLAEXC`), accumulated
/// into `q` when `wantq`. `ifst` and `ilst` are updated as the Fortran
/// updates them. Returns `INFO`: 1 when a swap was rejected (`ilst` then
/// points at the block's current row).
#[allow(clippy::too_many_arguments)]
unsafe fn dtrexc(
    wantq: bool,
    n: i32,
    t: *mut f64,
    ldt: i32,
    q: *mut f64,
    ldq: i32,
    ifst: &mut i32,
    ilst: &mut i32,
) -> i32 {
    let mut info = 0;
    // Quick return if possible
    if n <= 1 {
        return info;
    }
    // Determine the first row of specified block and find out it is 1 by
    // 1 or 2 by 2.
    if *ifst > 1 {
        if m!(t, ldt, *ifst, *ifst - 1) != 0.0 {
            *ifst -= 1;
        }
    }
    let mut nbf = 1;
    if *ifst < n {
        if m!(t, ldt, *ifst + 1, *ifst) != 0.0 {
            nbf = 2;
        }
    }
    // Determine the first row of the final block and find out it is 1 by
    // 1 or 2 by 2.
    if *ilst > 1 {
        if m!(t, ldt, *ilst, *ilst - 1) != 0.0 {
            *ilst -= 1;
        }
    }
    let mut nbl = 1;
    if *ilst < n {
        if m!(t, ldt, *ilst + 1, *ilst) != 0.0 {
            nbl = 2;
        }
    }
    if *ifst == *ilst {
        return info;
    }
    let mut here;
    if *ifst < *ilst {
        // Update ILST
        if nbf == 2 && nbl == 1 {
            *ilst -= 1;
        }
        if nbf == 1 && nbl == 2 {
            *ilst += 1;
        }
        here = *ifst;
        loop {
            // Swap block with next one below
            if nbf == 1 || nbf == 2 {
                // Current block either 1 by 1 or 2 by 2
                let mut nbnext = 1;
                if here + nbf + 1 <= n {
                    if m!(t, ldt, here + nbf + 1, here + nbf) != 0.0 {
                        nbnext = 2;
                    }
                }
                info = dlaexc(wantq, n, t, ldt, q, ldq, here, nbf, nbnext);
                if info != 0 {
                    *ilst = here;
                    return info;
                }
                here += nbnext;
                // Test if 2 by 2 block breaks into two 1 by 1 blocks
                if nbf == 2 {
                    if m!(t, ldt, here + 1, here) == 0.0 {
                        nbf = 3;
                    }
                }
            } else {
                // Current block consists of two 1 by 1 blocks each of which
                // must be swapped individually
                let mut nbnext = 1;
                if here + 3 <= n {
                    if m!(t, ldt, here + 3, here + 2) != 0.0 {
                        nbnext = 2;
                    }
                }
                info = dlaexc(wantq, n, t, ldt, q, ldq, here + 1, 1, nbnext);
                if info != 0 {
                    *ilst = here;
                    return info;
                }
                if nbnext == 1 {
                    // Swap two 1 by 1 blocks, no problems possible
                    info = dlaexc(wantq, n, t, ldt, q, ldq, here, 1, nbnext);
                    here += 1;
                } else {
                    // Recompute NBNEXT in case 2 by 2 split
                    if m!(t, ldt, here + 2, here + 1) == 0.0 {
                        nbnext = 1;
                    }
                    if nbnext == 2 {
                        // 2 by 2 Block did not split
                        info = dlaexc(wantq, n, t, ldt, q, ldq, here, 1, nbnext);
                        if info != 0 {
                            *ilst = here;
                            return info;
                        }
                        here += 2;
                    } else {
                        // 2 by 2 Block did split
                        info = dlaexc(wantq, n, t, ldt, q, ldq, here, 1, 1);
                        info = dlaexc(wantq, n, t, ldt, q, ldq, here + 1, 1, 1);
                        here += 2;
                    }
                }
            }
            if here >= *ilst {
                break;
            }
        }
    } else {
        here = *ifst;
        loop {
            // Swap block with next one above
            if nbf == 1 || nbf == 2 {
                // Current block either 1 by 1 or 2 by 2
                let mut nbnext = 1;
                if here >= 3 {
                    if m!(t, ldt, here - 1, here - 2) != 0.0 {
                        nbnext = 2;
                    }
                }
                info = dlaexc(wantq, n, t, ldt, q, ldq, here - nbnext, nbnext, nbf);
                if info != 0 {
                    *ilst = here;
                    return info;
                }
                here -= nbnext;
                // Test if 2 by 2 block breaks into two 1 by 1 blocks
                if nbf == 2 {
                    if m!(t, ldt, here + 1, here) == 0.0 {
                        nbf = 3;
                    }
                }
            } else {
                // Current block consists of two 1 by 1 blocks each of which
                // must be swapped individually
                let mut nbnext = 1;
                if here >= 3 {
                    if m!(t, ldt, here - 1, here - 2) != 0.0 {
                        nbnext = 2;
                    }
                }
                info = dlaexc(wantq, n, t, ldt, q, ldq, here - nbnext, nbnext, 1);
                if info != 0 {
                    *ilst = here;
                    return info;
                }
                if nbnext == 1 {
                    // Swap two 1 by 1 blocks, no problems possible
                    info = dlaexc(wantq, n, t, ldt, q, ldq, here, nbnext, 1);
                    here -= 1;
                } else {
                    // Recompute NBNEXT in case 2 by 2 split
                    if m!(t, ldt, here, here - 1) == 0.0 {
                        nbnext = 1;
                    }
                    if nbnext == 2 {
                        // 2 by 2 Block did not split
                        info = dlaexc(wantq, n, t, ldt, q, ldq, here - 1, 2, 1);
                        if info != 0 {
                            *ilst = here;
                            return info;
                        }
                        here -= 2;
                    } else {
                        // 2 by 2 Block did split
                        info = dlaexc(wantq, n, t, ldt, q, ldq, here, 1, 1);
                        info = dlaexc(wantq, n, t, ldt, q, ldq, here - 1, 1, 1);
                        here -= 2;
                    }
                }
            }
            if here <= *ilst {
                break;
            }
        }
    }
    *ilst = here;
    info
}

/// `DLAQR3` (`aqr3`) or `DLAQR2`: aggressive early deflation on the
/// trailing `nw`-by-`nw` window of the active block `ktop..kbot` of `h`.
/// `ns` gets the number of unconverged eigenvalues left as shifts (in
/// `sr`, `si`), `nd` the number that deflated. `v` (`nw`-by-`nw`), `t`
/// (`nw`-by-`nh`) and `wv` (`nv`-by-`nw`) are workspace. With `lwork = -1`
/// only the workspace query runs, into `work(1)`.
#[allow(clippy::too_many_arguments)]
unsafe fn dlaqr23(
    aqr3: bool,
    wantt: bool,
    wantz: bool,
    n: i32,
    ktop: i32,
    kbot: i32,
    nw: i32,
    h: *mut f64,
    ldh: i32,
    iloz: i32,
    ihiz: i32,
    z: *mut f64,
    ldz: i32,
    ns: &mut i32,
    nd: &mut i32,
    sr: *mut f64,
    si: *mut f64,
    v: *mut f64,
    ldv: i32,
    nh: i32,
    t: *mut f64,
    ldt: i32,
    nv: i32,
    wv: *mut f64,
    ldwv: i32,
    work: *mut f64,
    lwork: i32,
) {
    // ==== Estimate optimal workspace. ====
    let mut jw = nw.min(kbot - ktop + 1);
    let lwkopt;
    if jw <= 2 {
        lwkopt = 1;
    } else {
        // ==== Workspace query call to DGEHRD ====
        dgehrd(jw, 1, jw - 1, t, ldt, work, work, -1);
        let lwk1 = v!(work, 1) as i32;
        // ==== Workspace query call to DORMHR ====
        v!(work, 1) = dormhr_rn_lwork(jw) as f64;
        let lwk2 = v!(work, 1) as i32;
        if aqr3 {
            // ==== Workspace query call to DLAQR4 ====
            dlaqr04(
                false, true, true, jw, 1, jw, t, ldt, sr, si, 1, jw, v, ldv, work, -1,
            );
            let lwk3 = v!(work, 1) as i32;
            // ==== Optimal workspace ====
            lwkopt = (jw + lwk1.max(lwk2)).max(lwk3);
        } else {
            lwkopt = jw + lwk1.max(lwk2);
        }
    }
    // ==== Quick return in case of workspace query. ====
    if lwork == -1 {
        v!(work, 1) = lwkopt as f64;
        return;
    }
    // ==== Nothing to do ...
    // ... for an empty active block ... ====
    *ns = 0;
    *nd = 0;
    v!(work, 1) = 1.0;
    if ktop > kbot {
        return;
    }
    // ... nor for an empty deflation window. ====
    if nw < 1 {
        return;
    }
    // ==== Machine constants ====
    let ulp = PREC;
    let smlnum = SAFMIN * (n as f64 / ulp);
    // ==== Setup deflation window ====
    jw = nw.min(kbot - ktop + 1);
    let kwtop = kbot - jw + 1;
    let mut s = if kwtop == ktop {
        0.0
    } else {
        m!(h, ldh, kwtop, kwtop - 1)
    };
    if kbot == kwtop {
        // ==== 1-by-1 deflation window: not much to do ====
        v!(sr, kwtop) = m!(h, ldh, kwtop, kwtop);
        v!(si, kwtop) = 0.0;
        *ns = 1;
        *nd = 0;
        if s.abs() <= smlnum.max(ulp * m!(h, ldh, kwtop, kwtop).abs()) {
            *ns = 0;
            *nd = 1;
            if kwtop > ktop {
                m!(h, ldh, kwtop, kwtop - 1) = 0.0;
            }
        }
        v!(work, 1) = 1.0;
        return;
    }
    // ==== Convert to spike-triangular form.  (In case of a rare QR
    // .    failure, this routine continues to do aggressive early
    // .    deflation using that part of the deflation window that
    // .    converged using INFQR here and there to keep track.) ====
    dlacpy(b'U', jw, jw, pm!(h, ldh, kwtop, kwtop), ldh, t, ldt);
    dcopy(
        jw - 1,
        pm!(h, ldh, kwtop + 1, kwtop),
        ldh + 1,
        pm!(t, ldt, 2, 1),
        ldt + 1,
    );
    dlaset(b'A', jw, jw, 0.0, 1.0, v, ldv);
    let infqr = if aqr3 && jw > NMIN {
        dlaqr04(
            false,
            true,
            true,
            jw,
            1,
            jw,
            t,
            ldt,
            pv!(sr, kwtop),
            pv!(si, kwtop),
            1,
            jw,
            v,
            ldv,
            work,
            lwork,
        )
    } else {
        dlahqr(
            true,
            true,
            jw,
            1,
            jw,
            t,
            ldt,
            pv!(sr, kwtop),
            pv!(si, kwtop),
            1,
            jw,
            v,
            ldv,
        )
    };
    // ==== DTREXC needs a clean margin near the diagonal ====
    for j in 1..=jw - 3 {
        m!(t, ldt, j + 2, j) = 0.0;
        m!(t, ldt, j + 3, j) = 0.0;
    }
    if jw > 2 {
        m!(t, ldt, jw, jw - 2) = 0.0;
    }
    // ==== Deflation check ====
    *ns = jw;
    let mut ilst = infqr + 1;
    let mut info = 0;
    while ilst <= *ns {
        let bulge = if *ns == 1 {
            false
        } else {
            m!(t, ldt, *ns, *ns - 1) != 0.0
        };
        // ==== Small spike tip test for deflation ====
        if !bulge {
            // ==== Real eigenvalue ====
            let mut tipmag = m!(t, ldt, *ns, *ns).abs();
            if tipmag == 0.0 {
                tipmag = s.abs();
            }
            if (s * m!(v, ldv, 1, *ns)).abs() <= smlnum.max(ulp * tipmag) {
                // ==== Deflatable ====
                *ns -= 1;
            } else {
                // ==== Undeflatable.   Move it up out of the way.
                // .    (DTREXC can not fail in this case.) ====
                let mut ifst = *ns;
                info = dtrexc(true, jw, t, ldt, v, ldv, &mut ifst, &mut ilst);
                ilst += 1;
            }
        } else {
            // ==== Complex conjugate pair ====
            let mut tipmag = fma(
                m!(t, ldt, *ns, *ns - 1).abs().sqrt(),
                m!(t, ldt, *ns - 1, *ns).abs().sqrt(),
                m!(t, ldt, *ns, *ns).abs(),
            );
            if tipmag == 0.0 {
                tipmag = s.abs();
            }
            if (s * m!(v, ldv, 1, *ns))
                .abs()
                .max((s * m!(v, ldv, 1, *ns - 1)).abs())
                <= smlnum.max(ulp * tipmag)
            {
                // ==== Deflatable ====
                *ns -= 2;
            } else {
                // ==== Undeflatable. Move them up out of the way.
                // .    Fortunately, DTREXC does the right thing with
                // .    ILST in case of a rare exchange failure. ====
                let mut ifst = *ns;
                info = dtrexc(true, jw, t, ldt, v, ldv, &mut ifst, &mut ilst);
                ilst += 2;
            }
        }
        // ==== End deflation detection loop ====
    }
    // ==== Return to Hessenberg form ====
    if *ns == 0 {
        s = 0.0;
    }
    if *ns < jw {
        // ==== sorting diagonal blocks of T improves accuracy for
        // .    graded matrices.  Bubble sort deals well with exchange
        // .    failures. ====
        let mut sorted = false;
        let mut i = *ns + 1;
        while !sorted {
            sorted = true;
            let kend = i - 1;
            i = infqr + 1;
            let mut k = if i == *ns || m!(t, ldt, i + 1, i) == 0.0 {
                i + 1
            } else {
                i + 2
            };
            while k <= kend {
                let evi = if k == i + 1 {
                    m!(t, ldt, i, i).abs()
                } else {
                    fma(
                        m!(t, ldt, i + 1, i).abs().sqrt(),
                        m!(t, ldt, i, i + 1).abs().sqrt(),
                        m!(t, ldt, i, i).abs(),
                    )
                };
                let evk = if k == kend || m!(t, ldt, k + 1, k) == 0.0 {
                    m!(t, ldt, k, k).abs()
                } else {
                    fma(
                        m!(t, ldt, k + 1, k).abs().sqrt(),
                        m!(t, ldt, k, k + 1).abs().sqrt(),
                        m!(t, ldt, k, k).abs(),
                    )
                };
                if evi >= evk {
                    i = k;
                } else {
                    sorted = false;
                    let mut ifst = i;
                    let mut ilst2 = k;
                    info = dtrexc(true, jw, t, ldt, v, ldv, &mut ifst, &mut ilst2);
                    i = if info == 0 { ilst2 } else { k };
                }
                k = if i == kend || m!(t, ldt, i + 1, i) == 0.0 {
                    i + 1
                } else {
                    i + 2
                };
            }
        }
    }
    // ==== Restore shift/eigenvalue array from T ====
    let mut i = jw;
    while i >= infqr + 1 {
        if i == infqr + 1 || m!(t, ldt, i, i - 1) == 0.0 {
            v!(sr, kwtop + i - 1) = m!(t, ldt, i, i);
            v!(si, kwtop + i - 1) = 0.0;
            i -= 1;
        } else {
            let mut aa = m!(t, ldt, i - 1, i - 1);
            let mut cc = m!(t, ldt, i, i - 1);
            let mut bb = m!(t, ldt, i - 1, i);
            let mut dd = m!(t, ldt, i, i);
            let (rt1r, rt1i, rt2r, rt2i, _cs, _sn) = dlanv2(&mut aa, &mut bb, &mut cc, &mut dd);
            v!(sr, kwtop + i - 2) = rt1r;
            v!(si, kwtop + i - 2) = rt1i;
            v!(sr, kwtop + i - 1) = rt2r;
            v!(si, kwtop + i - 1) = rt2i;
            i -= 2;
        }
    }
    if *ns < jw || s == 0.0 {
        if *ns > 1 && s != 0.0 {
            // ==== Reflect spike back into lower triangle ====
            dcopy(*ns, v, ldv, work, 1);
            let mut beta = v!(work, 1);
            let tau = dlarfg(*ns, &mut beta, pv!(work, 2), 1);
            dlaset(b'L', jw - 2, jw - 2, 0.0, 0.0, pm!(t, ldt, 3, 1), ldt);
            dlarf1f_left(*ns, jw, work, 1, tau, t, ldt, pv!(work, jw + 1));
            dlarf1f_right(*ns, *ns, work, 1, tau, t, ldt, pv!(work, jw + 1));
            dlarf1f_right(jw, *ns, work, 1, tau, v, ldv, pv!(work, jw + 1));
            dgehrd(jw, 1, *ns, t, ldt, work, pv!(work, jw + 1), lwork - jw);
        }
        // ==== Copy updated reduced window into place ====
        if kwtop > 1 {
            m!(h, ldh, kwtop, kwtop - 1) = s * m!(v, ldv, 1, 1);
        }
        dlacpy(b'U', jw, jw, t, ldt, pm!(h, ldh, kwtop, kwtop), ldh);
        dcopy(
            jw - 1,
            pm!(t, ldt, 2, 1),
            ldt + 1,
            pm!(h, ldh, kwtop + 1, kwtop),
            ldh + 1,
        );
        // ==== Accumulate orthogonal matrix in order update H and Z, if
        // .    requested.  ====
        if *ns > 1 && s != 0.0 {
            dormhr_rn(
                jw,
                *ns,
                1,
                *ns,
                t,
                ldt,
                work,
                v,
                ldv,
                pv!(work, jw + 1),
                lwork - jw,
            );
        }
        // ==== Update vertical slab in H ====
        let ltop = if wantt { 1 } else { ktop };
        let mut krow = ltop;
        while krow <= kwtop - 1 {
            let kln = nv.min(kwtop - krow);
            dgemm(
                b'N',
                b'N',
                kln,
                jw,
                jw,
                1.0,
                pm!(h, ldh, krow, kwtop),
                ldh,
                v,
                ldv,
                0.0,
                wv,
                ldwv,
            );
            dlacpy(b'A', kln, jw, wv, ldwv, pm!(h, ldh, krow, kwtop), ldh);
            krow += nv;
        }
        // ==== Update horizontal slab in H ====
        if wantt {
            let mut kcol = kbot + 1;
            while kcol <= n {
                let kln = nh.min(n - kcol + 1);
                dgemm(
                    b'C',
                    b'N',
                    jw,
                    kln,
                    jw,
                    1.0,
                    v,
                    ldv,
                    pm!(h, ldh, kwtop, kcol),
                    ldh,
                    0.0,
                    t,
                    ldt,
                );
                dlacpy(b'A', jw, kln, t, ldt, pm!(h, ldh, kwtop, kcol), ldh);
                kcol += nh;
            }
        }
        // ==== Update vertical slab in Z ====
        if wantz {
            let mut krow = iloz;
            while krow <= ihiz {
                let kln = nv.min(ihiz - krow + 1);
                dgemm(
                    b'N',
                    b'N',
                    kln,
                    jw,
                    jw,
                    1.0,
                    pm!(z, ldz, krow, kwtop),
                    ldz,
                    v,
                    ldv,
                    0.0,
                    wv,
                    ldwv,
                );
                dlacpy(b'A', kln, jw, wv, ldwv, pm!(z, ldz, krow, kwtop), ldz);
                krow += nv;
            }
        }
    }
    // ==== Return the number of deflations ... ====
    *nd = jw - *ns;
    // ==== ... and the number of shifts. (Subtracting INFQR from the
    // .    spike length takes care of the case of a rare QR failure while
    // .    calculating eigenvalues of the deflation window.)  ====
    *ns -= infqr;
    // ==== Return optimal workspace. ====
    v!(work, 1) = lwkopt as f64;
}

/// `DLAQR0` (`aqr0`) or `DLAQR4`: the eigenvalues of the Hessenberg
/// submatrix in rows and columns `ilo..ihi` of `h` by small-bulge
/// multishift QR with aggressive early deflation, into `wr`, `wi`; with
/// `wantt` the Schur form in `h`, with `wantz` the transformations applied
/// to rows `iloz..ihiz` of `z`. With `lwork = -1` only the workspace query
/// runs, into `work(1)`. Returns `INFO`: 0, or the `kbot` above which the
/// eigenvalues converged when it ran out of iterations.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dlaqr04(
    aqr0: bool,
    wantt: bool,
    wantz: bool,
    n: i32,
    ilo: i32,
    ihi: i32,
    h: *mut f64,
    ldh: i32,
    wr: *mut f64,
    wi: *mut f64,
    iloz: i32,
    ihiz: i32,
    z: *mut f64,
    ldz: i32,
    work: *mut f64,
    lwork: i32,
) -> i32 {
    const WILK1: f64 = 0.75;
    const WILK2: f64 = -0.4375;
    let mut zdum = [0.0f64; 1];
    let mut info = 0;
    // ==== Quick return for N = 0: nothing to do. ====
    if n == 0 {
        v!(work, 1) = 1.0;
        return info;
    }
    let lwkopt;
    if n <= NTINY {
        // ==== Tiny matrices must use DLAHQR. ====
        lwkopt = 1;
        if lwork != -1 {
            info = dlahqr(
                wantt, wantz, n, ilo, ihi, h, ldh, wr, wi, iloz, ihiz, z, ldz,
            );
        }
    } else {
        // ==== Use small bulge multi-shift QR with aggressive early
        // .    deflation on larger-than-tiny matrices. ====
        //
        // ==== NWR = recommended deflation window size.  At this point,
        // .    N .GT. NTINY = 15, so there is enough subdiagonal workspace
        // .    for NWR.GE.2 as required. (In fact, there is enough
        // .    subdiagonal space for NWR.GE.4.) ====
        let mut nwr = iparmq_nw(ihi - ilo + 1);
        nwr = 2.max(nwr);
        nwr = (ihi - ilo + 1).min((n - 1) / 3).min(nwr);
        // ==== NSR = recommended number of simultaneous shifts.  At this
        // .    point N .GT. NTINY = 15, so there is enough subdiagonal
        // .    workspace for NSR to be even and greater than or equal to
        // .    two as required. ====
        let mut nsr = iparmq_ns(ihi - ilo + 1);
        nsr = nsr.min((n - 3) / 6).min(ihi - ilo);
        nsr = 2.max(nsr - nsr % 2);
        // ==== Estimate optimal workspace ====
        //
        // ==== Workspace query call to DLAQR3 ====
        let mut ls = 0;
        let mut ld = 0;
        dlaqr23(
            aqr0,
            wantt,
            wantz,
            n,
            ilo,
            ihi,
            nwr + 1,
            h,
            ldh,
            iloz,
            ihiz,
            z,
            ldz,
            &mut ls,
            &mut ld,
            wr,
            wi,
            h,
            ldh,
            n,
            h,
            ldh,
            n,
            h,
            ldh,
            work,
            -1,
        );
        // ==== Optimal workspace = MAX(DLAQR5, DLAQR3) ====
        lwkopt = (3 * nsr / 2).max(v!(work, 1) as i32);
        // ==== Quick return in case of workspace query. ====
        if lwork == -1 {
            v!(work, 1) = lwkopt as f64;
            return info;
        }
        // ==== DLAHQR/DLAQR0 crossover point ====
        let nmin = NTINY.max(NMIN);
        // ==== Nibble crossover point ====
        let nibble = 0.max(NIBBLE);
        // ==== Accumulate reflections during ttswp?  Use block 2-by-2
        // .    structure during matrix-matrix multiply? ====
        let kacc22 = 0.max(iparmq_kacc22(ihi - ilo + 1)).min(2);
        // ==== NWMAX = the largest possible deflation window for which
        // .    there is sufficient workspace. ====
        let nwmax = ((n - 1) / 3).min(lwork / 2);
        let mut nw = nwmax;
        // ==== NSMAX = the Largest number of simultaneous shifts for which
        // .    there is sufficient workspace. ====
        let mut nsmax = ((n - 3) / 6).min(2 * lwork / 3);
        nsmax -= nsmax % 2;
        // ==== NDFL: an iteration count restarted at deflation. ====
        let mut ndfl = 1;
        // ==== ITMAX = iteration limit ====
        let itmax = 30.max(2 * KEXSH0) * 10.max(ihi - ilo + 1);
        // ==== Last row and column in the active block ====
        let mut kbot = ihi;
        let mut ndec = -1;
        // ==== Main Loop ====
        let mut done = false;
        for _it in 1..=itmax {
            // ==== Done when KBOT falls below ILO ====
            if kbot < ilo {
                done = true;
                break;
            }
            // ==== Locate active block ====
            let mut k = kbot;
            while k >= ilo + 1 {
                if m!(h, ldh, k, k - 1) == 0.0 {
                    break;
                }
                k -= 1;
            }
            if k < ilo + 1 {
                k = ilo;
            }
            let ktop = k;
            // ==== Select deflation window size:
            // .    Typical Case:
            // .      If possible and advisable, nibble the entire
            // .      active block.  If not, use size MIN(NWR,NWMAX)
            // .      or MIN(NWR+1,NWMAX) depending upon which has
            // .      the smaller corresponding subdiagonal entry
            // .      (a heuristic).
            // .
            // .    Exceptional Case:
            // .      If there have been no deflations in KEXNW or
            // .      more iterations, then vary the deflation window
            // .      size.   At first, because, larger windows are,
            // .      in general, more powerful than smaller ones,
            // .      rapidly increase the window to the maximum possible.
            // .      Then, gradually reduce the window size. ====
            let nh = kbot - ktop + 1;
            let nwupbd = nh.min(nwmax);
            if ndfl < KEXNW {
                nw = nwupbd.min(nwr);
            } else {
                nw = nwupbd.min(2 * nw);
            }
            if nw < nwmax {
                if nw >= nh - 1 {
                    nw = nh;
                } else {
                    let kwtop = kbot - nw + 1;
                    if m!(h, ldh, kwtop, kwtop - 1).abs() > m!(h, ldh, kwtop - 1, kwtop - 2).abs() {
                        nw += 1;
                    }
                }
            }
            if ndfl < KEXNW {
                ndec = -1;
            } else if ndec >= 0 || nw >= nwupbd {
                ndec += 1;
                if nw - ndec < 2 {
                    ndec = 0;
                }
                nw -= ndec;
            }
            // ==== Aggressive early deflation:
            // .    split workspace under the subdiagonal into
            // .      - an nw-by-nw work array V in the lower
            // .        left-hand-corner,
            // .      - an NW-by-at-least-NW-but-more-is-better
            // .        (NW-by-NHO) horizontal work array along
            // .        the bottom edge,
            // .      - an at-least-NW-but-more-is-better (NHV-by-NW)
            // .        vertical work array along the left-hand-edge.
            // .        ====
            let kv = n - nw + 1;
            let kt = nw + 1;
            let nho = (n - nw - 1) - kt + 1;
            let kwv = nw + 2;
            let nve = (n - nw) - kwv + 1;
            // ==== Aggressive early deflation ====
            dlaqr23(
                aqr0,
                wantt,
                wantz,
                n,
                ktop,
                kbot,
                nw,
                h,
                ldh,
                iloz,
                ihiz,
                z,
                ldz,
                &mut ls,
                &mut ld,
                wr,
                wi,
                pm!(h, ldh, kv, 1),
                ldh,
                nho,
                pm!(h, ldh, kv, kt),
                ldh,
                nve,
                pm!(h, ldh, kwv, 1),
                ldh,
                work,
                lwork,
            );
            // ==== Adjust KBOT accounting for new deflations. ====
            kbot -= ld;
            // ==== KS points to the shifts. ====
            let mut ks = kbot - ls + 1;
            // ==== Skip an expensive QR sweep if there is a (partly
            // .    heuristic) reason to expect that many eigenvalues
            // .    will deflate without it.  Here, the QR sweep is
            // .    skipped if many eigenvalues have just been deflated
            // .    or if the remaining active block is small.
            if (ld == 0) || ((100 * ld <= nw * nibble) && (kbot - ktop + 1 > nmin.min(nwmax))) {
                // ==== NS = nominal number of simultaneous shifts.
                // .    This may be lowered (slightly) if DLAQR3
                // .    did not provide that many shifts. ====
                let mut ns = nsmax.min(nsr).min(2.max(kbot - ktop));
                ns -= ns % 2;
                // ==== If there have been no deflations
                // .    in a multiple of KEXSH iterations,
                // .    then try exceptional shifts.
                // .    Otherwise use shifts provided by
                // .    DLAQR3 above or from the eigenvalues
                // .    of a trailing principal submatrix. ====
                if ndfl % KEXSH0 == 0 {
                    ks = kbot - ns + 1;
                    let mut i = kbot;
                    while i >= (ks + 1).max(ktop + 2) {
                        let ss = m!(h, ldh, i, i - 1).abs() + m!(h, ldh, i - 1, i - 2).abs();
                        let mut aa = fma(ss, WILK1, m!(h, ldh, i, i));
                        let mut bb = ss;
                        let mut cc = WILK2 * ss;
                        let mut dd = aa;
                        let (rt1r, rt1i, rt2r, rt2i, _cs, _sn) =
                            dlanv2(&mut aa, &mut bb, &mut cc, &mut dd);
                        v!(wr, i - 1) = rt1r;
                        v!(wi, i - 1) = rt1i;
                        v!(wr, i) = rt2r;
                        v!(wi, i) = rt2i;
                        i -= 2;
                    }
                    if ks == ktop {
                        v!(wr, ks + 1) = m!(h, ldh, ks + 1, ks + 1);
                        v!(wi, ks + 1) = 0.0;
                        v!(wr, ks) = v!(wr, ks + 1);
                        v!(wi, ks) = v!(wi, ks + 1);
                    }
                } else {
                    // ==== Got NS/2 or fewer shifts? Use DLAQR4 or
                    // .    DLAHQR on a trailing principal submatrix to
                    // .    get more. (Since NS.LE.NSMAX.LE.(N-3)/6,
                    // .    there is enough space below the subdiagonal
                    // .    to fit an NS-by-NS scratch array.) ====
                    if kbot - ks + 1 <= ns / 2 {
                        ks = kbot - ns + 1;
                        let kt = n - ns + 1;
                        dlacpy(
                            b'A',
                            ns,
                            ns,
                            pm!(h, ldh, ks, ks),
                            ldh,
                            pm!(h, ldh, kt, 1),
                            ldh,
                        );
                        let inf = if aqr0 && ns > nmin {
                            dlaqr04(
                                false,
                                false,
                                false,
                                ns,
                                1,
                                ns,
                                pm!(h, ldh, kt, 1),
                                ldh,
                                pv!(wr, ks),
                                pv!(wi, ks),
                                1,
                                1,
                                zdum.as_mut_ptr(),
                                1,
                                work,
                                lwork,
                            )
                        } else {
                            dlahqr(
                                false,
                                false,
                                ns,
                                1,
                                ns,
                                pm!(h, ldh, kt, 1),
                                ldh,
                                pv!(wr, ks),
                                pv!(wi, ks),
                                1,
                                1,
                                zdum.as_mut_ptr(),
                                1,
                            )
                        };
                        ks += inf;
                        // ==== In case of a rare QR failure use
                        // .    eigenvalues of the trailing 2-by-2
                        // .    principal submatrix.  ====
                        if ks >= kbot {
                            let mut aa = m!(h, ldh, kbot - 1, kbot - 1);
                            let mut cc = m!(h, ldh, kbot, kbot - 1);
                            let mut bb = m!(h, ldh, kbot - 1, kbot);
                            let mut dd = m!(h, ldh, kbot, kbot);
                            let (rt1r, rt1i, rt2r, rt2i, _cs, _sn) =
                                dlanv2(&mut aa, &mut bb, &mut cc, &mut dd);
                            v!(wr, kbot - 1) = rt1r;
                            v!(wi, kbot - 1) = rt1i;
                            v!(wr, kbot) = rt2r;
                            v!(wi, kbot) = rt2i;
                            ks = kbot - 1;
                        }
                    }
                    if kbot - ks + 1 > ns {
                        // ==== Sort the shifts (Helps a little)
                        // .    Bubble sort keeps complex conjugate
                        // .    pairs together. ====
                        let mut sorted = false;
                        let mut k = kbot;
                        while k >= ks + 1 {
                            if sorted {
                                break;
                            }
                            sorted = true;
                            for i in ks..=k - 1 {
                                if v!(wr, i).abs() + v!(wi, i).abs()
                                    < v!(wr, i + 1).abs() + v!(wi, i + 1).abs()
                                {
                                    sorted = false;
                                    let swap = v!(wr, i);
                                    v!(wr, i) = v!(wr, i + 1);
                                    v!(wr, i + 1) = swap;
                                    let swap = v!(wi, i);
                                    v!(wi, i) = v!(wi, i + 1);
                                    v!(wi, i + 1) = swap;
                                }
                            }
                            k -= 1;
                        }
                    }
                    // ==== Shuffle shifts into pairs of real shifts
                    // .    and pairs of complex conjugate shifts
                    // .    assuming complex conjugate shifts are
                    // .    already adjacent to one another. (Yes,
                    // .    they are.)  ====
                    let mut i = kbot;
                    while i >= ks + 2 {
                        if v!(wi, i) != -v!(wi, i - 1) {
                            let swap = v!(wr, i);
                            v!(wr, i) = v!(wr, i - 1);
                            v!(wr, i - 1) = v!(wr, i - 2);
                            v!(wr, i - 2) = swap;
                            let swap = v!(wi, i);
                            v!(wi, i) = v!(wi, i - 1);
                            v!(wi, i - 1) = v!(wi, i - 2);
                            v!(wi, i - 2) = swap;
                        }
                        i -= 2;
                    }
                }
                // ==== If there are only two shifts and both are
                // .    real, then use only one.  ====
                if kbot - ks + 1 == 2 {
                    if v!(wi, kbot) == 0.0 {
                        if (v!(wr, kbot) - m!(h, ldh, kbot, kbot)).abs()
                            < (v!(wr, kbot - 1) - m!(h, ldh, kbot, kbot)).abs()
                        {
                            v!(wr, kbot - 1) = v!(wr, kbot);
                        } else {
                            v!(wr, kbot) = v!(wr, kbot - 1);
                        }
                    }
                }
                // ==== Use up to NS of the the smallest magnitude
                // .    shifts.  If there aren't NS shifts available,
                // .    then use them all, possibly dropping one to
                // .    make the number of shifts even. ====
                ns = ns.min(kbot - ks + 1);
                ns -= ns % 2;
                ks = kbot - ns + 1;
                // ==== Small-bulge multi-shift QR sweep:
                // .    split workspace under the subdiagonal into
                // .    - a KDU-by-KDU work array U in the lower
                // .      left-hand-corner,
                // .    - a KDU-by-at-least-KDU-but-more-is-better
                // .      (KDU-by-NHo) horizontal work array WH along
                // .      the bottom edge,
                // .    - and an at-least-KDU-but-more-is-better-by-KDU
                // .      (NVE-by-KDU) vertical work WV arrow along
                // .      the left-hand-edge. ====
                let kdu = 2 * ns;
                let ku = n - kdu + 1;
                let kwh = kdu + 1;
                let nho = (n - kdu + 1 - 4) - (kdu + 1) + 1;
                let kwv = kdu + 4;
                let nve = n - kdu - kwv + 1;
                // ==== Small-bulge multi-shift QR sweep ====
                dlaqr5(
                    wantt,
                    wantz,
                    kacc22,
                    n,
                    ktop,
                    kbot,
                    ns,
                    pv!(wr, ks),
                    pv!(wi, ks),
                    h,
                    ldh,
                    iloz,
                    ihiz,
                    z,
                    ldz,
                    work,
                    3,
                    pm!(h, ldh, ku, 1),
                    ldh,
                    nve,
                    pm!(h, ldh, kwv, 1),
                    ldh,
                    nho,
                    pm!(h, ldh, ku, kwh),
                    ldh,
                );
            }
            // ==== Note progress (or the lack of it). ====
            if ld > 0 {
                ndfl = 1;
            } else {
                ndfl += 1;
            }
            // ==== End of main loop ====
        }
        // ==== Iteration limit exceeded.  Set INFO to show where
        // .    the problem occurred and exit. ====
        if !done {
            info = kbot;
        }
    }
    // ==== Return the optimal value of LWORK. ====
    v!(work, 1) = lwkopt as f64;
    info
}

/// `DHSEQR`'s local `HL( NL, NL )` and `WORKL( NL )`, on 16-byte
/// boundaries as gfortran places them.
#[repr(C, align(16))]
struct HlBuf([f64; (NL * NL) as usize]);
#[repr(C, align(16))]
struct WorklBuf([f64; NL as usize]);

/// `DHSEQR('E', 'N', ...)`: the eigenvalues of the Hessenberg matrix `h`
/// (already triangular outside rows and columns `ilo..ihi`) into `wr`,
/// `wi`. With `lwork = -1` only the workspace query runs, into `work(1)`.
/// Returns `INFO`: 0, or the `i` above which the eigenvalues converged
/// when the QR algorithm ran out of iterations.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dhseqr_en(
    n: i32,
    ilo: i32,
    ihi: i32,
    h: *mut f64,
    ldh: i32,
    wr: *mut f64,
    wi: *mut f64,
    work: *mut f64,
    lwork: i32,
) -> i32 {
    let wantt = false;
    let wantz = false;
    let mut zdum = [0.0f64; 1];
    let z = zdum.as_mut_ptr();
    let ldz = 1;
    v!(work, 1) = n.max(1) as f64;
    let mut info = 0;
    if n == 0 {
        // ==== Quick return if possible ====
        return info;
    }
    if lwork == -1 {
        // ==== Quick return in case of a workspace query ====
        info = dlaqr04(
            true, wantt, wantz, n, ilo, ihi, h, ldh, wr, wi, ilo, ihi, z, ldz, work, lwork,
        );
        // ==== Ensure reported workspace size is backward-compatible with
        // .    previous LAPACK versions. ====
        v!(work, 1) = (n.max(1) as f64).max(v!(work, 1));
        return info;
    }
    // ==== copy eigenvalues isolated by DGEBAL ====
    for i in 1..=ilo - 1 {
        v!(wr, i) = m!(h, ldh, i, i);
        v!(wi, i) = 0.0;
    }
    for i in ihi + 1..=n {
        v!(wr, i) = m!(h, ldh, i, i);
        v!(wi, i) = 0.0;
    }
    // ==== Quick return if possible ====
    if ilo == ihi {
        v!(wr, ilo) = m!(h, ldh, ilo, ilo);
        v!(wi, ilo) = 0.0;
        return info;
    }
    // ==== DLAHQR/DLAQR0 crossover point ====
    let nmin = NTINY.max(NMIN);
    // ==== DLAQR0 for big matrices; DLAHQR for small ones ====
    if n > nmin {
        info = dlaqr04(
            true, wantt, wantz, n, ilo, ihi, h, ldh, wr, wi, ilo, ihi, z, ldz, work, lwork,
        );
    } else {
        // ==== Small matrix ====
        info = dlahqr(wantt, wantz, n, ilo, ihi, h, ldh, wr, wi, ilo, ihi, z, ldz);
        if info > 0 {
            // ==== A rare DLAHQR failure!  DLAQR0 sometimes succeeds
            // .    when DLAHQR fails. ====
            let kbot = info;
            if n >= NL {
                // ==== Larger matrices have enough subdiagonal scratch
                // .    space to call DLAQR0 directly. ====
                info = dlaqr04(
                    true, wantt, wantz, n, ilo, kbot, h, ldh, wr, wi, ilo, ihi, z, ldz, work, lwork,
                );
            } else {
                // ==== Tiny matrices don't have enough subdiagonal
                // .    scratch space to benefit from DLAQR0.  Hence,
                // .    tiny matrices must be copied into a larger
                // .    array before calling DLAQR0. ====
                let mut hlbuf = HlBuf([0.0; (NL * NL) as usize]);
                let hl = hlbuf.0.as_mut_ptr();
                let mut worklbuf = WorklBuf([0.0; NL as usize]);
                let workl = worklbuf.0.as_mut_ptr();
                dlacpy(b'A', n, n, h, ldh, hl, NL);
                m!(hl, NL, n + 1, n) = 0.0;
                dlaset(b'A', NL, NL - n, 0.0, 0.0, pm!(hl, NL, 1, n + 1), NL);
                info = dlaqr04(
                    true, wantt, wantz, NL, ilo, kbot, hl, NL, wr, wi, ilo, ihi, z, ldz, workl, NL,
                );
                if wantt || info != 0 {
                    dlacpy(b'A', n, n, hl, NL, h, ldh);
                }
            }
        }
    }
    // ==== Clear out the trash, if necessary. ====
    if (wantt || info != 0) && n > 2 {
        dlaset(b'L', n - 2, n - 2, 0.0, 0.0, pm!(h, ldh, 3, 1), ldh);
    }
    // ==== Ensure reported workspace size is backward-compatible with
    // .    previous LAPACK versions. ====
    v!(work, 1) = (n.max(1) as f64).max(v!(work, 1));
    info
}
