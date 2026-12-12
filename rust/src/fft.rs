//! stats' fft.c: Singleton's mixed-radix fast Fourier transform
//! (`fft_factor`, `fftmx`, `fft_work`) as fourier.c's `fft()` calls it on a
//! vector: the real and imaginary parts interleaved and indexed in steps of
//! `|isn| = 2`, unscaled in both directions. Each multiply-add is fused as
//! R's arm64 build contracts it: the left product of `a*b ± c*d`, the
//! product of `x ± a*b` and of `x += a*b`.
//!
//! `fftmx` is Fortran turned into C with `goto`s; its labels are the states
//! of a loop here, its arrays 1-based as in the source.

use crate::nmath::util::rfma;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

/// `fft_factor`: the factors of `n`, its square factors first and last
/// (`kt` of them on each side) around the square-free ones, and the
/// scratch sizes `maxf` and `maxp`; `None` where R's `maxf` is 0.
struct Factors {
    nfac: [i64; 21],
    m: i64,
    kt: i64,
    maxf: i64,
    maxp: i64,
}

fn fft_factor(n: i64) -> Option<Factors> {
    if n <= 0 {
        return None;
    }
    let mut f = Factors {
        nfac: [0; 21],
        m: 0,
        kt: 0,
        maxf: 0,
        maxp: 0,
    };
    let mut k = n;
    if k == 1 {
        return Some(f);
    }
    while k % 16 == 0 {
        f.nfac[f.m as usize] = 4;
        f.m += 1;
        k /= 16;
    }
    let mut kchanged = false;
    let mut sqrtk = (k as f64).sqrt() as i64;
    let mut j = 3;
    while j <= sqrtk {
        let jj = j * j;
        while k % jj == 0 {
            f.nfac[f.m as usize] = j;
            f.m += 1;
            k /= jj;
            kchanged = true;
        }
        if kchanged {
            kchanged = false;
            sqrtk = (k as f64).sqrt() as i64;
        }
        j += 2;
    }
    if k <= 4 {
        f.kt = f.m;
        f.nfac[f.m as usize] = k;
        if k != 1 {
            f.m += 1;
        }
    } else {
        if k % 4 == 0 {
            f.nfac[f.m as usize] = 2;
            f.m += 1;
            k /= 4;
        }
        f.kt = f.m;
        f.maxp = (f.kt + f.kt + 2).max(k - 1);
        let mut j = 2;
        loop {
            if k % j == 0 {
                f.nfac[f.m as usize] = j;
                f.m += 1;
                k /= j;
            }
            if j > i32::MAX as i64 - 2 {
                break;
            }
            j = ((j + 1) / 2) * 2 + 1;
            if j > k {
                break;
            }
        }
    }
    if f.m <= f.kt + 1 {
        f.maxp = f.m + f.kt + 1;
    }
    if f.m + f.kt > 20 {
        return None;
    }
    if f.kt != 0 {
        let mut j = f.kt;
        while j != 0 {
            j -= 1;
            f.nfac[f.m as usize] = f.nfac[j as usize];
            f.m += 1;
        }
    }
    let kt = f.kt as usize;
    f.maxf = f.nfac[(f.m - f.kt - 1) as usize];
    if kt > 0 {
        f.maxf = f.maxf.max(f.nfac[kt - 1]);
    }
    if kt > 1 {
        f.maxf = f.maxf.max(f.nfac[kt - 2]);
    }
    if kt > 2 {
        f.maxf = f.maxf.max(f.nfac[kt - 3]);
    }
    Some(f)
}

#[derive(Clone, Copy)]
enum L {
    Start,
    L60,
    L70,
    L80,
    L100,
    L110,
    L120,
    L130,
    L140,
    L150,
    L160,
    L170,
    L180,
    L190,
    L200,
    F5,
    L220,
    FOdd,
    L250,
    L260,
    L270,
    L290,
    L300,
    Fin,
    L370,
    L380,
    L400,
    L400Loop,
    L440,
    L460,
    L470,
    L480,
    L500,
    L500Cycle,
    L500End,
    Ord,
    L520,
    L570,
}

const M_PI_4: f64 = std::f64::consts::FRAC_PI_4;
const M_SQRT_3: f64 = 1.732_050_807_568_877_2;

/// `fftmx` on the interleaved `z` (`a[k]` is `z[k - 1]`, `b[k]` is `z[k]`).
#[allow(clippy::too_many_arguments, clippy::cognitive_complexity)]
fn fftmx(z: &mut [f64], ntot: i64, n: i64, nspan: i64, isn: i64, f: &mut Factors) {
    let m = f.m;
    let mut kt = f.kt;
    let nfac = &mut f.nfac;
    let mf = f.maxf.max(1) as usize;
    let mut at = vec![0.0; mf + 1];
    let mut ck = vec![0.0; mf + 1];
    let mut bt = vec![0.0; mf + 1];
    let mut sk = vec![0.0; mf + 1];
    let mut np = vec![0i64; f.maxp.max(1) as usize + 2];

    macro_rules! a {
        ($k:expr) => {
            z[($k - 1) as usize]
        };
    }
    macro_rules! b {
        ($k:expr) => {
            z[($k) as usize]
        };
    }

    let (mut aa, mut aj, mut ajm, mut ajp, mut ak, mut akm, mut akp): (
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
    ) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut bb, mut bj, mut bjm, mut bjp, mut bk, mut bkm, mut bkp): (
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
    ) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut c1, mut c2, mut c3, mut cd): (f64, f64, f64, f64) = (0.0, 0.0, 0.0, 0.0);
    let (mut dr, mut s1, mut s2, mut s3, mut sd): (f64, f64, f64, f64, f64) =
        (0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut j, mut jj, mut k, mut k1, mut k2, mut k3, mut k4, mut kk): (
        i64,
        i64,
        i64,
        i64,
        i64,
        i64,
        i64,
        i64,
    ) = (0, 0, 0, 0, 0, 0, 0, 0);
    let mut jf: i64;
    let mut kspnn: i64 = 0;
    let mut mm: i64 = 0;

    let inc = isn.abs();
    let mut nt = inc * ntot;
    let ks = inc * nspan;
    let mut rad = M_PI_4;
    let mut s72 = rad / 0.625;
    let c72 = s72.cos();
    s72 = s72.sin();
    let mut s120 = 0.5 * M_SQRT_3;
    if isn <= 0 {
        s72 = -s72;
        s120 = -s120;
        rad = -rad;
    }
    let mut kspan = ks;
    let mut nn = nt - inc;
    let mut jc = ks / n;
    let lim = 32;
    let klim = lim * jc;
    let mut i: i64 = 0;
    jf = 0;
    let mut maxf = nfac[(m - kt - 1) as usize];
    if kt > 0 {
        maxf = maxf.max(nfac[(kt - 1) as usize]);
    }

    let mut s = L::Start;
    loop {
        match s {
            L::Start => {
                dr = (8.0 * jc as f64) / kspan as f64;
                cd = (0.5 * dr * rad).sin();
                cd = 2.0 * cd * cd;
                sd = (dr * rad).sin();
                kk = 1;
                i += 1;
                if nfac[(i - 1) as usize] != 2 {
                    s = L::L110;
                    continue;
                }
                kspan /= 2;
                k1 = kspan + 2;
                loop {
                    loop {
                        k2 = kk + kspan;
                        ak = a!(k2);
                        bk = b!(k2);
                        a!(k2) = a!(kk) - ak;
                        b!(k2) = b!(kk) - bk;
                        a!(kk) += ak;
                        b!(kk) += bk;
                        kk = k2 + kspan;
                        if kk > nn {
                            break;
                        }
                    }
                    kk -= nn;
                    if kk > jc {
                        break;
                    }
                }
                s = if kk > kspan { L::Fin } else { L::L60 };
            }
            L::L60 => {
                c1 = 1.0 - cd;
                s1 = sd;
                mm = (k1 / 2).min(klim);
                s = L::L80;
            }
            L::L70 => {
                ak = c1 - rfma(cd, c1, sd * s1);
                s1 = rfma(sd, c1, -(cd * s1)) + s1;
                c1 = ak;
                s = L::L80;
            }
            L::L80 => {
                loop {
                    k2 = kk + kspan;
                    ak = a!(kk) - a!(k2);
                    bk = b!(kk) - b!(k2);
                    a!(kk) += a!(k2);
                    b!(kk) += b!(k2);
                    a!(k2) = rfma(c1, ak, -(s1 * bk));
                    b!(k2) = rfma(s1, ak, c1 * bk);
                    kk = k2 + kspan;
                    if kk >= nt {
                        break;
                    }
                }
                k2 = kk - nt;
                c1 = -c1;
                kk = k1 - k2;
                if kk > k2 {
                    s = L::L80;
                    continue;
                }
                kk += jc;
                if kk <= mm {
                    s = L::L70;
                    continue;
                }
                if kk >= k2 {
                    k1 = k1 + inc + inc;
                    kk = (k1 - kspan) / 2 + jc;
                    s = if kk <= jc + jc { L::L60 } else { L::Start };
                    continue;
                }
                s1 = ((kk - 1) / jc) as f64 * dr * rad;
                c1 = s1.cos();
                s1 = s1.sin();
                mm = (k1 / 2).min(mm + klim);
                s = L::L80;
            }
            L::L100 => {
                k1 = kk + kspan;
                k2 = k1 + kspan;
                ak = a!(kk);
                bk = b!(kk);
                aj = a!(k1) + a!(k2);
                bj = b!(k1) + b!(k2);
                a!(kk) = ak + aj;
                b!(kk) = bk + bj;
                ak = rfma(-0.5, aj, ak);
                bk = rfma(-0.5, bj, bk);
                aj = (a!(k1) - a!(k2)) * s120;
                bj = (b!(k1) - b!(k2)) * s120;
                a!(k1) = ak - bj;
                b!(k1) = bk + aj;
                a!(k2) = ak + bj;
                b!(k2) = bk - aj;
                kk = k2 + kspan;
                if kk < nn {
                    s = L::L100;
                    continue;
                }
                kk -= nn;
                s = if kk <= kspan { L::L100 } else { L::L290 };
            }
            L::L110 => {
                if nfac[(i - 1) as usize] != 4 {
                    s = L::FOdd;
                    continue;
                }
                kspnn = kspan;
                kspan /= 4;
                s = L::L120;
            }
            L::L120 => {
                c1 = 1.0;
                s1 = 0.0;
                mm = kspan.min(klim);
                s = L::L150;
            }
            L::L130 => {
                c2 = c1 - rfma(cd, c1, sd * s1);
                s1 = rfma(sd, c1, -(cd * s1)) + s1;
                c1 = c2;
                s = L::L140;
            }
            L::L140 => {
                c2 = rfma(c1, c1, -(s1 * s1));
                s2 = c1 * s1 * 2.0;
                c3 = rfma(c2, c1, -(s2 * s1));
                s3 = rfma(c2, s1, s2 * c1);
                s = L::L150;
            }
            L::L150 => {
                k1 = kk + kspan;
                k2 = k1 + kspan;
                k3 = k2 + kspan;
                akp = a!(kk) + a!(k2);
                akm = a!(kk) - a!(k2);
                ajp = a!(k1) + a!(k3);
                ajm = a!(k1) - a!(k3);
                a!(kk) = akp + ajp;
                ajp = akp - ajp;
                bkp = b!(kk) + b!(k2);
                bkm = b!(kk) - b!(k2);
                bjp = b!(k1) + b!(k3);
                bjm = b!(k1) - b!(k3);
                b!(kk) = bkp + bjp;
                bjp = bkp - bjp;
                if isn < 0 {
                    s = L::L180;
                    continue;
                }
                akp = akm - bjm;
                akm += bjm;
                bkp = bkm + ajm;
                bkm -= ajm;
                s = if s1 == 0.0 { L::L190 } else { L::L160 };
            }
            L::L160 => {
                a!(k1) = rfma(akp, c1, -(bkp * s1));
                b!(k1) = rfma(akp, s1, bkp * c1);
                a!(k2) = rfma(ajp, c2, -(bjp * s2));
                b!(k2) = rfma(ajp, s2, bjp * c2);
                a!(k3) = rfma(akm, c3, -(bkm * s3));
                b!(k3) = rfma(akm, s3, bkm * c3);
                kk = k3 + kspan;
                s = if kk <= nt { L::L150 } else { L::L170 };
            }
            L::L170 => {
                kk = kk - nt + jc;
                if kk <= mm {
                    s = L::L130;
                    continue;
                }
                if kk < kspan {
                    s = L::L200;
                    continue;
                }
                kk = kk - kspan + inc;
                if kk <= jc {
                    s = L::L120;
                    continue;
                }
                s = if kspan == jc { L::Fin } else { L::Start };
            }
            L::L180 => {
                akp = akm + bjm;
                akm -= bjm;
                bkp = bkm - ajm;
                bkm += ajm;
                s = if s1 != 0.0 { L::L160 } else { L::L190 };
            }
            L::L190 => {
                a!(k1) = akp;
                b!(k1) = bkp;
                a!(k2) = ajp;
                b!(k2) = bjp;
                a!(k3) = akm;
                b!(k3) = bkm;
                kk = k3 + kspan;
                s = if kk <= nt { L::L150 } else { L::L170 };
            }
            L::L200 => {
                s1 = ((kk - 1) / jc) as f64 * dr * rad;
                c1 = s1.cos();
                s1 = s1.sin();
                mm = kspan.min(mm + klim);
                s = L::L140;
            }
            L::F5 => {
                c2 = rfma(c72, c72, -(s72 * s72));
                s2 = 2.0 * c72 * s72;
                s = L::L220;
            }
            L::L220 => {
                k1 = kk + kspan;
                k2 = k1 + kspan;
                k3 = k2 + kspan;
                k4 = k3 + kspan;
                akp = a!(k1) + a!(k4);
                akm = a!(k1) - a!(k4);
                bkp = b!(k1) + b!(k4);
                bkm = b!(k1) - b!(k4);
                ajp = a!(k2) + a!(k3);
                ajm = a!(k2) - a!(k3);
                bjp = b!(k2) + b!(k3);
                bjm = b!(k2) - b!(k3);
                aa = a!(kk);
                bb = b!(kk);
                a!(kk) = aa + akp + ajp;
                b!(kk) = bb + bkp + bjp;
                ak = rfma(akp, c72, ajp * c2) + aa;
                bk = rfma(bkp, c72, bjp * c2) + bb;
                aj = rfma(akm, s72, ajm * s2);
                bj = rfma(bkm, s72, bjm * s2);
                a!(k1) = ak - bj;
                a!(k4) = ak + bj;
                b!(k1) = bk + aj;
                b!(k4) = bk - aj;
                ak = rfma(akp, c2, ajp * c72) + aa;
                bk = rfma(bkp, c2, bjp * c72) + bb;
                aj = rfma(akm, s2, -(ajm * s72));
                bj = rfma(bkm, s2, -(bjm * s72));
                a!(k2) = ak - bj;
                a!(k3) = ak + bj;
                b!(k2) = bk + aj;
                b!(k3) = bk - aj;
                kk = k4 + kspan;
                if kk < nn {
                    s = L::L220;
                    continue;
                }
                kk -= nn;
                s = if kk <= kspan { L::L220 } else { L::L290 };
            }
            L::FOdd => {
                k = nfac[(i - 1) as usize];
                kspnn = kspan;
                kspan /= k;
                if k == 3 {
                    s = L::L100;
                    continue;
                }
                if k == 5 {
                    s = L::F5;
                    continue;
                }
                if k == jf {
                    s = L::L250;
                    continue;
                }
                jf = k;
                s1 = rad / (k as f64 / 8.0);
                c1 = s1.cos();
                s1 = s1.sin();
                ck[jf as usize] = 1.0;
                sk[jf as usize] = 0.0;
                j = 1;
                while j < k {
                    let (ku, ju) = (k as usize, j as usize);
                    ck[ju] = rfma(ck[ku], c1, sk[ku] * s1);
                    sk[ju] = rfma(ck[ku], s1, -(sk[ku] * c1));
                    k -= 1;
                    ck[k as usize] = ck[ju];
                    sk[k as usize] = -sk[ju];
                    j += 1;
                }
                s = L::L250;
            }
            L::L250 => {
                k1 = kk;
                k2 = kk + kspnn;
                aa = a!(kk);
                bb = b!(kk);
                ak = aa;
                bk = bb;
                j = 1;
                k1 += kspan;
                s = L::L260;
            }
            L::L260 => {
                k2 -= kspan;
                j += 1;
                at[j as usize] = a!(k1) + a!(k2);
                ak += at[j as usize];
                bt[j as usize] = b!(k1) + b!(k2);
                bk += bt[j as usize];
                j += 1;
                at[j as usize] = a!(k1) - a!(k2);
                bt[j as usize] = b!(k1) - b!(k2);
                k1 += kspan;
                if k1 < k2 {
                    s = L::L260;
                    continue;
                }
                a!(kk) = ak;
                b!(kk) = bk;
                k1 = kk;
                k2 = kk + kspnn;
                j = 1;
                s = L::L270;
            }
            L::L270 => {
                k1 += kspan;
                k2 -= kspan;
                jj = j;
                ak = aa;
                bk = bb;
                aj = 0.0;
                bj = 0.0;
                k = 2;
                while k < jf {
                    let (ku, jju) = (k as usize, jj as usize);
                    ak = rfma(at[ku], ck[jju], ak);
                    bk = rfma(bt[ku], ck[jju], bk);
                    k += 1;
                    let ku = k as usize;
                    aj = rfma(at[ku], sk[jju], aj);
                    bj = rfma(bt[ku], sk[jju], bj);
                    jj += j;
                    if jj > jf {
                        jj -= jf;
                    }
                    k += 1;
                }
                k = jf - j;
                a!(k1) = ak - bj;
                b!(k1) = bk + aj;
                a!(k2) = ak + bj;
                b!(k2) = bk - aj;
                j += 1;
                if j < k {
                    s = L::L270;
                    continue;
                }
                kk += kspnn;
                if kk <= nn {
                    s = L::L250;
                    continue;
                }
                kk -= nn;
                s = if kk <= kspan { L::L250 } else { L::L290 };
            }
            L::L290 => {
                if i == m {
                    s = L::Fin;
                    continue;
                }
                kk = jc + 1;
                s = L::L300;
            }
            L::L300 => {
                c2 = 1.0 - cd;
                s1 = sd;
                mm = kspan.min(klim);
                loop {
                    c1 = c2;
                    s2 = s1;
                    kk += kspan;
                    loop {
                        loop {
                            ak = a!(kk);
                            a!(kk) = rfma(c2, ak, -(s2 * b!(kk)));
                            b!(kk) = rfma(s2, ak, c2 * b!(kk));
                            kk += kspnn;
                            if kk > nt {
                                break;
                            }
                        }
                        ak = s1 * s2;
                        s2 = rfma(s1, c2, c1 * s2);
                        c2 = rfma(c1, c2, -ak);
                        kk += -nt + kspan;
                        if kk > kspnn {
                            break;
                        }
                    }
                    kk += -kspnn + jc;
                    if kk <= mm {
                        c2 = c1 - rfma(cd, c1, sd * s1);
                        s1 += rfma(sd, c1, -(cd * s1));
                        continue;
                    }
                    if kk >= kspan {
                        kk = kk - kspan + jc + inc;
                        s = if kk <= jc + jc { L::L300 } else { L::Start };
                        break;
                    }
                    s1 = ((kk - 1) / jc) as f64 * dr * rad;
                    c2 = s1.cos();
                    s1 = s1.sin();
                    mm = kspan.min(mm + klim);
                }
            }
            L::Fin => {
                np[1] = ks;
                if kt == 0 {
                    s = L::L440;
                    continue;
                }
                k = kt + kt + 1;
                if m < k {
                    k -= 1;
                }
                np[(k + 1) as usize] = jc;
                j = 1;
                while j < k {
                    np[(j + 1) as usize] = np[j as usize] / nfac[(j - 1) as usize];
                    np[k as usize] = np[(k + 1) as usize] * nfac[(j - 1) as usize];
                    j += 1;
                    k -= 1;
                }
                k3 = np[(k + 1) as usize];
                kspan = np[2];
                kk = jc + 1;
                k2 = kspan + 1;
                j = 1;
                s = if n == ntot { L::L370 } else { L::L400 };
            }
            L::L370 => {
                loop {
                    ak = a!(kk);
                    a!(kk) = a!(k2);
                    a!(k2) = ak;
                    bk = b!(kk);
                    b!(kk) = b!(k2);
                    b!(k2) = bk;
                    kk += inc;
                    k2 += kspan;
                    if k2 >= ks {
                        break;
                    }
                }
                s = L::L380;
            }
            L::L380 => {
                loop {
                    k2 -= np[j as usize];
                    j += 1;
                    k2 += np[(j + 1) as usize];
                    if k2 <= np[j as usize] {
                        break;
                    }
                }
                j = 1;
                let mut back = false;
                loop {
                    if kk < k2 {
                        back = true;
                        break;
                    }
                    kk += inc;
                    k2 += kspan;
                    if k2 >= ks {
                        break;
                    }
                }
                if back {
                    s = L::L370;
                    continue;
                }
                if kk < ks {
                    s = L::L380;
                    continue;
                }
                jc = k3;
                s = L::L440;
            }
            L::L400 => {
                k = kk + jc;
                loop {
                    ak = a!(kk);
                    a!(kk) = a!(k2);
                    a!(k2) = ak;
                    bk = b!(kk);
                    b!(kk) = b!(k2);
                    b!(k2) = bk;
                    kk += inc;
                    k2 += inc;
                    if kk >= k {
                        break;
                    }
                }
                kk += ks - jc;
                k2 += ks - jc;
                if kk < nt {
                    s = L::L400;
                    continue;
                }
                k2 += -nt + kspan;
                kk += -nt + jc;
                s = if k2 < ks { L::L400 } else { L::L400Loop };
            }
            L::L400Loop => {
                loop {
                    k2 -= np[j as usize];
                    j += 1;
                    k2 += np[(j + 1) as usize];
                    if k2 <= np[j as usize] {
                        break;
                    }
                }
                j = 1;
                let mut back = false;
                loop {
                    if kk < k2 {
                        back = true;
                        break;
                    }
                    kk += jc;
                    k2 += kspan;
                    if k2 >= ks {
                        break;
                    }
                }
                if back {
                    s = L::L400;
                    continue;
                }
                if kk < ks {
                    s = L::L400Loop;
                    continue;
                }
                jc = k3;
                s = L::L440;
            }
            L::L440 => {
                if 2 * kt + 1 >= m {
                    return;
                }
                kspnn = np[(kt + 1) as usize];
                nn = m - kt;
                nfac[nn as usize] = 1;
                j = nn;
                while j > kt {
                    nfac[(j - 1) as usize] *= nfac[j as usize];
                    j -= 1;
                }
                kt += 1;
                nn = nfac[(kt - 1) as usize] - 1;
                jj = 0;
                j = 0;
                s = L::L480;
            }
            L::L460 => {
                jj -= k2;
                k2 = kk;
                k += 1;
                kk = nfac[(k - 1) as usize];
                s = L::L470;
            }
            L::L470 => {
                jj += kk;
                if jj >= k2 {
                    s = L::L460;
                    continue;
                }
                np[j as usize] = jj;
                s = L::L480;
            }
            L::L480 => {
                k2 = nfac[(kt - 1) as usize];
                k = kt + 1;
                kk = nfac[(k - 1) as usize];
                j += 1;
                if j <= nn {
                    s = L::L470;
                    continue;
                }
                j = 0;
                s = L::L500;
            }
            L::L500 => {
                loop {
                    j += 1;
                    kk = np[j as usize];
                    if kk >= 0 {
                        break;
                    }
                }
                s = if kk != j { L::L500Cycle } else { L::L500End };
            }
            L::L500Cycle => {
                loop {
                    k = kk;
                    kk = np[k as usize];
                    np[k as usize] = -kk;
                    if kk == j {
                        break;
                    }
                }
                k3 = kk;
                s = L::L500;
            }
            L::L500End => {
                np[j as usize] = -j;
                if j != nn {
                    s = L::L500;
                    continue;
                }
                maxf *= inc;
                s = L::L570;
            }
            L::Ord => {
                loop {
                    j -= 1;
                    if np[j as usize] >= 0 {
                        break;
                    }
                }
                jj = jc;
                s = L::L520;
            }
            L::L520 => {
                kspan = jj.min(maxf);
                jj -= kspan;
                k = np[j as usize];
                kk = jc * k + i + jj;
                k1 = kk + kspan;
                k2 = 1;
                while k1 != kk {
                    at[k2 as usize] = a!(k1);
                    bt[k2 as usize] = b!(k1);
                    k1 -= inc;
                    k2 += 1;
                }
                loop {
                    k1 = kk + kspan;
                    k2 = k1 - jc * (k + np[k as usize]);
                    k = -np[k as usize];
                    loop {
                        a!(k1) = a!(k2);
                        b!(k1) = b!(k2);
                        k1 -= inc;
                        k2 -= inc;
                        if k1 == kk {
                            break;
                        }
                    }
                    kk = k2;
                    if k == j {
                        break;
                    }
                }
                k1 = kk + kspan;
                k2 = 1;
                while k1 > kk {
                    a!(k1) = at[k2 as usize];
                    b!(k1) = bt[k2 as usize];
                    k1 -= inc;
                    k2 += 1;
                }
                if jj != 0 {
                    s = L::L520;
                    continue;
                }
                s = if j != 1 { L::Ord } else { L::L570 };
            }
            L::L570 => {
                j = k3 + 1;
                nt -= kspnn;
                i = nt - inc + 1;
                if nt >= 0 {
                    s = L::Ord;
                    continue;
                }
                return;
            }
        }
    }
}

/// fourier.c's `fft` of one vector: `z` interleaves the real and imaginary
/// parts of its `n = z.len() / 2` values; the forward transform for
/// `inverse = false` (`isn = -2`), the unnormalized backward one for
/// `inverse = true`. Errors as R's "fft factorization error".
pub fn fft_interleaved(z: &mut [f64], inverse: bool) -> Result<(), &'static str> {
    let n = (z.len() / 2) as i64;
    if n <= 1 {
        return Ok(());
    }
    let mut f = fft_factor(n).ok_or("fft factorization error")?;
    if f.maxf == 0 {
        return Err("fft factorization error");
    }
    let isn = if inverse { 2 } else { -2 };
    fftmx(z, n, n, n, isn, &mut f);
    Ok(())
}

/// `fft(z, inverse)` of a complex vector given as its real and imaginary
/// parts.
#[pyfunction]
pub fn fft_complex<'py>(
    py: Python<'py>,
    re: PyReadonlyArray1<'py, f64>,
    im: PyReadonlyArray1<'py, f64>,
    inverse: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let (r, i) = (re.as_slice()?, im.as_slice()?);
    if r.len() != i.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "fft: real and imaginary parts of different lengths",
        ));
    }
    let mut z = Vec::with_capacity(2 * r.len());
    for (&x, &y) in r.iter().zip(i) {
        z.push(x);
        z.push(y);
    }
    fft_interleaved(&mut z, inverse).map_err(pyo3::exceptions::PyValueError::new_err)?;
    let out_r: Vec<f64> = z.iter().step_by(2).copied().collect();
    let out_i: Vec<f64> = z.iter().skip(1).step_by(2).copied().collect();
    Ok((out_r.into_pyarray(py), out_i.into_pyarray(py)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fft_complex, m)?)?;
    Ok(())
}
