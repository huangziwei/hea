//! R's loess kernel, the twin of `hea/models/_loess.py`: the dloess Fortran
//! of stats (loessf.f), the LINPACK `dqrdc`, `dqrsl` and `dsvdc` it calls,
//! and the C driver around it (loessc.c), as R 4.6.0 builds them.
//!
//! The routines work on R's workspace through raw pointers, as the Fortran
//! passes arrays by address: `iv` is one-based (`iv[k]` is the Fortran
//! `iv(k)`) and `v` is 512-byte aligned, as macOS's allocator aligns the
//! block `loess_workspace` allocates. The BLAS is the one R links, called
//! with each operand at the address R's has modulo 16, because Accelerate's
//! `drot` and `ddot` round by it: the stack arrays `ehg139` and `ehg136`
//! hand to `ehg127` sit at the offsets R's build gives them (`Frame`).
//! The fused multiply-adds are gfortran's (`rfma`), listed in the Python
//! twin's module docstring.
#![allow(clippy::too_many_arguments)]
#![allow(clippy::needless_range_loop)]

use std::cell::RefCell;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

use crate::lapack::blas;
use crate::nmath::util::rfma;

thread_local! {
    static WARNINGS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

fn warn(msg: String) {
    WARNINGS.with(|w| w.borrow_mut().push(msg));
}

fn take_warnings() -> Vec<String> {
    WARNINGS.with(|w| std::mem::take(&mut *w.borrow_mut()))
}

fn loesswarn(i: i32) {
    let msg = match i {
        100 => "wrong version number in lowesd.   Probably typo in caller.",
        101 => "d>dMAX in ehg131.  Need to recompile with increased dimensions.",
        102 => "liv too small.    (Discovered by lowesd)",
        103 => "lv too small.     (Discovered by lowesd)",
        104 => "span too small.   fewer data values than degrees of freedom.",
        105 => "k>d2MAX in ehg136.  Need to recompile with increased dimensions.",
        106 => "lwork too small",
        107 => "invalid value for kernel",
        108 => "invalid value for ideg",
        109 => "lowstt only applies when kernel=1.",
        110 => "not enough extra workspace for robustness calculation",
        120 => "zero-width neighborhood. make span bigger",
        121 => "all data on boundary of neighborhood. make span bigger",
        122 => "extrapolation not allowed with blending",
        123 => "ihat=1 (diag L) in l2fit only makes sense if z=x (eval=data).",
        171 => "lowesd must be called first.",
        172 => "lowesf must not come between lowesb and lowese, lowesr, or lowesl.",
        173 => "lowesb must come before lowese, lowesr, or lowesl.",
        174 => "lowesb need not be called twice.",
        175 => "need setLf=.true. for lowesl.",
        180 => "nv>nvmax in cpvert.",
        181 => "nt>20 in eval.",
        182 => "svddc failed in l2fit.",
        183 => "didn't find edge in vleaf.",
        184 => "zero-width cell found in vleaf.",
        185 => "trouble descending to leaf in vleaf.",
        186 => "insufficient workspace for lowesf.",
        187 => "insufficient stack space",
        188 => "lv too small for computing explicit L",
        191 => "computed trace L was negative; something is wrong!",
        192 => "computed delta was negative; something is wrong!",
        193 => "workspace in loread appears to be corrupted",
        194 => "trouble in l2fit/l2tr",
        195 => "only constant, linear, or quadratic local models allowed",
        196 => "degree must be at least 1 for vertex influence matrix",
        999 => "not yet implemented",
        _ => {
            warn(format!("Assert failed; error code {i}\n"));
            return;
        }
    };
    warn(msg.to_string());
}

/// C's `%.5g`.
fn fmt_g5(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_string();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    fn strip(s: &str) -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.to_string()
        }
    }
    let sci = format!("{x:.4e}");
    let (mant, exp) = sci.split_once('e').unwrap();
    let e: i32 = exp.parse().unwrap();
    if !(-4..5).contains(&e) {
        let sign = if e < 0 { '-' } else { '+' };
        format!("{}e{}{:02}", strip(mant), sign, e.abs())
    } else {
        strip(&format!("{:.*}", (4 - e) as usize, x))
    }
}

/// `ehg184a`: the text and each number as C's `" %.5g"`.
unsafe fn ehg184(s: &str, x: *const f64, n: i32, inc: i32) {
    let mut m = s.to_string();
    for j in 0..n {
        m.push(' ');
        m.push_str(&fmt_g5(*x.add((j * inc) as usize)));
    }
    m.push('\n');
    warn(m);
}

/// `ehg183a`: the text and each integer as C's `" %d"`.
unsafe fn ehg183(s: &str, i: *const i32, n: i32, inc: i32) {
    let mut m = s.to_string();
    for j in 0..n {
        m.push_str(&format!(" {}", *i.add((j * inc) as usize)));
    }
    m.push('\n');
    warn(m);
}

fn ifloor(x: f64) -> i32 {
    let mut i = x as i32;
    if (i as f64) > x {
        i -= 1;
    }
    i
}

/// A zeroed float64 block whose first element is `align`-byte aligned.
struct Buf {
    data: Vec<f64>,
    off: usize,
}

impl Buf {
    fn new(n: usize, align: usize) -> Buf {
        let data = vec![0.0f64; n + align / 8];
        let addr = data.as_ptr() as usize;
        let off = ((align - addr % align) % align) / 8;
        Buf { data, off }
    }

    fn ptr(&mut self) -> *mut f64 {
        unsafe { self.data.as_mut_ptr().add(self.off) }
    }
}

fn dsign(a: f64, b: f64) -> f64 {
    a.abs().copysign(b)
}

// ---------------------------------------------------------------- LINPACK

/// `dqrdc(x, ldx, n, p, qraux, jpvt, work, 0)`: Householder QR without
/// pivoting.
unsafe fn dqrdc0(x: *mut f64, ldx: i32, n: i32, p: i32, qraux: *mut f64) {
    let lup = n.min(p);
    for l in 1..=lup {
        *qraux.add((l - 1) as usize) = 0.0;
        if l == n {
            continue;
        }
        let xll = x.add(((l - 1) + (l - 1) * ldx) as usize);
        let mut nrmxl = blas::dnrm2(n - l + 1, xll, 1);
        if nrmxl == 0.0 {
            continue;
        }
        if *xll != 0.0 {
            nrmxl = dsign(nrmxl, *xll);
        }
        blas::dscal(n - l + 1, 1.0 / nrmxl, xll, 1);
        *xll += 1.0;
        for j in (l + 1)..=p {
            let xlj = x.add(((l - 1) + (j - 1) * ldx) as usize);
            let t = -(blas::ddot(n - l + 1, xll, 1, xlj, 1) / *xll);
            blas::daxpy(n - l + 1, t, xll, 1, xlj, 1);
        }
        *qraux.add((l - 1) as usize) = *xll;
        *xll = -nrmxl;
    }
}

/// `dqrsl` with `job = 1000`: `qty` overwritten by `Q'y`.
unsafe fn dqrsl_qty(x: *mut f64, ldx: i32, n: i32, k: i32, qraux: *const f64, qty: *mut f64) {
    let ju = k.min(n - 1);
    for j in 1..=ju {
        if *qraux.add((j - 1) as usize) == 0.0 {
            continue;
        }
        let xjj = x.add(((j - 1) + (j - 1) * ldx) as usize);
        let temp = *xjj;
        *xjj = *qraux.add((j - 1) as usize);
        let yj = qty.add((j - 1) as usize);
        let t = -(blas::ddot(n - j + 1, xjj, 1, yj, 1) / *xjj);
        blas::daxpy(n - j + 1, t, xjj, 1, yj, 1);
        *xjj = temp;
    }
}

/// `dqrsl` with `job = 10000`: `qy` overwritten by `Qy`.
unsafe fn dqrsl_qy(x: *mut f64, ldx: i32, n: i32, k: i32, qraux: *const f64, qy: *mut f64) {
    let ju = k.min(n - 1);
    for jj in 1..=ju {
        let j = ju - jj + 1;
        if *qraux.add((j - 1) as usize) == 0.0 {
            continue;
        }
        let xjj = x.add(((j - 1) + (j - 1) * ldx) as usize);
        let temp = *xjj;
        *xjj = *qraux.add((j - 1) as usize);
        let yj = qy.add((j - 1) as usize);
        let t = -(blas::ddot(n - j + 1, xjj, 1, yj, 1) / *xjj);
        blas::daxpy(n - j + 1, t, xjj, 1, yj, 1);
        *xjj = temp;
    }
}

/// `dsvdc` with `job = 21`, `x` and `u` possibly the same array. Returns
/// `info`.
unsafe fn dsvdc21(
    x: *mut f64,
    ldx: i32,
    n: i32,
    p: i32,
    s: *mut f64,
    e: *mut f64,
    u: *mut f64,
    ldu: i32,
    v: *mut f64,
    ldv: i32,
    work: *mut f64,
) -> i32 {
    let xp = |i: i32, j: i32| x.add(((i - 1) + (j - 1) * ldx) as usize);
    let up = |i: i32, j: i32| u.add(((i - 1) + (j - 1) * ldu) as usize);
    let vp = |i: i32, j: i32| v.add(((i - 1) + (j - 1) * ldv) as usize);
    let sp = |i: i32| s.add((i - 1) as usize);
    let ep = |i: i32| e.add((i - 1) as usize);
    let wp = |i: i32| work.add((i - 1) as usize);
    let maxit = 30;
    let ncu = n.min(p);
    let mut info = 0;
    let nct = (n - 1).min(p);
    let nrt = 0.max((p - 2).min(n));
    let lu = nct.max(nrt);
    for l in 1..=lu {
        let lp1 = l + 1;
        if l <= nct {
            *sp(l) = blas::dnrm2(n - l + 1, xp(l, l), 1);
            if *sp(l) != 0.0 {
                if *xp(l, l) != 0.0 {
                    *sp(l) = dsign(*sp(l), *xp(l, l));
                }
                blas::dscal(n - l + 1, 1.0 / *sp(l), xp(l, l), 1);
                *xp(l, l) += 1.0;
            }
            *sp(l) = -*sp(l);
        }
        for j in lp1..=p {
            if l <= nct && *sp(l) != 0.0 {
                let t = -(blas::ddot(n - l + 1, xp(l, l), 1, xp(l, j), 1) / *xp(l, l));
                blas::daxpy(n - l + 1, t, xp(l, l), 1, xp(l, j), 1);
            }
            *ep(j) = *xp(l, j);
        }
        if l <= nct {
            for i in l..=n {
                *up(i, l) = *xp(i, l);
            }
        }
        if l <= nrt {
            *ep(l) = blas::dnrm2(p - l, ep(lp1), 1);
            if *ep(l) != 0.0 {
                if *ep(lp1) != 0.0 {
                    *ep(l) = dsign(*ep(l), *ep(lp1));
                }
                blas::dscal(p - l, 1.0 / *ep(l), ep(lp1), 1);
                *ep(lp1) += 1.0;
            }
            *ep(l) = -*ep(l);
            if !(lp1 > n || *ep(l) == 0.0) {
                for i in lp1..=n {
                    *wp(i) = 0.0;
                }
                for j in lp1..=p {
                    blas::daxpy(n - l, *ep(j), xp(lp1, j), 1, wp(lp1), 1);
                }
                for j in lp1..=p {
                    blas::daxpy(n - l, -*ep(j) / *ep(lp1), wp(lp1), 1, xp(lp1, j), 1);
                }
            }
            for i in lp1..=p {
                *vp(i, l) = *ep(i);
            }
        }
    }
    let mut m = p.min(n + 1);
    let nctp1 = nct + 1;
    let nrtp1 = nrt + 1;
    if nct < p {
        *sp(nctp1) = *xp(nctp1, nctp1);
    }
    if n < m {
        *sp(m) = 0.0;
    }
    if nrtp1 < m {
        *ep(nrtp1) = *xp(nrtp1, m);
    }
    *ep(m) = 0.0;
    if ncu >= nctp1 {
        for j in nctp1..=ncu {
            for i in 1..=n {
                *up(i, j) = 0.0;
            }
            *up(j, j) = 1.0;
        }
    }
    for ll in 1..=nct {
        let l = nct - ll + 1;
        if *sp(l) != 0.0 {
            let lp1 = l + 1;
            for j in lp1..=ncu {
                let t = -(blas::ddot(n - l + 1, up(l, l), 1, up(l, j), 1) / *up(l, l));
                blas::daxpy(n - l + 1, t, up(l, l), 1, up(l, j), 1);
            }
            blas::dscal(n - l + 1, -1.0, up(l, l), 1);
            *up(l, l) += 1.0;
            for i in 1..l {
                *up(i, l) = 0.0;
            }
        } else {
            for i in 1..=n {
                *up(i, l) = 0.0;
            }
            *up(l, l) = 1.0;
        }
    }
    for ll in 1..=p {
        let l = p - ll + 1;
        let lp1 = l + 1;
        if l <= nrt && *ep(l) != 0.0 {
            for j in lp1..=p {
                let t = -(blas::ddot(p - l, vp(lp1, l), 1, vp(lp1, j), 1) / *vp(lp1, l));
                blas::daxpy(p - l, t, vp(lp1, l), 1, vp(lp1, j), 1);
            }
        }
        for i in 1..=p {
            *vp(i, l) = 0.0;
        }
        *vp(l, l) = 1.0;
    }
    let mm = m;
    let mut iter = 0;
    loop {
        if m == 0 {
            break;
        }
        if iter >= maxit {
            info = m;
            break;
        }
        let mut l = 0;
        for ll in 1..=m {
            l = m - ll;
            if l == 0 {
                break;
            }
            let test = (*sp(l)).abs() + (*sp(l + 1)).abs();
            let ztest = test + (*ep(l)).abs();
            let acc = (test - ztest).abs() / (1.0e-100 + test);
            if !(acc > 1.0e-15) {
                *ep(l) = 0.0;
                break;
            }
        }
        let kase;
        if l == m - 1 {
            kase = 4;
        } else {
            let lp1 = l + 1;
            let mp1 = m + 1;
            let mut ls = l;
            for lls in lp1..=mp1 {
                ls = m - lls + lp1;
                if ls == l {
                    break;
                }
                let mut test = 0.0;
                if ls != m {
                    test += (*ep(ls)).abs();
                }
                if ls != l + 1 {
                    test += (*ep(ls - 1)).abs();
                }
                let ztest = test + (*sp(ls)).abs();
                let acc = (test - ztest).abs() / (1.0e-100 + test);
                if !(acc > 1.0e-15) {
                    *sp(ls) = 0.0;
                    break;
                }
            }
            if ls == l {
                kase = 3;
            } else if ls == m {
                kase = 1;
            } else {
                kase = 2;
                l = ls;
            }
        }
        l += 1;
        match kase {
            1 => {
                let mm1 = m - 1;
                let mut f = *ep(m - 1);
                *ep(m - 1) = 0.0;
                for kk in l..=mm1 {
                    let k = mm1 - kk + l;
                    let mut t1 = *sp(k);
                    let (cs, sn) = blas::drotg(&mut t1, &mut f);
                    *sp(k) = t1;
                    if k != l {
                        f = -sn * *ep(k - 1);
                        *ep(k - 1) *= cs;
                    }
                    blas::drot(p, vp(1, k), 1, vp(1, m), 1, cs, sn);
                }
            }
            2 => {
                let mut f = *ep(l - 1);
                *ep(l - 1) = 0.0;
                for k in l..=m {
                    let mut t1 = *sp(k);
                    let (cs, sn) = blas::drotg(&mut t1, &mut f);
                    *sp(k) = t1;
                    f = -sn * *ep(k);
                    *ep(k) *= cs;
                    blas::drot(n, up(1, k), 1, up(1, l - 1), 1, cs, sn);
                }
            }
            3 => {
                let scale = (*sp(m))
                    .abs()
                    .max((*sp(m - 1)).abs())
                    .max((*ep(m - 1)).abs())
                    .max((*sp(l)).abs())
                    .max((*ep(l)).abs());
                let sm = *sp(m) / scale;
                let smm1 = *sp(m - 1) / scale;
                let emm1 = *ep(m - 1) / scale;
                let sl = *sp(l) / scale;
                let el = *ep(l) / scale;
                let b = rfma(emm1, emm1, (smm1 + sm) * (smm1 - sm)) / 2.0;
                let c = (sm * emm1) * (sm * emm1);
                let mut shift = 0.0;
                if !(b == 0.0 && c == 0.0) {
                    shift = rfma(b, b, c).sqrt();
                    if b < 0.0 {
                        shift = -shift;
                    }
                    shift = c / (b + shift);
                }
                let mut f = rfma(sl + sm, sl - sm, shift);
                let mut g = sl * el;
                let mm1 = m - 1;
                for k in l..=mm1 {
                    let (cs, sn) = blas::drotg(&mut f, &mut g);
                    if k != l {
                        *ep(k - 1) = f;
                    }
                    f = rfma(cs, *sp(k), sn * *ep(k));
                    *ep(k) = rfma(cs, *ep(k), -(sn * *sp(k)));
                    g = sn * *sp(k + 1);
                    *sp(k + 1) *= cs;
                    blas::drot(p, vp(1, k), 1, vp(1, k + 1), 1, cs, sn);
                    let (cs, sn) = blas::drotg(&mut f, &mut g);
                    *sp(k) = f;
                    f = rfma(cs, *ep(k), sn * *sp(k + 1));
                    *sp(k + 1) = rfma(cs, *sp(k + 1), -(sn * *ep(k)));
                    g = sn * *ep(k + 1);
                    *ep(k + 1) *= cs;
                    if k < n {
                        blas::drot(n, up(1, k), 1, up(1, k + 1), 1, cs, sn);
                    }
                }
                *ep(m - 1) = f;
                iter += 1;
            }
            _ => {
                if !(*sp(l) >= 0.0) {
                    *sp(l) = -*sp(l);
                    blas::dscal(p, -1.0, vp(1, l), 1);
                }
                while l != mm {
                    if *sp(l) >= *sp(l + 1) {
                        break;
                    }
                    let t = *sp(l);
                    *sp(l) = *sp(l + 1);
                    *sp(l + 1) = t;
                    if l < p {
                        blas::dswap(p, vp(1, l), 1, vp(1, l + 1), 1);
                    }
                    if l < n {
                        blas::dswap(n, up(1, l), 1, up(1, l + 1), 1);
                    }
                    l += 1;
                }
                iter = 0;
                m -= 1;
            }
        }
    }
    info
}

// ---------------------------------------------------------------- dloess

unsafe fn ehg126(d: i32, n: i32, vc: i32, x: *const f64, v: *mut f64, nvmax: i32) {
    let machin = f64::MAX;
    for k in 1..=d {
        let mut alpha = machin;
        let mut beta = -machin;
        for i in 1..=n {
            let t = *x.add(((i - 1) + (k - 1) * n) as usize);
            alpha = alpha.min(t);
            beta = beta.max(t);
        }
        let mm = (beta - alpha).max(rfma(alpha.abs().max(beta.abs()), 1.0e-10, 1.0e-30));
        alpha = rfma(-mm, 0.005, alpha);
        beta = rfma(mm, 0.005, beta);
        *v.add(((k - 1) * nvmax) as usize) = alpha;
        *v.add(((vc - 1) + (k - 1) * nvmax) as usize) = beta;
    }
    for i in 2..vc {
        let mut j = i - 1;
        for k in 1..=d {
            *v.add(((i - 1) + (k - 1) * nvmax) as usize) =
                *v.add(((j % 2) * (vc - 1) + (k - 1) * nvmax) as usize);
            j = (j as f64 / 2.0) as i32;
        }
    }
}

unsafe fn ehg125(
    p: i32,
    nv: i32,
    v: *mut f64,
    vhit: *mut i32,
    nvmax: i32,
    d: i32,
    k: i32,
    t: f64,
    r: i32,
    s: i32,
    f: *const i32,
    l: *mut i32,
    u: *mut i32,
) -> i32 {
    let vv = |i: i32, j: i32| v.add(((i - 1) + (j - 1) * nvmax) as usize);
    let mut h = nv;
    for i in 1..=r {
        for j in 1..=s {
            h += 1;
            let f0 = *f.add(((i - 1) + (j - 1) * 2 * r) as usize);
            for i3 in 1..=d {
                *vv(h, i3) = *vv(f0, i3);
            }
            *vv(h, k) = t;
            let mut mtch = false;
            let mut m = 1;
            while !mtch && m <= nv {
                mtch = *vv(m, 1) == *vv(h, 1);
                let mut mm = 2;
                while mtch && mm <= d {
                    mtch = *vv(m, mm) == *vv(h, mm);
                    mm += 1;
                }
                m += 1;
            }
            m -= 1;
            if mtch {
                h -= 1;
            } else {
                m = h;
                if *vhit >= 0 {
                    *vhit.add((m - 1) as usize) = p;
                }
            }
            *l.add(((i - 1) + (j - 1) * 2 * r) as usize) = f0;
            *l.add(((i - 1) + r + (j - 1) * 2 * r) as usize) = m;
            *u.add(((i - 1) + (j - 1) * 2 * r) as usize) = m;
            *u.add(((i - 1) + r + (j - 1) * 2 * r) as usize) =
                *f.add(((i - 1) + r + (j - 1) * 2 * r) as usize);
        }
    }
    if h > nvmax {
        loesswarn(180);
    }
    h
}

/// `ehg106`: Floyd and Rivest's selection of the `k`-th smallest of
/// `p(1, pi(il..ir))`, permuting `pi`.
unsafe fn ehg106(il: i32, ir: i32, k: i32, nk: i32, p: *const f64, pi: *mut i32) {
    let pv = |idx: i32| *p.add(((*pi.add((idx - 1) as usize) - 1) * nk) as usize);
    let swap = |a: i32, b: i32| {
        let pa = pi.add((a - 1) as usize);
        let pb = pi.add((b - 1) as usize);
        std::ptr::swap(pa, pb);
    };
    let mut l = il;
    let mut r = ir;
    while l < r {
        let t = pv(k);
        let mut i = l;
        let mut j = r;
        swap(l, k);
        if t < pv(r) {
            swap(l, r);
        }
        while i < j {
            swap(i, j);
            i += 1;
            j -= 1;
            while pv(i) < t {
                i += 1;
            }
            while t < pv(j) {
                j -= 1;
            }
        }
        if pv(l) == t {
            swap(l, j);
        } else {
            j += 1;
            swap(r, j);
        }
        if j <= k {
            l = j + 1;
        }
        if k <= j {
            r = j - 1;
        }
    }
}

/// The stack arrays `ehg127` fills, at the offsets R's build gives them
/// below the caller's entry stack pointer (see the Python twin).
struct Frame {
    _buf: Buf,
    sigma: *mut f64,
    u: *mut f64,
    e: *mut f64,
    dgamma: *mut f64,
    qraux: *mut f64,
    work: *mut f64,
    g: *mut f64,
    colnor: *mut f64,
}

/// `(dgamma, qraux, sigma, work, e, u, g, colnor)` in bytes below the entry
/// stack pointer.
const EHG139_FRAME: [usize; 8] = [0x13F0, 0x1378, 0x1300, 0x1288, 0xE10, 0x708, 0x1728, 0x17A0];
const EHG136_FRAME: [usize; 8] = [0xFF0, 0xF78, 0xF00, 0xE88, 0x708, 0xE10, 0x12A8, 0x1320];

impl Frame {
    fn new(layout: &[usize; 8]) -> Frame {
        let top = 0x1800 / 8;
        let mut buf = Buf::new(top, 64);
        let base = buf.ptr();
        let at = |off: usize| unsafe { base.add(top - off / 8) };
        Frame {
            dgamma: at(layout[0]),
            qraux: at(layout[1]),
            sigma: at(layout[2]),
            work: at(layout[3]),
            e: at(layout[4]),
            u: at(layout[5]),
            g: at(layout[6]),
            colnor: at(layout[7]),
            _buf: buf,
        }
    }
}

/// `ehg127`, the local fit at `q` (see the Python twin). Returns `(k, rcond,
/// sing, tol)`; fills `s[0..=od]`.
unsafe fn ehg127(
    q: &[f64],
    n: i32,
    d: i32,
    nf: i32,
    f: f64,
    x: *const f64,
    psi: *mut i32,
    y: *const f64,
    rw: *const f64,
    kernel: i32,
    mut k: i32,
    dist: *mut f64,
    eta: *mut f64,
    b: *mut f64,
    od: i32,
    w: *mut f64,
    mut rcond: f64,
    mut sing: i32,
    fr: &Frame,
    dd: i32,
    tdeg: i32,
    cdeg: *const i32,
    s: *mut f64,
) -> (i32, f64, i32, f64) {
    let machep = f64::EPSILON;
    let (n_, nf_) = (n as usize, nf as usize);
    for i in 0..n_ {
        *dist.add(i) = 0.0;
    }
    for j in 0..dd as usize {
        let qj = q[j];
        for i in 0..n_ {
            let t = *x.add(i + j * n_) - qj;
            *dist.add(i) = rfma(t, t, *dist.add(i));
        }
    }
    ehg106(1, n, nf, 1, dist, psi);
    let ps = |i: usize| (*psi.add(i) - 1) as usize;
    let rho = *dist.add(ps(nf_ - 1)) * 1.0f64.max(f);
    if rho <= 0.0 {
        loesswarn(120);
    }
    if kernel == 2 {
        for i in 0..nf_ {
            *w.add(i) = if *dist.add(ps(i)) < rho {
                (*rw.add(ps(i))).sqrt()
            } else {
                0.0
            };
        }
    } else {
        for i in 0..nf_ {
            let wi = (*dist.add(ps(i)) / rho).sqrt();
            let t = rfma(-wi, wi * wi, 1.0);
            *w.add(i) = (*rw.add(ps(i)) * ((t * t) * t)).sqrt();
        }
    }
    if (*w.add((blas::idamax(nf, w, 1) - 1) as usize)).abs() == 0.0 {
        ehg184("at ", q.as_ptr(), dd, 1);
        ehg184("radius ", &rho, 1, 1);
        loesswarn(121);
    }
    let mut column = 1usize;
    for i in 0..nf_ {
        *b.add(i) = *w.add(i);
    }
    if tdeg >= 1 {
        for j in 0..d as usize {
            if *cdeg.add(j) >= 1 {
                column += 1;
                let qj = q[j];
                let bc = b.add((column - 1) * nf_);
                for i in 0..nf_ {
                    *bc.add(i) = *w.add(i) * (*x.add(ps(i) + j * n_) - qj);
                }
            }
        }
    }
    if tdeg >= 2 {
        for j in 0..d as usize {
            if *cdeg.add(j) >= 1 {
                if *cdeg.add(j) >= 2 {
                    column += 1;
                    let qj = q[j];
                    let bc = b.add((column - 1) * nf_);
                    for i in 0..nf_ {
                        let t = *x.add(ps(i) + j * n_) - qj;
                        *bc.add(i) = *w.add(i) * (t * t);
                    }
                }
                for jj in (j + 1)..d as usize {
                    if *cdeg.add(jj) >= 1 {
                        column += 1;
                        let (qj, qjj) = (q[j], q[jj]);
                        let bc = b.add((column - 1) * nf_);
                        for i in 0..nf_ {
                            *bc.add(i) = (*w.add(i) * (*x.add(ps(i) + j * n_) - qj))
                                * (*x.add(ps(i) + jj * n_) - qjj);
                        }
                    }
                }
            }
        }
        k = column as i32;
    }
    for i in 0..nf_ {
        *eta.add(i) = *w.add(i) * *y.add(ps(i));
    }
    let k_ = k as usize;
    for j in 0..k_ {
        let bc = b.add(j * nf_);
        let mut scal = 0.0;
        for i in 0..nf_ {
            scal = rfma(*bc.add(i), *bc.add(i), scal);
        }
        scal = scal.sqrt();
        if 0.0 < scal {
            for i in 0..nf_ {
                *bc.add(i) /= scal;
            }
            *fr.colnor.add(j) = scal;
        } else {
            *fr.colnor.add(j) = 1.0;
        }
    }
    dqrdc0(b, nf, nf, k, fr.qraux);
    dqrsl_qty(b, nf, nf, k, fr.qraux, eta);
    let (u, e, sigma, dgamma) = (fr.u, fr.e, fr.sigma, fr.dgamma);
    for i9 in 0..k_ {
        for i3 in 0..k_ {
            *u.add(i3 + i9 * 15) = 0.0;
        }
    }
    for i in 0..k_ {
        for j in i..k_ {
            *u.add(i + j * 15) = *b.add(i + j * nf_);
        }
    }
    let info = dsvdc21(u, 15, k, k, sigma, fr.g, u, 15, e, 15, fr.work);
    if info != 0 {
        loesswarn(182);
    }
    let tol = *sigma * (100.0 * machep);
    rcond = rcond.min(*sigma.add(k_ - 1) / *sigma);
    if *sigma.add(k_ - 1) <= tol {
        sing += 1;
        if sing == 1 {
            ehg184("pseudoinverse used at", q.as_ptr(), d, 1);
            let r = rho.sqrt();
            ehg184("neighborhood radius", &r, 1, 1);
            ehg184("reciprocal condition number ", &rcond, 1, 1);
        } else if sing == 2 {
            ehg184("There are other near singularities as well.", &rho, 1, 1);
        }
    }
    for j in 0..k_ {
        let i10 = *fr.colnor.add(j);
        for i3 in 0..k_ {
            *e.add(j + i3 * 15) /= i10;
        }
    }
    for j in 0..k_ {
        *dgamma.add(j) = if tol < *sigma.add(j) {
            blas::ddot(k, u.add(j * 15), 1, eta, 1) / *sigma.add(j)
        } else {
            0.0
        };
    }
    for j in 0..=(od as usize) {
        *s.add(j) = if j < k_ {
            blas::ddot(k, e.add(j), 15, dgamma, 1)
        } else {
            0.0
        };
    }
    (k, rcond, sing, tol)
}

unsafe fn ehg129(l: i32, u: i32, d: i32, x: *const f64, pi: *const i32, n: i32, sigma: *mut f64) {
    let machin = f64::MAX;
    for k in 1..=d {
        let mut alpha = machin;
        let mut beta = -machin;
        for i in l..=u {
            let t = *x.add(((*pi.add((i - 1) as usize) - 1) + (k - 1) * n) as usize);
            alpha = alpha.min(t);
            beta = beta.max(t);
        }
        *sigma.add((k - 1) as usize) = beta - alpha;
    }
}

unsafe fn ehg124(
    ll: i32,
    uu: i32,
    d: i32,
    n: i32,
    mut nv: i32,
    mut nc: i32,
    ncmax: i32,
    vc: i32,
    x: *const f64,
    pi: *mut i32,
    a: *mut i32,
    xi: *mut f64,
    lo: *mut i32,
    hi: *mut i32,
    c: *mut i32,
    v: *mut f64,
    vhit: *mut i32,
    nvmax: i32,
    fc: i32,
    fd: f64,
    dd: i32,
) -> (i32, i32) {
    let mut sigma_buf = Buf::new(8, 64);
    let sigma = sigma_buf.ptr();
    let mut diag = [0.0f64; 8];
    let mut p = 1;
    let mut l = ll;
    let mut u = uu;
    *lo.add((p - 1) as usize) = l;
    *hi.add((p - 1) as usize) = u;
    while p <= nc {
        let c1 = *c.add(((p - 1) * vc) as usize) - 1;
        let cv = *c.add(((vc - 1) + (p - 1) * vc) as usize) - 1;
        for i4 in 1..=dd {
            diag[(i4 - 1) as usize] =
                *v.add((cv + (i4 - 1) * nvmax) as usize) - *v.add((c1 + (i4 - 1) * nvmax) as usize);
        }
        let mut diam = 0.0;
        for i in 0..dd as usize {
            diam = rfma(diag[i], diag[i], diam);
        }
        diam = diam.sqrt();
        let i1 = if (u - l) + 1 <= fc { true } else { diam <= fd };
        let mut leaf = if i1 {
            true
        } else if ncmax < nc + 2 {
            true
        } else {
            (nvmax as f64) < nv as f64 + vc as f64 / 2.0
        };
        let mut k = 0;
        let mut m = 0;
        let mut xk: *const f64 = x;
        if !leaf {
            ehg129(l, u, dd, x, pi, n, sigma);
            k = blas::idamax(dd, sigma, 1);
            m = ((l + u) as f64 / 2.0) as i32;
            xk = x.add(((k - 1) * n) as usize);
            ehg106(l, u, m, 1, xk, pi);
            let xv = |idx: i32| *xk.add((*pi.add((idx - 1) as usize) - 1) as usize);
            let mut offset = 0;
            while !(((m + offset) >= u) || ((m + offset) < l)) {
                let (lower, check, upper) = if offset < 0 {
                    (l, m + offset, m + offset)
                } else {
                    (m + offset + 1, m + offset + 1, u)
                };
                ehg106(lower, upper, check, 1, xk, pi);
                if xv(m + offset) == xv(m + offset + 1) {
                    offset = -offset;
                    if offset >= 0 {
                        offset += 1;
                    }
                } else {
                    m += offset;
                    break;
                }
            }
            leaf = if *v.add((c1 + (k - 1) * nvmax) as usize) == xv(m) {
                true
            } else {
                *v.add((cv + (k - 1) * nvmax) as usize) == xv(m)
            };
        }
        if leaf {
            *a.add((p - 1) as usize) = 0;
        } else {
            let xm = *xk.add((*pi.add((m - 1) as usize) - 1) as usize);
            *a.add((p - 1) as usize) = k;
            *xi.add((p - 1) as usize) = xm;
            nc += 1;
            *lo.add((p - 1) as usize) = nc;
            *lo.add((nc - 1) as usize) = l;
            *hi.add((nc - 1) as usize) = m;
            nc += 1;
            *hi.add((p - 1) as usize) = nc;
            *lo.add((nc - 1) as usize) = m + 1;
            *hi.add((nc - 1) as usize) = u;
            let lop = *lo.add((p - 1) as usize);
            let hip = *hi.add((p - 1) as usize);
            nv = ehg125(
                p,
                nv,
                v,
                vhit,
                nvmax,
                d,
                k,
                xm,
                1 << (k - 1),
                1 << (d - k),
                c.add(((p - 1) * vc) as usize),
                c.add(((lop - 1) * vc) as usize),
                c.add(((hip - 1) * vc) as usize),
            );
        }
        p += 1;
        if p <= nc {
            l = *lo.add((p - 1) as usize);
            u = *hi.add((p - 1) as usize);
        }
    }
    (nv, nc)
}

/// `ehg137`: the leaf cells `z` touches.
unsafe fn ehg137(
    z: &[f64],
    a: *const i32,
    xi: *const f64,
    lo: *const i32,
    hi: *const i32,
) -> Vec<i32> {
    let mut pstack: Vec<i32> = Vec::new();
    let mut leaf = Vec::new();
    let mut p = 1;
    while 0 < p {
        let ap = *a.add((p - 1) as usize);
        if ap == 0 {
            leaf.push(p);
            p = pstack.pop().unwrap_or(0);
        } else if z[(ap - 1) as usize] == *xi.add((p - 1) as usize) {
            pstack.push(*hi.add((p - 1) as usize));
            if pstack.len() > 20 {
                loesswarn(187);
            }
            p = *lo.add((p - 1) as usize);
        } else if z[(ap - 1) as usize] <= *xi.add((p - 1) as usize) {
            p = *lo.add((p - 1) as usize);
        } else {
            p = *hi.add((p - 1) as usize);
        }
    }
    if leaf.len() > 256 {
        loesswarn(185);
    }
    leaf
}

#[inline(always)]
fn hermite(h: f64) -> (f64, f64, f64, f64) {
    let t = 1.0 - h;
    let t2 = t * t;
    let h2 = h * h;
    (
        rfma(h, 2.0, 1.0) * t2,
        rfma(-h, 2.0, 3.0) * h2,
        h * t2,
        (h - 1.0) * h2,
    )
}

/// The arrays `ehg128` fills: the cells `t` of its descent and the vertex
/// values `g` it blends (`g(0:8, 256)` in the Fortran), kept across calls.
struct Eval {
    t: Vec<i32>,
    g: Vec<[f64; 9]>,
}

impl Eval {
    fn new() -> Eval {
        Eval {
            t: Vec::with_capacity(20),
            g: vec![[0.0; 9]; 256],
        }
    }
}

/// `ehg128`: the blended surface at `z`.
unsafe fn ehg128(
    z: &[f64],
    d: i32,
    vc: i32,
    a: *const i32,
    xi: *const f64,
    lo: *const i32,
    hi: *const i32,
    c: *const i32,
    v: *const f64,
    nvmax: i32,
    vval: *const f64,
    ev: &mut Eval,
) -> f64 {
    let t = &mut ev.t;
    t.clear();
    t.push(1);
    let mut j = 1;
    while *a.add((j - 1) as usize) != 0 {
        let aj = *a.add((j - 1) as usize);
        let i1 = if z[(aj - 1) as usize] <= *xi.add((j - 1) as usize) {
            *lo.add((j - 1) as usize)
        } else {
            *hi.add((j - 1) as usize)
        };
        t.push(i1);
        if t.len() >= 20 {
            loesswarn(181);
        }
        j = i1;
    }
    let nt = t.len() as i32;
    let d1 = (d + 1) as usize;
    let vc_ = vc as usize;
    let g = &mut ev.g;
    for i12 in 0..vc_ {
        let cc = (*c.add(i12 + ((j - 1) * vc) as usize) - 1) as usize;
        for i11 in 0..d1 {
            g[i12][i11] = *vval.add(i11 + cc * d1);
        }
    }
    let mut lg = vc_;
    let ll = (*c.add(((j - 1) * vc) as usize) - 1) as usize;
    let ur = (*c.add(((vc - 1) + (j - 1) * vc) as usize) - 1) as usize;
    let nvm = nvmax as usize;
    for i in (1..=d as usize).rev() {
        let vll = *v.add(ll + (i - 1) * nvm);
        let vur = *v.add(ur + (i - 1) * nvm);
        let h = (z[i - 1] - vll) / (vur - vll);
        if h < -0.001 {
            ehg184("eval ", z.as_ptr(), d, 1);
            ehg184("lowerlimit ", v.add(ll), d, nvmax);
        } else if 1.001 < h {
            ehg184("eval ", z.as_ptr(), d, 1);
            ehg184("upperlimit ", v.add(ur), d, nvmax);
        }
        let i2 = if -0.001 <= h { h <= 1.001 } else { false };
        if !i2 {
            loesswarn(122);
        }
        lg = (lg as f64 / 2.0) as usize;
        let (phi0, phi1, psi0, psi1) = hermite(h);
        let dv = vur - vll;
        for ig in 0..lg {
            let gb = g[ig + lg];
            let ga = &mut g[ig];
            let g0 = rfma(phi0, ga[0], phi1 * gb[0]);
            let gi = rfma(psi0, ga[i], psi1 * gb[i]);
            ga[0] = rfma(gi, dv, g0);
            for ii in 1..i {
                ga[ii] = rfma(phi0, ga[ii], phi1 * gb[ii]);
            }
        }
    }
    let mut s = g[0][0];
    if d == 2 {
        let col = |m: i32| -> [f64; 3] {
            let o = ((m - 1) as usize) * d1;
            [*vval.add(o), *vval.add(o + 1), *vval.add(o + 2)]
        };
        let vv = |m: i32, kk: usize| *v.add((m - 1) as usize + (kk - 1) * nvm);
        let cc = |jj: i32, p: i32| *c.add(((jj - 1) + (p - 1) * vc) as usize);
        let descend = |mut m: i32| -> i32 {
            while *a.add((m - 1) as usize) != 0 {
                let am = *a.add((m - 1) as usize);
                m = if z[(am - 1) as usize] <= *xi.add((m - 1) as usize) {
                    *lo.add((m - 1) as usize)
                } else {
                    *hi.add((m - 1) as usize)
                };
            }
            m
        };
        let up = |axis: i32, xibar: f64| -> i32 {
            let mut m = nt - 1;
            while !(m == 0
                || (*a.add((t[(m - 1) as usize] - 1) as usize) == axis
                    && *xi.add((t[(m - 1) as usize] - 1) as usize) == xibar))
            {
                m -= 1;
            }
            m
        };
        let edge = |h: f64, g0: [f64; 3], g1: [f64; 3], dv: f64, kd: usize, kp: usize| {
            let (phi0, phi1, psi0, psi1) = hermite(h);
            let gx = rfma(
                rfma(psi0, g0[kd], psi1 * g1[kd]),
                dv,
                rfma(phi0, g0[0], phi1 * g1[0]),
            );
            let gpx = rfma(phi0, g0[kp], phi1 * g1[kp]);
            (gx, gpx)
        };
        let (llp, urp) = (ll as i32 + 1, ur as i32 + 1);
        // North
        let (mut v0, mut v1) = (vv(llp, 1), vv(urp, 1));
        let (mut g0, mut g1) = (col(cc(3, j)), col(cc(4, j)));
        let mut m = up(2, vv(urp, 2));
        if m >= 1 {
            m = descend(*hi.add((t[(m - 1) as usize] - 1) as usize));
            if v0 < vv(cc(1, m), 1) {
                v0 = vv(cc(1, m), 1);
                g0 = col(cc(1, m));
            }
            if vv(cc(2, m), 1) < v1 {
                v1 = vv(cc(2, m), 1);
                g1 = col(cc(2, m));
            }
        }
        let (gn, gpn) = edge((z[0] - v0) / (v1 - v0), g0, g1, v1 - v0, 1, 2);
        // South
        let (mut v0, mut v1) = (vv(llp, 1), vv(urp, 1));
        let (mut g0, mut g1) = (col(cc(1, j)), col(cc(2, j)));
        let mut m = up(2, vv(llp, 2));
        if m >= 1 {
            m = descend(*lo.add((t[(m - 1) as usize] - 1) as usize));
            if v0 < vv(cc(3, m), 1) {
                v0 = vv(cc(3, m), 1);
                g0 = col(cc(3, m));
            }
            if vv(cc(4, m), 1) < v1 {
                v1 = vv(cc(4, m), 1);
                g1 = col(cc(4, m));
            }
        }
        let (gs, gps) = edge((z[0] - v0) / (v1 - v0), g0, g1, v1 - v0, 1, 2);
        // East
        let (mut v0, mut v1) = (vv(llp, 2), vv(urp, 2));
        let (mut g0, mut g1) = (col(cc(2, j)), col(cc(4, j)));
        let mut m = up(1, vv(urp, 1));
        if m >= 1 {
            m = descend(*hi.add((t[(m - 1) as usize] - 1) as usize));
            if v0 < vv(cc(1, m), 2) {
                v0 = vv(cc(1, m), 2);
                g0 = col(cc(1, m));
            }
            if vv(cc(3, m), 2) < v1 {
                v1 = vv(cc(3, m), 2);
                g1 = col(cc(3, m));
            }
        }
        let (ge, gpe) = edge((z[1] - v0) / (v1 - v0), g0, g1, v1 - v0, 2, 1);
        // West
        let (mut v0, mut v1) = (vv(llp, 2), vv(urp, 2));
        let (mut g0, mut g1) = (col(cc(1, j)), col(cc(3, j)));
        let mut m = up(1, vv(llp, 1));
        if m >= 1 {
            m = descend(*lo.add((t[(m - 1) as usize] - 1) as usize));
            if v0 < vv(cc(2, m), 2) {
                v0 = vv(cc(2, m), 2);
                g0 = col(cc(2, m));
            }
            if vv(cc(4, m), 2) < v1 {
                v1 = vv(cc(4, m), 2);
                g1 = col(cc(4, m));
            }
        }
        let (gw, gpw) = edge((z[1] - v0) / (v1 - v0), g0, g1, v1 - v0, 2, 1);
        // NS
        let dv2 = vv(urp, 2) - vv(llp, 2);
        let (phi0, phi1, psi0, psi1) = hermite((z[1] - vv(llp, 2)) / dv2);
        let sns = rfma(rfma(psi0, gps, psi1 * gpn), dv2, rfma(phi0, gs, phi1 * gn));
        // EW
        let dv1 = vv(urp, 1) - vv(llp, 1);
        let (phi0, phi1, psi0, psi1) = hermite((z[0] - vv(llp, 1)) / dv1);
        let sew = rfma(rfma(psi0, gpw, psi1 * gpe), dv1, rfma(phi0, gw, phi1 * ge));
        s = (sns + sew) - s;
    }
    s
}

/// The k-d tree and vertex values of a fit, by pointer into a workspace.
#[derive(Clone, Copy)]
struct Tree {
    d: i32,
    vc: i32,
    nvmax: i32,
    a: *const i32,
    c: *const i32,
    hi: *const i32,
    lo: *const i32,
    v: *const f64,
    vval: *const f64,
    xi: *const f64,
}

// The tree is only read while it is shared.
unsafe impl Send for Tree {}
unsafe impl Sync for Tree {}

impl Tree {
    /// `ehg128` at `z`.
    unsafe fn eval(&self, z: &[f64], ev: &mut Eval) -> f64 {
        ehg128(
            z, self.d, self.vc, self.a, self.xi, self.lo, self.hi, self.c, self.v, self.nvmax,
            self.vval, ev,
        )
    }
}

/// A pointer handed to the workers of a parallel loop, each of which reads
/// it or writes a part no other touches.
#[derive(Clone, Copy)]
struct Shared<T>(T);

unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}

impl<T: Copy> Shared<T> {
    fn get(self) -> T {
        self.0
    }
}

unsafe fn ehg133(tr: &Tree, m: i32, z: *const f64, s: *mut f64) {
    let d = tr.d as usize;
    let mut delta = vec![0.0f64; d];
    let mut ev = Eval::new();
    for i in 0..m as usize {
        for i1 in 0..d {
            delta[i1] = *z.add(i + i1 * m as usize);
        }
        *s.add(i) = tr.eval(&delta, &mut ev);
    }
}

const C141: [f64; 48] = [
    0.2971620, 0.3802660, 0.5886043, 0.4263766, 0.3346498, 0.6271053, 0.5241198, 0.3484836,
    0.6687687, 0.6338795, 0.4076457, 0.7207693, 0.1611761, 0.3091323, 0.4401023, 0.2939609,
    0.3580278, 0.5555741, 0.3972390, 0.4171278, 0.6293196, 0.4675173, 0.4699070, 0.6674802,
    0.2848308, 0.2254512, 0.2914126, 0.5393624, 0.2517230, 0.3898970, 0.7603231, 0.2969113,
    0.4740130, 0.9664956, 0.3629838, 0.5348889, 0.2075670, 0.2822574, 0.2369957, 0.3911566,
    0.2981154, 0.3623232, 0.5508869, 0.3501989, 0.4371032, 0.7002667, 0.4291632, 0.4930370,
];

const E176_A: [i32; 17] = [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0];
const E176_HI: [i32; 17] = [3, 5, 7, 9, 11, 13, 15, 0, 0, 0, 0, 0, 0, 0, 17, 0, 0];
const E176_LO: [i32; 17] = [2, 4, 6, 8, 10, 12, 14, 0, 0, 0, 0, 0, 0, 0, 16, 0, 0];
const E176_XI: [f64; 17] = [
    0.3705, 0.2017, 0.5591, 0.1204, 0.2815, 0.4536, 0.7132, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.8751, 0.0, 0.0,
];
const E176_C: [i32; 34] = [
    1, 2, 1, 3, 3, 2, 1, 4, 4, 3, 3, 5, 5, 2, 1, 6, 6, 4, 4, 7, 7, 3, 3, 8, 8, 5, 5, 9, 9, 2, 9,
    10, 10, 2,
];
const E176_V: [f64; 10] = [
    -5.0e-3, 1.005, 0.3705, 0.2017, 0.5591, 0.1204, 0.2815, 0.4536, 0.7132, 0.8751,
];
const E176_VVAL: [f64; 20] = [
    -9.0572e-2, 4.4844, -1.0856e-2, -0.7736, -5.3718e-2, -0.3495, 2.6152e-2, -0.7286, -5.8387e-2,
    0.1611, 9.5807e-2, -0.7978, -3.1926e-2, -0.4457, -6.4170e-2, 3.2813e-2, -2.0636e-2, 0.3350,
    4.0172e-2, -4.1032e-2,
];

fn ehg176(z: f64) -> f64 {
    unsafe {
        ehg128(
            &[z],
            1,
            2,
            E176_A.as_ptr(),
            E176_XI.as_ptr(),
            E176_LO.as_ptr(),
            E176_HI.as_ptr(),
            E176_C.as_ptr(),
            E176_V.as_ptr(),
            10,
            E176_VVAL.as_ptr(),
            &mut Eval::new(),
        )
    }
}

fn ehg141(trl: f64, n: i32, deg: i32, k: i32, d: i32, nsing: i32) -> (i32, f64, f64) {
    let c = &C141;
    let mut dk = 0;
    if deg == 0 {
        dk = 1;
    }
    if deg == 1 {
        dk = d + 1;
    }
    if deg == 2 {
        dk = (((d + 2) * (d + 1)) as f64 / 2.0) as i32;
    }
    let corx = (k as f64 / n as f64).sqrt();
    let mut z = ((k as f64 / trl).sqrt() - corx) / (1.0 - corx);
    if nsing == 0 && 1.0 < z {
        unsafe { ehg184("Chernobyl! trL<k", &trl, 1, 1) };
    } else if z < 0.0 {
        unsafe { ehg184("Chernobyl! trL>n", &trl, 1, 1) };
    }
    z = 1.0f64.min(0.0f64.max(z));
    let c4 = ehg176(z).exp();
    let mut out = [0.0f64; 2];
    let mut i = (1 + 3 * (d.min(4) - 1 + 4 * (deg - 1))) as usize;
    for o in out.iter_mut() {
        let (c1, c2, c3) = if d <= 4 {
            (c[i - 1], c[i], c[i + 1])
        } else {
            let dm4 = (d - 4) as f64;
            (
                rfma(dm4, c[i - 1] - c[i - 4], c[i - 1]),
                rfma(dm4, c[i] - c[i - 3], c[i]),
                rfma(dm4, c[i + 1] - c[i - 2], c[i + 1]),
            )
        };
        let e = (((c1 * z.powf(c2)) * (1.0 - z).powf(c3)) * c4).exp();
        *o = rfma(-trl, e, n as f64);
        i += 24;
    }
    (dk, out[0], out[1])
}

fn lowesa(trl: f64, n: i32, d: i32, tau: i32, nsing: i32) -> (f64, f64) {
    let (dka, d1a, d2a) = ehg141(trl, n, 1, tau, d, nsing);
    let (dkb, d1b, d2b) = ehg141(trl, n, 2, tau, d, nsing);
    let alpha = (tau - dka) as f64 / (dkb - dka) as f64;
    (
        rfma(1.0 - alpha, d1a, alpha * d1b),
        rfma(1.0 - alpha, d2a, alpha * d2b),
    )
}

fn ehg197(deg: i32, d: i32, f: f64) -> (i32, f64) {
    let mut dk = 0;
    if deg == 1 {
        dk = d + 1;
    }
    if deg == 2 {
        dk = (((d + 2) * (d + 1)) as f64 / 2.0) as i32;
    }
    let dd = d as f64;
    let g1 = rfma(dd, rfma(-0.08125, dd, 0.13), 1.05);
    (dk, dk as f64 * (1.0 + 0.0f64.max((g1 - f) / f)))
}

fn ehg196(tau: i32, d: i32, f: f64) -> f64 {
    let (dka, trla) = ehg197(1, d, f);
    let (dkb, trlb) = ehg197(2, d, f);
    let alpha = (tau - dka) as f64 / (dkb - dka) as f64;
    rfma(1.0 - alpha, trla, alpha * trlb)
}

/// `lowesc`: `LL = (I - L)(I - L)'`, `trace(L)`, `trace(LL)` and
/// `trace(LL LL)`. Each entry of `LL` and each term of the last trace is one
/// `ddot` on the same operands as the Fortran's, so from `LOWESC_PAR` rows
/// they are computed in parallel and the traces summed in order.
unsafe fn lowesc(n: i32, l: *mut f64, ll: *mut f64) -> (f64, f64, f64) {
    use rayon::prelude::*;
    let n_ = n as usize;
    let par = n_ >= LOWESC_PAR;
    for i in 0..n_ {
        *l.add(i * (n_ + 1)) -= 1.0;
    }
    let (lp, llp) = (Shared(l as *const f64), Shared(ll));
    let row = |i: usize| {
        let (l, ll) = (lp.get(), llp.get());
        for j in 0..=i {
            *ll.add(i + j * n_) = blas::ddot(n, l.add(i), n, l.add(j), n);
        }
    };
    if par {
        (0..n_).into_par_iter().for_each(row);
    } else {
        (0..n_).for_each(row);
    }
    for i in 0..n_ {
        for j in (i + 1)..n_ {
            *ll.add(i + j * n_) = *ll.add(j + i * n_);
        }
    }
    for i in 0..n_ {
        *l.add(i * (n_ + 1)) += 1.0;
    }
    let mut trl = 0.0;
    let mut delta1 = 0.0;
    for i in 0..n_ {
        trl += *l.add(i * (n_ + 1));
        delta1 += *ll.add(i * (n_ + 1));
    }
    let llc = Shared(ll as *const f64);
    let term = |i: usize| {
        let ll = llc.get();
        blas::ddot(n, ll.add(i), n, ll.add(i * n_), 1)
    };
    let terms: Vec<f64> = if par {
        (0..n_).into_par_iter().map(term).collect()
    } else {
        (0..n_).map(term).collect()
    };
    let mut delta2 = 0.0;
    for t in terms {
        delta2 += t;
    }
    (trl, delta1, delta2)
}

/// The order of the operator from which `lowesc` runs in parallel.
const LOWESC_PAR: usize = 128;

unsafe fn ehg169(
    d: i32,
    vc: i32,
    nc: i32,
    nv: i32,
    nvmax: i32,
    v: *mut f64,
    a: *const i32,
    xi: *const f64,
    c: *mut i32,
    hi: *mut i32,
    lo: *mut i32,
) {
    for i in 2..vc {
        let mut j = i - 1;
        for k in 1..=d {
            *v.add(((i - 1) + (k - 1) * nvmax) as usize) =
                *v.add(((j % 2) * (vc - 1) + (k - 1) * nvmax) as usize);
            j = ifloor(j as f64 / 2.0);
        }
    }
    let mut mc = 1;
    let mut mv = vc;
    let mut novhit = [-1i32];
    for j in 1..=vc {
        *c.add(((j - 1) + (mc - 1) * vc) as usize) = j;
    }
    let mut p = 1;
    while p <= nc {
        let ap = *a.add((p - 1) as usize);
        if ap != 0 {
            let k = ap;
            mc += 1;
            *lo.add((p - 1) as usize) = mc;
            mc += 1;
            *hi.add((p - 1) as usize) = mc;
            let lop = *lo.add((p - 1) as usize);
            let hip = *hi.add((p - 1) as usize);
            mv = ehg125(
                p,
                mv,
                v,
                novhit.as_mut_ptr(),
                nvmax,
                d,
                k,
                *xi.add((p - 1) as usize),
                1 << (k - 1),
                1 << (d - k),
                c.add(((p - 1) * vc) as usize),
                c.add(((lop - 1) * vc) as usize),
                c.add(((hip - 1) * vc) as usize),
            );
        }
        p += 1;
    }
    if mc != nc {
        loesswarn(193);
    }
    if mv != nv {
        loesswarn(193);
    }
}

/// `ehg191`: column `j` of the operator at the `m` points `z` is the surface
/// whose vertex values are data point `j`'s rows of `lf`. Each vertex's
/// `nf` neighbours in `lq(i, .)` are distinct, so the Fortran's downward
/// search of `lq(i, .)` for `j` finds the one position this inverted index
/// holds. The columns are independent and computed in parallel, each worker
/// with its own vertex values; the warnings come back in column order.
unsafe fn ehg191(
    m: i32,
    z: *const f64,
    l: *mut f64,
    tr: &Tree,
    n: i32,
    nf: i32,
    nv: i32,
    lf: *const f64,
    lq: *const i32,
) {
    let (n_, nf_, nv_, m_) = (n as usize, nf as usize, nv as usize, m as usize);
    let nvm = tr.nvmax as usize;
    let mut start = vec![0usize; n_ + 2];
    for i in 0..nv_ {
        for p in 0..nf_ {
            start[*lq.add(i + p * nvm) as usize + 1] += 1;
        }
    }
    for j in 1..=n_ + 1 {
        start[j] += start[j - 1];
    }
    let mut fill = start.clone();
    let mut hits = vec![(0u32, 0u32); start[n_ + 1]];
    for i in 0..nv_ {
        for p in 0..nf_ {
            let j = *lq.add(i + p * nvm) as usize;
            hits[fill[j]] = (i as u32, p as u32);
            fill[j] += 1;
        }
    }
    let work = n_ * m_;
    let nrun = if work >= 1 << 14 {
        (rayon::current_num_threads() * 4).min(n_ / 8).max(1)
    } else {
        1
    };
    let edges: Vec<usize> = (0..=nrun).map(|r| 1 + r * n_ / nrun).collect();
    let (zp, lp, lfp) = (Shared(z), Shared(l), Shared(lf));
    let (start, hits) = (&start, &hits);
    let run = |r: usize| -> Vec<String> {
        let prior = take_warnings();
        let d = tr.d as usize;
        let d1 = d + 1;
        let mut vval2 = vec![0.0f64; nv_ * d1];
        let tr2 = Tree {
            vval: vval2.as_ptr(),
            ..*tr
        };
        let mut ev = Eval::new();
        let mut zi = vec![0.0f64; d];
        let (z, l, lf) = (zp.get(), lp.get(), lfp.get());
        for j in edges[r]..edges[r + 1] {
            vval2.iter_mut().for_each(|t| *t = 0.0);
            for &(i, p) in &hits[start[j]..start[j + 1]] {
                let (i, p) = (i as usize, p as usize);
                for i1 in 0..d1 {
                    vval2[i1 + i * d1] = *lf.add(i1 + i * d1 + p * d1 * nvm);
                }
            }
            let tr2 = Tree {
                vval: vval2.as_ptr(),
                ..tr2
            };
            for i in 0..m_ {
                for i1 in 0..d {
                    zi[i1] = *z.add(i + i1 * m_);
                }
                *l.add(i + (j - 1) * m_) = tr2.eval(&zi, &mut ev);
            }
        }
        let mine = take_warnings();
        WARNINGS.with(|w| *w.borrow_mut() = prior);
        mine
    };
    let msgs: Vec<Vec<String>> = if nrun == 1 {
        vec![run(0)]
    } else {
        use rayon::prelude::*;
        (0..nrun).into_par_iter().map(run).collect()
    };
    for m in msgs.into_iter().flatten() {
        warn(m);
    }
}

unsafe fn ehg136(
    u: *const f64,
    lm: i32,
    m: i32,
    n: i32,
    d: i32,
    nf: i32,
    f: f64,
    x: *const f64,
    psi: *mut i32,
    y: *const f64,
    rw: *const f64,
    kernel: i32,
    mut k: i32,
    dist: *mut f64,
    eta: *mut f64,
    b: *mut f64,
    od: i32,
    o: *mut f64,
    ihat: i32,
    w: *mut f64,
    mut rcond: f64,
    mut sing: i32,
    dd: i32,
    tdeg: i32,
    cdeg: *const i32,
    s: *mut f64,
) -> (f64, i32) {
    let fr = Frame::new(&EHG136_FRAME);
    // ehg136's e and g, which it passes to ehg127 as u and e
    let (sigma, e, g, dgamma) = (fr.sigma, fr.u, fr.e, fr.dgamma);
    if k > nf - 1 {
        loesswarn(104);
    }
    if k > 15 {
        loesswarn(105);
    }
    for i in 0..n as usize {
        *psi.add(i) = i as i32 + 1;
    }
    let mut q = vec![0.0f64; d as usize];
    let nf_ = nf as usize;
    for l in 1..=m as usize {
        for i1 in 0..d as usize {
            q[i1] = *u.add((l - 1) + i1 * lm as usize);
        }
        let tol;
        (k, rcond, sing, tol) = ehg127(
            &q,
            n,
            d,
            nf,
            f,
            x,
            psi,
            y,
            rw,
            kernel,
            k,
            dist,
            eta,
            b,
            od,
            w,
            rcond,
            sing,
            &fr,
            dd,
            tdeg,
            cdeg,
            s.add((l - 1) * (od as usize + 1)),
        );
        let k_ = k as usize;
        if ihat == 1 {
            if m != n {
                loesswarn(123);
            }
            let mut i = 1usize;
            while l as i32 != *psi.add(i - 1) {
                i += 1;
                if i >= nf_ {
                    loesswarn(123);
                    break;
                }
            }
            for i1 in 0..nf_ {
                *eta.add(i1) = 0.0;
            }
            *eta.add(i - 1) = *w.add(i - 1);
            dqrsl_qty(b, nf, nf, k, fr.qraux, eta);
            for i1 in 0..k_ {
                *dgamma.add(i1) = 0.0;
            }
            for j in 0..k_ {
                let i2 = *eta.add(j);
                for i1 in 0..k_ {
                    *dgamma.add(i1) = rfma(i2, *e.add(j + i1 * 15), *dgamma.add(i1));
                }
            }
            for j in 0..k_ {
                *dgamma.add(j) = if tol < *sigma.add(j) {
                    *dgamma.add(j) / *sigma.add(j)
                } else {
                    0.0
                };
            }
            *o.add(l - 1) = blas::ddot(k, g, 15, dgamma, 1);
        } else if ihat == 2 {
            for i1 in 0..n as usize {
                *o.add((l - 1) + i1 * m as usize) = 0.0;
            }
            for j in 0..k_ {
                for i1 in 0..nf_ {
                    *eta.add(i1) = 0.0;
                }
                for i1 in 0..k_ {
                    *eta.add(i1) = *e.add(i1 + j * 15);
                }
                dqrsl_qy(b, nf, nf, k, fr.qraux, eta);
                let scale = if tol < *sigma.add(j) {
                    1.0 / *sigma.add(j)
                } else {
                    0.0
                };
                for i1 in 0..nf_ {
                    *eta.add(i1) *= scale * *w.add(i1);
                }
                for i in 0..nf_ {
                    let oo = o.add((l - 1) + (*psi.add(i) - 1) as usize * m as usize);
                    *oo = rfma(*g.add(j * 15), *eta.add(i), *oo);
                }
            }
        }
    }
    (rcond, sing)
}

/// One vertex's terms of the diagonal of the operator, `ehg139`'s `trl`
/// branch: for data point `pii`, the `i`-th neighbour of vertex `l`, the
/// surface at `pii` of the vertex fit to `w(i)` at `i` alone, added to
/// `diagl(pii)`.
#[derive(Clone, Copy)]
struct Diag {
    n: usize,
    d: usize,
    nf: i32,
    k: i32,
    l: usize,
    tol: f64,
    b: *mut f64,
    qraux: *const f64,
    w: *const f64,
    u: *const f64,
    e: *const f64,
    sigma: *const f64,
    x: *const f64,
    psi: *const i32,
    diagl: *mut f64,
    tree: Tree,
}

// The workers read the vertex fit, and each writes its own points' `diagl`.
unsafe impl Send for Diag {}
unsafe impl Sync for Diag {}

impl Diag {
    /// The term of `pii` with `eta`, `dgamma`, the vertex values `vval2`
    /// (zero but at vertex `l` while it is evaluated) and `ev` the caller's.
    unsafe fn term(
        &self,
        pii: i32,
        i: usize,
        eta: *mut f64,
        dgamma: *mut f64,
        vval2: *mut f64,
        z: &mut [f64],
        ev: &mut Eval,
    ) {
        if *self.psi.add(i - 1) != pii {
            loesswarn(194);
        }
        let (nf_, k_, d1) = (self.nf as usize, self.k as usize, self.d + 1);
        for i5 in 0..nf_ {
            *eta.add(i5) = 0.0;
        }
        *eta.add(i - 1) = *self.w.add(i - 1);
        dqrsl_qty(self.b, self.nf, self.nf, self.k, self.qraux, eta);
        for j in 0..k_ {
            *dgamma.add(j) = if self.tol < *self.sigma.add(j) {
                blas::ddot(self.k, self.u.add(j * 15), 1, eta, 1) / *self.sigma.add(j)
            } else {
                0.0
            };
        }
        let vl = vval2.add((self.l - 1) * d1);
        for j in 0..d1 {
            *vl.add(j) = if j < k_ {
                blas::ddot(self.k, self.e.add(j), 15, dgamma, 1)
            } else {
                0.0
            };
        }
        for i5 in 0..self.d {
            z[i5] = *self.x.add((pii - 1) as usize + i5 * self.n);
        }
        let tree = Tree {
            vval: vval2,
            ..self.tree
        };
        let term = tree.eval(z, ev);
        *self.diagl.add((pii - 1) as usize) += term;
        for i5 in 0..d1 {
            *vl.add(i5) = 0.0;
        }
    }

    /// The terms of `items`, `(pii, i)` in the Fortran's order. Each point
    /// of a vertex is in one cell and writes only its own `diagl`, so runs
    /// of them go to parallel workers, each with its own copy of `b` (whose
    /// diagonal `dqrsl` swaps with `qraux` while it works), `eta`, `dgamma`
    /// and vertex values. The copies sit at the originals' addresses modulo
    /// 64, as the BLAS rounds by them; the warnings come back in order.
    unsafe fn terms(
        &self,
        items: &[(i32, usize)],
        eta: *mut f64,
        dgamma: *mut f64,
        vval2: *mut f64,
        nvd1: usize,
        ev: &mut Eval,
    ) {
        let (nf_, k_) = (self.nf as usize, self.k as usize);
        let work = items.len() * nf_ * k_;
        let nrun = if work >= DIAG_PAR {
            (rayon::current_num_threads() * 2)
                .min(items.len() / 16)
                .max(1)
        } else {
            1
        };
        if nrun == 1 {
            let mut z = vec![0.0f64; self.d];
            for &(pii, i) in items {
                self.term(pii, i, eta, dgamma, vval2, &mut z, ev);
            }
            return;
        }
        let edges: Vec<usize> = (0..=nrun).map(|r| r * items.len() / nrun).collect();
        let (eo, go, bo) = (
            (eta as usize % PAGE) / 8,
            (dgamma as usize % PAGE) / 8,
            (self.b as usize % PAGE) / 8,
        );
        let run = |r: usize| -> Vec<String> {
            let prior = take_warnings();
            let mut eb = Buf::new(nf_ + PAGE / 8, PAGE);
            let mut gb = Buf::new(15 + PAGE / 8, PAGE);
            let mut bb = Buf::new(nf_ * k_ + PAGE / 8, PAGE);
            let (eta, dgamma, b) = (eb.ptr().add(eo), gb.ptr().add(go), bb.ptr().add(bo));
            std::ptr::copy_nonoverlapping(self.b, b, nf_ * k_);
            let mut vv = vec![0.0f64; nvd1];
            let mut ev = Eval::new();
            let mut z = vec![0.0f64; self.d];
            let dg = Diag { b, ..*self };
            for &(pii, i) in &items[edges[r]..edges[r + 1]] {
                dg.term(pii, i, eta, dgamma, vv.as_mut_ptr(), &mut z, &mut ev);
            }
            let mine = take_warnings();
            WARNINGS.with(|w| *w.borrow_mut() = prior);
            mine
        };
        use rayon::prelude::*;
        let msgs: Vec<Vec<String>> = (0..nrun).into_par_iter().map(run).collect();
        for m in msgs.into_iter().flatten() {
            warn(m);
        }
    }
}

/// The work (points times `nf` times `k`) from which a vertex's diagonal
/// terms run in parallel.
const DIAG_PAR: usize = 1 << 18;

/// The modulus of the addresses the workers' copies share with the
/// originals: Accelerate's `ddot` rounds by its `y`'s address modulo 16
/// bytes on short vectors and modulo 256 on long ones.
const PAGE: usize = 4096;

unsafe fn ehg139(
    v: *mut f64,
    nvmax: i32,
    nv: i32,
    n: i32,
    d: i32,
    nf: i32,
    f: f64,
    x: *const f64,
    pi: *const i32,
    psi: *mut i32,
    y: *const f64,
    rw: *const f64,
    mut trl: f64,
    kernel: i32,
    mut k: i32,
    dist: *mut f64,
    phi: *mut f64,
    eta: *mut f64,
    b: *mut f64,
    od: i32,
    w: *mut f64,
    diagl: *mut f64,
    vval2: *mut f64,
    vc: i32,
    a: *const i32,
    xi: *const f64,
    lo: *const i32,
    hi: *const i32,
    c: *const i32,
    mut rcond: f64,
    mut sing: i32,
    dd: i32,
    tdeg: i32,
    cdeg: *const i32,
    lq: *mut i32,
    lf: *mut f64,
    setlf: bool,
    s: *mut f64,
) -> (f64, i32, f64, i32) {
    let fr = Frame::new(&EHG139_FRAME);
    let (sigma, u, e, dgamma) = (fr.sigma, fr.u, fr.e, fr.dgamma);
    let d_ = d as usize;
    let d1 = d_ + 1;
    let (n_, nf_, nvm) = (n as usize, nf as usize, nvmax as usize);
    if k > nf - 1 {
        loesswarn(104);
    }
    if k > 15 {
        loesswarn(105);
    }
    if trl != 0.0 {
        for i in 0..n_ {
            *diagl.add(i) = 0.0;
        }
        for i in 0..(nv as usize) * d1 {
            *vval2.add(i) = 0.0;
        }
    }
    for i in 0..n_ {
        *psi.add(i) = i as i32 + 1;
    }
    let mut q = vec![0.0f64; d_];
    let mut z = vec![0.0f64; d_];
    let tree = Tree {
        d,
        vc,
        nvmax,
        a,
        c,
        hi,
        lo,
        v,
        vval: vval2,
        xi,
    };
    let mut ev = Eval::new();
    let mut items: Vec<(i32, usize)> = Vec::new();
    for l in 1..=nv as usize {
        for i5 in 0..d_ {
            q[i5] = *v.add((l - 1) + i5 * nvm);
        }
        let tol;
        (k, rcond, sing, tol) = ehg127(
            &q,
            n,
            d,
            nf,
            f,
            x,
            psi,
            y,
            rw,
            kernel,
            k,
            dist,
            eta,
            b,
            od,
            w,
            rcond,
            sing,
            &fr,
            dd,
            tdeg,
            cdeg,
            s.add((l - 1) * (od as usize + 1)),
        );
        let k_ = k as usize;
        if trl != 0.0 {
            for i in 0..n_ {
                *phi.add(i) = 0.0;
            }
            for i in 0..nf_ {
                *phi.add((*psi.add(i) - 1) as usize) = (i + 1) as f64;
            }
            for i5 in 0..d_ {
                z[i5] = *v.add((l - 1) + i5 * nvm);
            }
            let leaf = ehg137(&z, a, xi, lo, hi);
            items.clear();
            for &lf_ in &leaf {
                let (lo_l, hi_l) = (*lo.add((lf_ - 1) as usize), *hi.add((lf_ - 1) as usize));
                for ii in lo_l..=hi_l {
                    let pii = *pi.add((ii - 1) as usize);
                    let i = *phi.add((pii - 1) as usize) as usize;
                    if i != 0 {
                        items.push((pii, i));
                    }
                }
            }
            let dg = Diag {
                n: n_,
                d: d_,
                nf,
                k,
                l,
                tol,
                b,
                qraux: fr.qraux,
                w,
                u,
                e,
                sigma,
                x,
                psi,
                diagl,
                tree,
            };
            dg.terms(&items, eta, dgamma, vval2, nv as usize * d1, &mut ev);
        }
        if setlf {
            if k < d + 1 {
                loesswarn(196);
            }
            for i5 in 0..nf_ {
                *lq.add((l - 1) + i5 * nvm) = *psi.add(i5);
            }
            for i6 in 0..nf_ {
                for i5 in 0..d1 {
                    *lf.add(i5 + (l - 1) * d1 + i6 * d1 * nvm) = 0.0;
                }
            }
            for j in 0..k_ {
                for i5 in 0..nf_ {
                    *eta.add(i5) = 0.0;
                }
                for i5 in 0..k_ {
                    *eta.add(i5) = *u.add(i5 + j * 15);
                }
                dqrsl_qy(b, nf, nf, k, fr.qraux, eta);
                let scale = if tol < *sigma.add(j) {
                    1.0 / *sigma.add(j)
                } else {
                    0.0
                };
                for i5 in 0..nf_ {
                    *eta.add(i5) *= scale * *w.add(i5);
                }
                for i in 0..nf_ {
                    let i7 = *eta.add(i);
                    for i5 in 0..d1 {
                        let o = lf.add(i5 + (l - 1) * d1 + i * d1 * nvm);
                        *o = if i5 < k_ {
                            rfma(*e.add(i5 + j * 15), i7, *o)
                        } else {
                            0.0
                        };
                    }
                }
            }
        }
    }
    if trl != 0.0 {
        if n <= 0 {
            trl = 0.0;
        } else {
            let mut i1 = *diagl.add(n_ - 1);
            for i2 in (1..n_).rev() {
                i1 += *diagl.add(i2 - 1);
            }
            trl = i1;
        }
    }
    (trl, k, rcond, sing)
}

/// R's workspace: `iv` one-based, `v` 512-byte aligned, and `tau`.
struct Workspace {
    iv: Vec<i32>,
    vbuf: Buf,
    tau: i32,
}

impl Workspace {
    fn v(&mut self) -> *mut f64 {
        self.vbuf.ptr()
    }

    /// `wv(iv(k))`.
    unsafe fn wv(&mut self, k: usize) -> *mut f64 {
        let off = (self.iv[k] - 1) as usize;
        self.vbuf.ptr().add(off)
    }

    /// `iv(iv(k))`.
    unsafe fn ivv(&mut self, k: usize) -> *mut i32 {
        let off = self.iv[k] as usize;
        self.iv.as_mut_ptr().add(off)
    }

    /// `loess_workspace`.
    fn new(
        d: i32,
        n: i32,
        span: f64,
        degree: i32,
        nonparametric: i32,
        drop_square: &[i32],
        sum_drop_sqr: i32,
        set_lf: bool,
    ) -> Result<Workspace, String> {
        let nvmax = 200.max(n);
        let nf = n.min((n as f64 * span + 1e-5).floor() as i32);
        if nf <= 0 {
            return Err("span is too small".to_string());
        }
        let tau0 = if degree > 1 {
            ((d + 2) * (d + 1)) / 2
        } else {
            d + 1
        };
        let tau = tau0 - sum_drop_sqr;
        let mut dlv =
            50.0 + (3 * d + 3) as f64 * nvmax as f64 + n as f64 + (tau0 as f64 + 2.0) * nf as f64;
        let mut dliv = 50.0 + (2f64.powi(d) + 4.0) * nvmax as f64 + 2.0 * n as f64;
        if set_lf {
            dlv += (d as f64 + 1.0) * nf as f64 * nvmax as f64;
            dliv += nf as f64 * nvmax as f64;
        }
        if !(dlv < i32::MAX as f64 && dliv < i32::MAX as f64) {
            return Err(format!(
                "workspace required ({:.0}) is too large{}",
                dlv.max(dliv),
                if set_lf {
                    " probably because of setting 'se = TRUE'."
                } else {
                    "."
                }
            ));
        }
        let lv = dlv as i32;
        let liv = dliv as i32;
        let mut ws = Workspace {
            iv: vec![0; liv as usize + 1],
            vbuf: Buf::new(lv as usize, 512),
            tau,
        };
        let v = ws.v();
        unsafe {
            lowesd(
                &mut ws.iv, liv, lv, v, d, n, span, degree, nf, nvmax, set_lf,
            )
        };
        ws.iv[33] = nonparametric;
        for i in 0..d as usize {
            ws.iv[i + 41] = drop_square[i];
        }
        Ok(ws)
    }
}

unsafe fn lowesd(
    iv: &mut [i32],
    liv: i32,
    lv: i32,
    v: *mut f64,
    d: i32,
    n: i32,
    f: f64,
    ideg: i32,
    nf: i32,
    nvmax: i32,
    setlf: bool,
) {
    iv[28] = 171;
    iv[2] = d;
    iv[3] = n;
    let vc = 1 << d;
    iv[4] = vc;
    if !(0.0 < f) {
        loesswarn(120);
    }
    iv[19] = nf;
    iv[20] = 1;
    let i1 = match ideg {
        0 => 1,
        1 => d + 1,
        2 => (((d + 2) * (d + 1)) as f64 / 2.0) as i32,
        _ => 0,
    };
    iv[29] = i1;
    iv[21] = 1;
    iv[14] = nvmax;
    let ncmax = nvmax;
    iv[17] = ncmax;
    iv[30] = 0;
    iv[32] = ideg;
    if ideg < 0 {
        loesswarn(195);
    }
    if ideg > 2 {
        loesswarn(195);
    }
    iv[33] = d;
    for i2 in 41..50 {
        iv[i2] = ideg;
    }
    iv[7] = 50;
    iv[8] = iv[7] + ncmax;
    iv[9] = iv[8] + vc * ncmax;
    iv[10] = iv[9] + ncmax;
    iv[22] = iv[10] + ncmax;
    let j = iv[22] - 1;
    for i in 1..=n {
        iv[(j + i) as usize] = i;
    }
    iv[23] = iv[22] + n;
    iv[25] = iv[23] + nvmax;
    iv[27] = if setlf { iv[25] + nvmax * nf } else { iv[25] };
    let bound = iv[27] + n;
    if bound - 1 > liv {
        loesswarn(102);
    }
    iv[11] = 50;
    iv[13] = iv[11] + nvmax * d;
    iv[12] = iv[13] + (d + 1) * nvmax;
    iv[15] = iv[12] + ncmax;
    iv[16] = iv[15] + n;
    iv[18] = iv[16] + nf;
    iv[24] = iv[18] + iv[29] * nf;
    iv[34] = iv[24] + (d + 1) * nvmax;
    iv[26] = if setlf {
        iv[34] + (d + 1) * nvmax * nf
    } else {
        iv[34]
    };
    let bound = iv[26] + nf;
    if bound - 1 > lv {
        loesswarn(103);
    }
    *v = f;
    *v.add(1) = 0.05;
    *v.add(2) = 0.0;
    *v.add(3) = 1.0;
}

unsafe fn lowesb(
    xx: *const f64,
    yy: *const f64,
    ww: *const f64,
    diagl: *mut f64,
    infl: bool,
    ws: &mut Workspace,
) {
    if ws.iv[28] == 173 {
        loesswarn(174);
    }
    if ws.iv[28] != 172 && ws.iv[28] != 171 {
        loesswarn(171);
    }
    ws.iv[28] = 173;
    let trl = if infl { 1.0 } else { 0.0 };
    let setlf = ws.iv[27] != ws.iv[25];
    let v = ws.v();
    let iv = &ws.iv;
    let (d, n, vc, nvmax, nf) = (iv[2], iv[3], iv[4], iv[14], iv[19]);
    let (kernel, k0, ncmax, sing0) = (iv[20], iv[29], iv[17], iv[30]);
    let (dd, tdeg) = (iv[33], iv[32]);
    let f = *v;
    let ntol = ifloor(n as f64 * *v.add(1));
    let fd0 = *v.add(2);
    let rcond0 = *v.add(3);
    let cdeg = ws.iv.as_ptr().add(41);
    let (a, c, hi, lo, pi, psi, vhit) = (
        ws.ivv(7),
        ws.ivv(8),
        ws.ivv(9),
        ws.ivv(10),
        ws.ivv(22),
        ws.ivv(27),
        ws.ivv(23),
    );
    let lq = ws.ivv(25);
    let (vv, vval, xi, dist, eta, b) = (
        ws.wv(11),
        ws.wv(13),
        ws.wv(12),
        ws.wv(15),
        ws.wv(16),
        ws.wv(18),
    );
    let (w, vval2, lf) = (ws.wv(26), ws.wv(24), ws.wv(34));
    // ehg131
    if d > 8 {
        loesswarn(101);
    }
    ehg126(d, n, vc, xx, vv, nvmax);
    let mut nv = vc;
    let mut nc = 1;
    for j in 1..=vc {
        *c.add(((j - 1) + (nc - 1) * vc) as usize) = j;
        *vhit.add((j - 1) as usize) = 0;
    }
    let mut delta_buf = Buf::new(8, 64);
    let delta = delta_buf.ptr();
    for i1 in 0..d {
        *delta.add(i1 as usize) =
            *vv.add(((vc - 1) + i1 * nvmax) as usize) - *vv.add((i1 * nvmax) as usize);
    }
    let fd = fd0 * blas::dnrm2(d, delta, 1);
    for i in 0..n as usize {
        *pi.add(i) = i as i32 + 1;
    }
    (nv, nc) = ehg124(
        1, n, d, n, nv, nc, ncmax, vc, xx, pi, a, xi, lo, hi, c, vv, vhit, nvmax, ntol, fd, dd,
    );
    if trl != 0.0 {
        for i in 0..(nv * (d + 1)) as usize {
            *vval2.add(i) = 0.0;
        }
    }
    let (_, k, rcond, sing) = ehg139(
        vv, nvmax, nv, n, d, nf, f, xx, pi, psi, yy, ww, trl, kernel, k0, dist, dist, eta, b, d, w,
        diagl, vval2, vc, a, xi, lo, hi, c, rcond0, sing0, dd, tdeg, cdeg, lq, lf, setlf, vval,
    );
    let _ = ncmax;
    ws.iv[29] = k;
    ws.iv[5] = nc;
    ws.iv[6] = nv;
    *v.add(2) = fd;
    *v.add(3) = rcond;
    ws.iv[30] = sing;
    if (ws.iv[14] as f64) < ws.iv[6] as f64 + ws.iv[4] as f64 / 2.0 {
        ehg183(
            "k-d tree limited by memory; nvmax=",
            ws.iv.as_ptr().add(14),
            1,
            1,
        );
    } else if ws.iv[17] < ws.iv[5] + 2 {
        ehg183(
            "k-d tree limited by memory. ncmax=",
            ws.iv.as_ptr().add(17),
            1,
            1,
        );
    }
}

unsafe fn tree_of(ws: &mut Workspace) -> Tree {
    Tree {
        d: ws.iv[2],
        vc: ws.iv[4],
        nvmax: ws.iv[14],
        a: ws.ivv(7),
        c: ws.ivv(8),
        hi: ws.ivv(9),
        lo: ws.ivv(10),
        v: ws.wv(11),
        vval: ws.wv(13),
        xi: ws.wv(12),
    }
}

unsafe fn lowese(ws: &mut Workspace, m: i32, z: *const f64, s: *mut f64) {
    if ws.iv[28] == 172 {
        loesswarn(172);
    }
    if ws.iv[28] != 173 {
        loesswarn(173);
    }
    let tr = tree_of(ws);
    ehg133(&tr, m, z, s);
}

unsafe fn lowesf(
    xx: *const f64,
    yy: *const f64,
    ww: *const f64,
    ws: &mut Workspace,
    m: i32,
    z: *const f64,
    l: *mut f64,
    ihat: i32,
    s: *mut f64,
) {
    if !(171 <= ws.iv[28] && ws.iv[28] <= 174) {
        loesswarn(171);
    }
    ws.iv[28] = 172;
    if ws.iv[14] < ws.iv[19] {
        loesswarn(186);
    }
    let v = ws.v();
    let iv = &ws.iv;
    let (n, d, nf, kernel, k, sing0, dd, tdeg) =
        (iv[3], iv[2], iv[19], iv[20], iv[29], iv[30], iv[33], iv[32]);
    let f = *v;
    let rcond0 = *v.add(3);
    let cdeg = ws.iv.as_ptr().add(41);
    let psi = ws.ivv(22);
    let (dist, eta, b, w) = (ws.wv(15), ws.wv(16), ws.wv(18), ws.wv(26));
    let (rcond, sing) = ehg136(
        z, m, m, n, d, nf, f, xx, psi, yy, ww, kernel, k, dist, eta, b, 0, l, ihat, w, rcond0,
        sing0, dd, tdeg, cdeg, s,
    );
    *v.add(3) = rcond;
    ws.iv[30] = sing;
}

unsafe fn lowesl(ws: &mut Workspace, m: i32, z: *const f64, l: *mut f64) {
    if ws.iv[28] == 172 {
        loesswarn(172);
    }
    if ws.iv[28] != 173 {
        loesswarn(173);
    }
    if ws.iv[26] == ws.iv[34] {
        loesswarn(175);
    }
    let (n, nf, nv) = (ws.iv[3], ws.iv[19], ws.iv[6]);
    let tr = tree_of(ws);
    let (lf, lq) = (ws.wv(34), ws.ivv(25));
    ehg191(m, z, l, &tr, n, nf, nv, lf, lq);
}

/// `lowesw`: the bisquare robustness weights of the residuals.
fn lowesw(res: &[f64]) -> Vec<f64> {
    let n = res.len() as i32;
    let mut rw: Vec<f64> = res.iter().map(|r| r.abs()).collect();
    let mut pi: Vec<i32> = (1..=n).collect();
    let nh = ifloor(n as f64 / 2.0) + 1;
    unsafe { ehg106(1, n, nh, 1, rw.as_ptr(), pi.as_mut_ptr()) };
    let cmad = if (n - nh) + 1 < nh {
        unsafe { ehg106(1, nh - 1, nh - 1, 1, rw.as_ptr(), pi.as_mut_ptr()) };
        3.0 * (rw[(pi[(nh - 1) as usize] - 1) as usize] + rw[(pi[(nh - 2) as usize] - 1) as usize])
    } else {
        6.0 * rw[(pi[(nh - 1) as usize] - 1) as usize]
    };
    let rsmall = f64::MIN_POSITIVE;
    if cmad < rsmall {
        rw.iter_mut().for_each(|r| *r = 1.0);
    } else {
        for r in rw.iter_mut() {
            if cmad * 0.999 < *r {
                *r = 0.0;
            } else if cmad * 0.001 < *r {
                let t = *r / cmad;
                let t = rfma(-t, t, 1.0);
                *r = t * t;
            } else {
                *r = 1.0;
            }
        }
    }
    rw
}

/// `lowesp`: the pseudovalues of a robust fit.
fn lowesp(y: &[f64], yhat: &[f64], pwgts: &[f64], rwgts: &[f64]) -> Vec<f64> {
    let n = y.len();
    let mut ytilde: Vec<f64> = (0..n)
        .map(|i| (y[i] - yhat[i]).abs() * pwgts[i].sqrt())
        .collect();
    let mut pi: Vec<i32> = (1..=n as i32).collect();
    let m = ifloor(n as f64 / 2.0) + 1;
    unsafe { ehg106(1, n as i32, m, 1, ytilde.as_ptr(), pi.as_mut_ptr()) };
    let mad = if (n as i32 - m) + 1 < m {
        unsafe { ehg106(1, m - 1, m - 1, 1, ytilde.as_ptr(), pi.as_mut_ptr()) };
        (ytilde[(pi[(m - 2) as usize] - 1) as usize] + ytilde[(pi[(m - 1) as usize] - 1) as usize])
            / 2.0
    } else {
        ytilde[(pi[(m - 1) as usize] - 1) as usize]
    };
    let c = (6.0 * mad) * (6.0 * mad) / 5.0;
    for i in 0..n {
        let r = y[i] - yhat[i];
        ytilde[i] = 1.0 - ((r * r) * pwgts[i]) / c;
    }
    for i in 0..n {
        ytilde[i] *= rwgts[i].sqrt();
    }
    let i4 = if n == 0 {
        0.0
    } else {
        let mut i1 = ytilde[n - 1];
        for i2 in (1..n).rev() {
            i1 += ytilde[i2 - 1];
        }
        i1
    };
    let c = n as f64 / i4;
    for i in 0..n {
        ytilde[i] = rfma(c * rwgts[i], y[i] - yhat[i], yhat[i]);
    }
    ytilde
}

type Kd = (Vec<i32>, Vec<i32>, Vec<f64>, Vec<f64>, Vec<f64>);

/// `loess_prune`.
unsafe fn prune(ws: &mut Workspace) -> Kd {
    let iv = &ws.iv;
    let d = iv[2] as usize;
    let vc = (iv[4] - 1) as usize;
    let nc = iv[5] as usize;
    let nv = iv[6] as usize;
    let a1 = (iv[7] - 1) as usize;
    let v1 = (iv[11] - 1) as usize;
    let xi1 = (iv[12] - 1) as usize;
    let vv1 = (iv[13] - 1) as usize;
    let nvmax = iv[14] as usize;
    let parameter = vec![iv[2], iv[3], iv[4], iv[5], iv[6], iv[22] - 1, iv[15] - 1];
    let a: Vec<i32> = (0..nc).map(|i| iv[a1 + 1 + i]).collect();
    let v = ws.v();
    let mut vert = vec![0.0f64; 2 * d];
    for i in 0..d {
        let k = nvmax * i;
        vert[i] = *v.add(v1 + k);
        vert[i + d] = *v.add(v1 + vc + k);
    }
    let xi: Vec<f64> = (0..nc).map(|i| *v.add(xi1 + i)).collect();
    let vval: Vec<f64> = (0..(d + 1) * nv).map(|i| *v.add(vv1 + i)).collect();
    (parameter, a, xi, vert, vval)
}

/// `loess_grow`: a workspace holding the k-d tree and vertex values.
unsafe fn grow(parameter: &[i32], a: &[i32], xi: &[f64], vert: &[f64], vval: &[f64]) -> Workspace {
    let d = parameter[0];
    let vc = parameter[2];
    let nc = parameter[3];
    let nv = parameter[4];
    let liv = parameter[5];
    let lv = parameter[6];
    let mut ws = Workspace {
        iv: vec![0; liv as usize + 1],
        vbuf: Buf::new(lv as usize, 512),
        tau: 0,
    };
    {
        let iv = &mut ws.iv;
        iv[2] = d;
        iv[3] = parameter[1];
        iv[4] = vc;
        iv[6] = nv;
        iv[14] = nv;
        iv[5] = nc;
        iv[17] = nc;
        iv[7] = 50;
        iv[8] = iv[7] + nc;
        iv[9] = iv[8] + vc * nc;
        iv[10] = iv[9] + nc;
        iv[11] = 50;
        iv[13] = iv[11] + nv * d;
        iv[12] = iv[13] + (d + 1) * nv;
        iv[28] = 173;
    }
    let v1 = (ws.iv[11] - 1) as usize;
    let xi1 = (ws.iv[12] - 1) as usize;
    let a1 = (ws.iv[7] - 1) as usize;
    let vv1 = (ws.iv[13] - 1) as usize;
    let v = ws.v();
    let d_ = d as usize;
    for i in 0..d_ {
        let k = nv as usize * i;
        *v.add(v1 + k) = vert[i];
        *v.add(v1 + vc as usize - 1 + k) = vert[i + d_];
    }
    for i in 0..nc as usize {
        *v.add(xi1 + i) = xi[i];
        ws.iv[a1 + 1 + i] = a[i];
    }
    let k = (d_ + 1) * nv as usize;
    for i in 0..k {
        *v.add(vv1 + i) = vval[i];
    }
    let (iv8, iv9, iv10) = (ws.iv[8] as usize, ws.iv[9] as usize, ws.iv[10] as usize);
    let ivp = ws.iv.as_mut_ptr();
    ehg169(
        d,
        vc,
        nc,
        nv,
        nv,
        v.add(v1),
        ivp.add(a1 + 1),
        v.add(xi1),
        ivp.add(iv8),
        ivp.add(iv9),
        ivp.add(iv10),
    );
    ws
}

type RawOut<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    f64,
    f64,
    f64,
    Option<(
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    )>,
    Vec<String>,
);

fn value_error(msg: String) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(msg)
}

/// `loess_raw`: the fit at the data by the method `surf_stat` names.
/// Returns `(fitted, diagonal, trL, one_delta, two_delta, kd, warnings)`.
#[pyfunction]
#[pyo3(signature = (y, x, weights, robust, d, n, span, degree, nonparametric, drop_square, sum_drop_sqr, cell, surf_stat, set_lf))]
pub fn loess_raw<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray1<'py, f64>,
    weights: PyReadonlyArray1<'py, f64>,
    robust: PyReadonlyArray1<'py, f64>,
    d: i32,
    n: i32,
    span: f64,
    degree: i32,
    nonparametric: i32,
    drop_square: PyReadonlyArray1<'py, i32>,
    sum_drop_sqr: i32,
    cell: f64,
    surf_stat: &str,
    set_lf: bool,
) -> PyResult<RawOut<'py>> {
    let (y, x, weights, robust) = (
        y.as_slice()?,
        x.as_slice()?,
        weights.as_slice()?,
        robust.as_slice()?,
    );
    let drop_square = drop_square.as_slice()?;
    let n_ = n as usize;
    let _ = take_warnings();
    let mut ws = Workspace::new(
        d,
        n,
        span,
        degree,
        nonparametric,
        drop_square,
        sum_drop_sqr,
        set_lf,
    )
    .map_err(value_error)?;
    unsafe { *ws.v().add(1) = cell };
    let mut surface = vec![0.0f64; n_];
    let mut diagonal = vec![0.0f64; n_];
    let (mut trl, mut one_delta, mut two_delta) = (0.0, 0.0, 0.0);
    let mut kd: Option<Kd> = None;
    let mut dzero = 0.0f64;
    unsafe {
        match surf_stat {
            "interpolate/none" => {
                lowesb(
                    x.as_ptr(),
                    y.as_ptr(),
                    robust.as_ptr(),
                    &mut dzero,
                    false,
                    &mut ws,
                );
                lowese(&mut ws, n, x.as_ptr(), surface.as_mut_ptr());
                kd = Some(prune(&mut ws));
            }
            "direct/none" => {
                lowesf(
                    x.as_ptr(),
                    y.as_ptr(),
                    robust.as_ptr(),
                    &mut ws,
                    n,
                    x.as_ptr(),
                    &mut dzero,
                    0,
                    surface.as_mut_ptr(),
                );
            }
            "interpolate/1.approx" => {
                lowesb(
                    x.as_ptr(),
                    y.as_ptr(),
                    weights.as_ptr(),
                    diagonal.as_mut_ptr(),
                    true,
                    &mut ws,
                );
                lowese(&mut ws, n, x.as_ptr(), surface.as_mut_ptr());
                let nsing = ws.iv[30];
                for v in &diagonal {
                    trl += v;
                }
                (one_delta, two_delta) = lowesa(trl, n, d, ws.tau, nsing);
                kd = Some(prune(&mut ws));
            }
            "interpolate/2.approx" => {
                lowesb(
                    x.as_ptr(),
                    y.as_ptr(),
                    weights.as_ptr(),
                    &mut dzero,
                    false,
                    &mut ws,
                );
                lowese(&mut ws, n, x.as_ptr(), surface.as_mut_ptr());
                let nsing = ws.iv[30];
                trl = ehg196(ws.tau, d, span);
                (one_delta, two_delta) = lowesa(trl, n, d, ws.tau, nsing);
                kd = Some(prune(&mut ws));
            }
            "direct/approximate" => {
                lowesf(
                    x.as_ptr(),
                    y.as_ptr(),
                    weights.as_ptr(),
                    &mut ws,
                    n,
                    x.as_ptr(),
                    diagonal.as_mut_ptr(),
                    1,
                    surface.as_mut_ptr(),
                );
                let nsing = ws.iv[30];
                for v in &diagonal {
                    trl += v;
                }
                (one_delta, two_delta) = lowesa(trl, n, d, ws.tau, nsing);
            }
            "interpolate/exact" => {
                let mut hat = vec![0.0f64; n_ * n_];
                let mut ll = vec![0.0f64; n_ * n_];
                lowesb(
                    x.as_ptr(),
                    y.as_ptr(),
                    weights.as_ptr(),
                    diagonal.as_mut_ptr(),
                    true,
                    &mut ws,
                );
                lowesl(&mut ws, n, x.as_ptr(), hat.as_mut_ptr());
                (trl, one_delta, two_delta) = lowesc(n, hat.as_mut_ptr(), ll.as_mut_ptr());
                lowese(&mut ws, n, x.as_ptr(), surface.as_mut_ptr());
                kd = Some(prune(&mut ws));
            }
            "direct/exact" => {
                let mut hat = vec![0.0f64; n_ * n_];
                let mut ll = vec![0.0f64; n_ * n_];
                lowesf(
                    x.as_ptr(),
                    y.as_ptr(),
                    weights.as_ptr(),
                    &mut ws,
                    n,
                    x.as_ptr(),
                    hat.as_mut_ptr(),
                    2,
                    surface.as_mut_ptr(),
                );
                (trl, one_delta, two_delta) = lowesc(n, hat.as_mut_ptr(), ll.as_mut_ptr());
                for i in 0..n_ {
                    diagonal[i] = hat[i * (n_ + 1)];
                }
            }
            _ => {}
        }
    }
    let kd = kd.map(|(p, a, xi, vert, vval)| {
        (
            p.into_pyarray(py),
            a.into_pyarray(py),
            xi.into_pyarray(py),
            vert.into_pyarray(py),
            vval.into_pyarray(py),
        )
    });
    Ok((
        surface.into_pyarray(py),
        diagonal.into_pyarray(py),
        trl,
        one_delta,
        two_delta,
        kd,
        take_warnings(),
    ))
}

/// `loess_dfit`: the direct fit at `m` points.
#[pyfunction]
pub fn loess_dfit<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray1<'py, f64>,
    x_evaluate: PyReadonlyArray1<'py, f64>,
    weights: PyReadonlyArray1<'py, f64>,
    span: f64,
    degree: i32,
    nonparametric: i32,
    drop_square: PyReadonlyArray1<'py, i32>,
    sum_drop_sqr: i32,
    d: i32,
    n: i32,
    m: i32,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Vec<String>)> {
    let _ = take_warnings();
    let mut ws = Workspace::new(
        d,
        n,
        span,
        degree,
        nonparametric,
        drop_square.as_slice()?,
        sum_drop_sqr,
        false,
    )
    .map_err(value_error)?;
    let mut fit = vec![0.0f64; m as usize];
    let mut dzero = 0.0f64;
    unsafe {
        lowesf(
            x.as_slice()?.as_ptr(),
            y.as_slice()?.as_ptr(),
            weights.as_slice()?.as_ptr(),
            &mut ws,
            m,
            x_evaluate.as_slice()?.as_ptr(),
            &mut dzero,
            0,
            fit.as_mut_ptr(),
        );
    }
    Ok((fit.into_pyarray(py), take_warnings()))
}

/// `loess_dfitse`: the direct fit at `m` points with its operator `L`.
#[pyfunction]
pub fn loess_dfitse<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray1<'py, f64>,
    x_evaluate: PyReadonlyArray1<'py, f64>,
    weights: PyReadonlyArray1<'py, f64>,
    robust: PyReadonlyArray1<'py, f64>,
    family_gaussian: bool,
    span: f64,
    degree: i32,
    nonparametric: i32,
    drop_square: PyReadonlyArray1<'py, i32>,
    sum_drop_sqr: i32,
    d: i32,
    n: i32,
    m: i32,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Vec<String>,
)> {
    let _ = take_warnings();
    let mut ws = Workspace::new(
        d,
        n,
        span,
        degree,
        nonparametric,
        drop_square.as_slice()?,
        sum_drop_sqr,
        false,
    )
    .map_err(value_error)?;
    let mut fit = vec![0.0f64; m as usize];
    let mut l = vec![0.0f64; n as usize * m as usize];
    let (xs, ys, xe) = (
        x.as_slice()?.as_ptr(),
        y.as_slice()?.as_ptr(),
        x_evaluate.as_slice()?.as_ptr(),
    );
    unsafe {
        lowesf(
            xs,
            ys,
            weights.as_slice()?.as_ptr(),
            &mut ws,
            m,
            xe,
            l.as_mut_ptr(),
            2,
            fit.as_mut_ptr(),
        );
        if !family_gaussian {
            let mut dzero = 0.0f64;
            lowesf(
                xs,
                ys,
                robust.as_slice()?.as_ptr(),
                &mut ws,
                m,
                xe,
                &mut dzero,
                0,
                fit.as_mut_ptr(),
            );
        }
    }
    Ok((fit.into_pyarray(py), l.into_pyarray(py), take_warnings()))
}

/// `loess_ifit`: the interpolated surface of a stored k-d tree at `m`
/// points.
#[pyfunction]
pub fn loess_ifit<'py>(
    py: Python<'py>,
    parameter: PyReadonlyArray1<'py, i32>,
    a: PyReadonlyArray1<'py, i32>,
    xi: PyReadonlyArray1<'py, f64>,
    vert: PyReadonlyArray1<'py, f64>,
    vval: PyReadonlyArray1<'py, f64>,
    m: i32,
    x_evaluate: PyReadonlyArray1<'py, f64>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Vec<String>)> {
    let _ = take_warnings();
    let mut ws = unsafe {
        grow(
            parameter.as_slice()?,
            a.as_slice()?,
            xi.as_slice()?,
            vert.as_slice()?,
            vval.as_slice()?,
        )
    };
    let mut fit = vec![0.0f64; m as usize];
    unsafe {
        lowese(
            &mut ws,
            m,
            x_evaluate.as_slice()?.as_ptr(),
            fit.as_mut_ptr(),
        )
    };
    Ok((fit.into_pyarray(py), take_warnings()))
}

/// `loess_ise`: the operator `L` of the interpolated fit at `m` points.
#[pyfunction]
pub fn loess_ise<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray1<'py, f64>,
    x_evaluate: PyReadonlyArray1<'py, f64>,
    weights: PyReadonlyArray1<'py, f64>,
    span: f64,
    degree: i32,
    nonparametric: i32,
    drop_square: PyReadonlyArray1<'py, i32>,
    sum_drop_sqr: i32,
    cell: f64,
    d: i32,
    n: i32,
    m: i32,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Vec<String>)> {
    let _ = take_warnings();
    let mut ws = Workspace::new(
        d,
        n,
        span,
        degree,
        nonparametric,
        drop_square.as_slice()?,
        sum_drop_sqr,
        true,
    )
    .map_err(value_error)?;
    let mut dzero = 0.0f64;
    let mut l = vec![0.0f64; n as usize * m as usize];
    unsafe {
        *ws.v().add(1) = cell;
        lowesb(
            x.as_slice()?.as_ptr(),
            y.as_slice()?.as_ptr(),
            weights.as_slice()?.as_ptr(),
            &mut dzero,
            false,
            &mut ws,
        );
        lowesl(&mut ws, m, x_evaluate.as_slice()?.as_ptr(), l.as_mut_ptr());
    }
    Ok((l.into_pyarray(py), take_warnings()))
}

/// `lowesw` on the residuals.
#[pyfunction(name = "loess_lowesw")]
pub fn py_lowesw<'py>(
    py: Python<'py>,
    res: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(lowesw(res.as_slice()?).into_pyarray(py))
}

/// `lowesp`: the pseudovalues of a robust fit.
#[pyfunction(name = "loess_lowesp")]
pub fn py_lowesp<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    yhat: PyReadonlyArray1<'py, f64>,
    pwgts: PyReadonlyArray1<'py, f64>,
    rwgts: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(lowesp(
        y.as_slice()?,
        yhat.as_slice()?,
        pwgts.as_slice()?,
        rwgts.as_slice()?,
    )
    .into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(loess_raw, m)?)?;
    m.add_function(wrap_pyfunction!(loess_dfit, m)?)?;
    m.add_function(wrap_pyfunction!(loess_dfitse, m)?)?;
    m.add_function(wrap_pyfunction!(loess_ifit, m)?)?;
    m.add_function(wrap_pyfunction!(loess_ise, m)?)?;
    m.add_function(wrap_pyfunction!(py_lowesw, m)?)?;
    m.add_function(wrap_pyfunction!(py_lowesp, m)?)?;
    Ok(())
}
