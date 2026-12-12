//! Powell's BOBYQA as NLopt 2.10.1 ships it (`src/algs/bobyqa/bobyqa.c`, the
//! f2c translation of Powell's Fortran with Steven G. Johnson's changes) and as
//! minqa 1.2.8 ships it (`src/*.f`). The arithmetic of the two is the same;
//! [`Stop::nlopt`] selects NLopt's stopping tests, its exit on an infinite ZMAT
//! product, its snap of XNEW onto a bound in `altmov_`, and its unconditional
//! final X, against minqa's MAXFUN count and IERR codes.
//!
//! Every routine keeps the C's one-based indexing through [`v!`] and [`m!`] and
//! its operation order. NLopt builds with `-ffp-contract=off` and its
//! `MIN2`/`MAX2` are C conditionals. R's arm64 build of minqa (gfortran, `-O2`)
//! contracts multiply-adds, and compiles `DMIN1`/`DMAX1` to `fminnm`/`fmaxnm`:
//! each statement its GIMPLE computes as `.FMA`/`.FMS`/`.FNMA`/`.FNMS` is
//! written with [`fma`] and each `DMIN1`/`DMAX1` with [`min2`]/[`max2`], both
//! taking that build's arithmetic when [`Stop::r_arm64`]. `bobyqb_`'s scratch
//! array `W` is shared by `trsbox_`, `altmov_`, `rescue_` and `update_` at the
//! C's offsets.

/// `a(i)` of a one-based vector held in a zero-based slice.
macro_rules! v {
    ($a:expr, $i:expr) => {
        $a[$i - 1]
    };
}

/// `a(i, j)` of a column-major matrix with leading dimension `ld`.
macro_rules! m {
    ($a:expr, $i:expr, $j:expr, $ld:expr) => {
        $a[$i - 1 + ($j - 1) * $ld]
    };
}

/// `MIN2` of `bobyqa.c` (the first argument on ties, the second if either is
/// NaN), or with `rb` the `fminnm` of minqa's arm64 build: a NaN loses to a
/// number, and -0 < +0.
#[inline(always)]
fn min2(rb: bool, a: f64, b: f64) -> f64 {
    if !rb {
        return if a <= b { a } else { b };
    }
    if a.is_nan() {
        b
    } else if b.is_nan() || a < b || (a == b && a.is_sign_negative()) {
        a
    } else {
        b
    }
}

/// `MAX2` of `bobyqa.c`, or with `rb` the `fmaxnm` of minqa's arm64 build.
#[inline(always)]
fn max2(rb: bool, a: f64, b: f64) -> f64 {
    if !rb {
        return if a >= b { a } else { b };
    }
    if a.is_nan() {
        b
    } else if b.is_nan() || a > b || (a == b && a.is_sign_positive()) {
        a
    } else {
        b
    }
}

/// `a*b + c`, rounded once when `rb` (a statement gfortran contracts in
/// minqa's arm64 build) and twice otherwise. Its `.FMS`, `.FNMA` and `.FNMS`
/// are this with `c` or `a` negated, which is exact either way.
#[inline(always)]
fn fma(rb: bool, a: f64, b: f64, c: f64) -> f64 {
    if rb {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

pub const NLOPT_ROUNDOFF_LIMITED: i32 = -4;
pub const NLOPT_SUCCESS: i32 = 1;
pub const NLOPT_MINF_MAX_REACHED: i32 = 2;
pub const NLOPT_FTOL_REACHED: i32 = 3;
pub const NLOPT_XTOL_REACHED: i32 = 4;
pub const NLOPT_MAXEVAL_REACHED: i32 = 5;
pub const NLOPT_MAXTIME_REACHED: i32 = 6;

/// The stopping rules `bobyqb` consults.
pub struct Stop {
    /// NLopt's `bobyqb_` when true; minqa's `bobyqb.f` when false.
    pub nlopt: bool,
    /// minqa's MAXFUN.
    pub maxfun: usize,
    /// NLopt's `ftol_rel`, `ftol_abs`, `maxeval` (no limit when `<= 0`) and
    /// `minf_max` (the `stopval`).
    pub ftol_rel: f64,
    pub ftol_abs: f64,
    pub maxeval: i64,
    pub minf_max: f64,
    /// NLopt's `maxtime` in seconds (no limit when `<= 0`), timed from `start`.
    pub maxtime: f64,
    pub start: std::time::Instant,
}

impl Stop {
    /// Whether the arithmetic is R's arm64 build of minqa, which contracts
    /// multiply-adds and compiles `DMIN1`/`DMAX1` to `fminnm`/`fmaxnm`.
    /// NLopt's build (`-ffp-contract=off`) and the x86-64 builds (no FMA in
    /// the baseline ISA) do not contract.
    fn r_arm64(&self) -> bool {
        !self.nlopt && cfg!(target_arch = "aarch64")
    }

    /// `nlopt_stop_evals` (stop.c).
    fn evals(&self, nevals: usize) -> bool {
        self.maxeval > 0 && nevals as i64 >= self.maxeval
    }

    /// `nlopt_stop_time` (stop.c).
    fn time(&self) -> bool {
        self.maxtime > 0.0 && self.start.elapsed().as_secs_f64() >= self.maxtime
    }

    /// `nlopt_stop_ftol` (stop.c): `relstop(oldf, f, ftol_rel, ftol_abs)`.
    fn ftol(&self, f: f64, oldf: f64) -> bool {
        relstop(oldf, f, self.ftol_rel, self.ftol_abs)
    }
}

/// `relstop` of NLopt's stop.c; `nlopt_isinf` is `fabs(x) >= HUGE_VAL * 0.99`,
/// which is `isinf`.
fn relstop(vold: f64, vnew: f64, reltol: f64, abstol: f64) -> bool {
    if vold.is_infinite() {
        return false;
    }
    (vnew - vold).abs() < abstol
        || (vnew - vold).abs() < reltol * (vnew.abs() + vold.abs()) * 0.5
        || (reltol > 0.0 && vnew == vold)
}

/// `update_`: the BMAT and ZMAT update when XPT(KNEW) is replaced.
#[allow(clippy::too_many_arguments)]
fn update(
    n: usize,
    npt: usize,
    bmat: &mut [f64],
    zmat: &mut [f64],
    ndim: usize,
    vlag: &mut [f64],
    beta: f64,
    denom: f64,
    knew: usize,
    w: &mut [f64],
    rb: bool,
) {
    let zd = npt;
    let bd = ndim;
    let one = 1.0;
    let zero = 0.0;
    let nptm = npt - n - 1;
    let mut ztest = zero;
    for k in 1..=npt {
        for j in 1..=nptm {
            ztest = max2(rb, ztest, m!(zmat, k, j, zd).abs());
        }
    }
    ztest *= 1e-20;
    for j in 2..=nptm {
        if m!(zmat, knew, j, zd).abs() > ztest {
            let d1 = m!(zmat, knew, 1, zd);
            let d2 = m!(zmat, knew, j, zd);
            let temp = fma(rb, d1, d1, d2 * d2).sqrt();
            let tempa = m!(zmat, knew, 1, zd) / temp;
            let tempb = m!(zmat, knew, j, zd) / temp;
            for i in 1..=npt {
                let temp = fma(rb, tempa, m!(zmat, i, 1, zd), tempb * m!(zmat, i, j, zd));
                m!(zmat, i, j, zd) =
                    fma(rb, tempa, m!(zmat, i, j, zd), -(tempb * m!(zmat, i, 1, zd)));
                m!(zmat, i, 1, zd) = temp;
            }
        }
        m!(zmat, knew, j, zd) = zero;
    }
    for i in 1..=npt {
        v!(w, i) = m!(zmat, knew, 1, zd) * m!(zmat, i, 1, zd);
    }
    let alpha = v!(w, knew);
    let tau = v!(vlag, knew);
    v!(vlag, knew) -= one;
    let temp = denom.sqrt();
    let tempb = m!(zmat, knew, 1, zd) / temp;
    let tempa = tau / temp;
    for i in 1..=npt {
        m!(zmat, i, 1, zd) = fma(rb, tempa, m!(zmat, i, 1, zd), -(tempb * v!(vlag, i)));
    }
    for j in 1..=n {
        let jp = npt + j;
        v!(w, jp) = m!(bmat, knew, j, bd);
        let tempa = fma(rb, alpha, v!(vlag, jp), -(tau * v!(w, jp))) / denom;
        let tempb = fma(rb, -beta, v!(w, jp), -(tau * v!(vlag, jp))) / denom;
        for i in 1..=jp {
            m!(bmat, i, j, bd) = fma(
                rb,
                tempb,
                v!(w, i),
                fma(rb, tempa, v!(vlag, i), m!(bmat, i, j, bd)),
            );
            if i > npt {
                m!(bmat, jp, i - npt, bd) = m!(bmat, i, j, bd);
            }
        }
    }
}

/// `altmov_`: XNEW on a line from XOPT through another interpolation point,
/// and the Cauchy step XALT. Returns `(alpha, cauchy)`. `nlopt` keeps the snap
/// of XNEW onto the bound the chosen line search ended on, which minqa's
/// `altmov.f` disables by zeroing IBDSAV. `xbase_n` is XBASE(N), the element
/// before XPT in `bobyqa()`'s workspace (see the use below). `rb` fuses
/// minqa's contracted statements ([`Stop::fused`]).
#[allow(clippy::too_many_arguments)]
fn altmov(
    n: usize,
    npt: usize,
    xpt: &[f64],
    xopt: &[f64],
    bmat: &[f64],
    zmat: &[f64],
    ndim: usize,
    sl: &[f64],
    su: &[f64],
    kopt: usize,
    knew: usize,
    adelt: f64,
    xnew: &mut [f64],
    xalt: &mut [f64],
    glag: &mut [f64],
    hcol: &mut [f64],
    w: &mut [f64],
    nlopt: bool,
    xbase_n: f64,
    rb: bool,
) -> (f64, f64) {
    let xd = npt;
    let zd = npt;
    let bd = ndim;
    let half = 0.5;
    let one = 1.0;
    let zero = 0.0;
    let const_ = one + 2f64.sqrt();
    for k in 1..=npt {
        v!(hcol, k) = zero;
    }
    for j in 1..=(npt - n - 1) {
        let temp = m!(zmat, knew, j, zd);
        for k in 1..=npt {
            v!(hcol, k) = fma(rb, temp, m!(zmat, k, j, zd), v!(hcol, k));
        }
    }
    let alpha = v!(hcol, knew);
    let ha = half * alpha;
    for i in 1..=n {
        v!(glag, i) = m!(bmat, knew, i, bd);
    }
    for k in 1..=npt {
        let mut temp = zero;
        for j in 1..=n {
            temp = fma(rb, m!(xpt, k, j, xd), v!(xopt, j), temp);
        }
        temp = v!(hcol, k) * temp;
        for i in 1..=n {
            v!(glag, i) = fma(rb, temp, m!(xpt, k, i, xd), v!(glag, i));
        }
    }
    let mut presav = zero;
    let mut ksav = 0usize;
    let mut stpsav = 0.0;
    let mut ibdsav: isize = 0;
    let mut step = 0.0;
    for k in 1..=npt {
        if k == kopt {
            continue;
        }
        let mut dderiv = zero;
        let mut distsq = zero;
        for i in 1..=n {
            let temp = m!(xpt, k, i, xd) - v!(xopt, i);
            dderiv = fma(rb, v!(glag, i), temp, dderiv);
            distsq = fma(rb, temp, temp, distsq);
        }
        let mut subd = adelt / distsq.sqrt();
        let mut slbd = -subd;
        let mut ilbd: isize = 0;
        let mut iubd: isize = 0;
        let sumin = min2(rb, one, subd);
        for i in 1..=n {
            let temp = m!(xpt, k, i, xd) - v!(xopt, i);
            if temp > zero {
                if slbd * temp < v!(sl, i) - v!(xopt, i) {
                    slbd = (v!(sl, i) - v!(xopt, i)) / temp;
                    ilbd = -(i as isize);
                }
                if subd * temp > v!(su, i) - v!(xopt, i) {
                    subd = max2(rb, sumin, (v!(su, i) - v!(xopt, i)) / temp);
                    iubd = i as isize;
                }
            } else if temp < zero {
                if slbd * temp > v!(su, i) - v!(xopt, i) {
                    slbd = (v!(su, i) - v!(xopt, i)) / temp;
                    ilbd = i as isize;
                }
                if subd * temp < v!(sl, i) - v!(xopt, i) {
                    subd = max2(rb, sumin, (v!(sl, i) - v!(xopt, i)) / temp);
                    iubd = -(i as isize);
                }
            }
        }
        let mut isbd: isize;
        let mut vlag: f64;
        if k == knew {
            let diff = dderiv - one;
            step = slbd;
            vlag = slbd * (dderiv - slbd * diff);
            isbd = ilbd;
            let temp = subd * (dderiv - subd * diff);
            if temp.abs() > vlag.abs() {
                step = subd;
                vlag = temp;
                isbd = iubd;
            }
            let tempd = half * dderiv;
            let tempa = tempd - diff * slbd;
            let tempb = tempd - diff * subd;
            if tempa * tempb < zero {
                let temp = tempd * tempd / diff;
                if temp.abs() > vlag.abs() {
                    step = tempd / diff;
                    vlag = temp;
                    isbd = 0;
                }
            }
        } else {
            step = slbd;
            vlag = slbd * (one - slbd);
            isbd = ilbd;
            let temp = subd * (one - subd);
            if temp.abs() > vlag.abs() {
                step = subd;
                vlag = temp;
                isbd = iubd;
            }
            if subd > half && vlag.abs() < 0.25 {
                step = half;
                vlag = 0.25;
                isbd = 0;
            }
            vlag *= dderiv;
        }
        let temp = step * (one - step) * distsq;
        let vlagsq = vlag * vlag;
        let predsq = vlagsq * fma(rb, ha * temp, temp, vlagsq);
        if predsq > presav {
            presav = predsq;
            ksav = k;
            stpsav = step;
            ibdsav = isbd;
        }
    }
    for i in 1..=n {
        // KSAV stays 0 when no line gives PREDSQ > 0, and the C then reads
        // XPT(0, I): the element before column I of XPT in bobyqa()'s
        // workspace, which is XBASE(N) for I = 1 and XPT(NPT, I-1) after.
        let xk = if ksav > 0 {
            m!(xpt, ksav, i, xd)
        } else if i == 1 {
            xbase_n
        } else {
            m!(xpt, npt, i - 1, xd)
        };
        let temp = fma(rb, stpsav, xk - v!(xopt, i), v!(xopt, i));
        v!(xnew, i) = max2(rb, v!(sl, i), min2(rb, v!(su, i), temp));
    }
    if !nlopt {
        ibdsav = 0;
    }
    if ibdsav < 0 {
        let i = (-ibdsav) as usize;
        v!(xnew, i) = v!(sl, i);
    }
    if ibdsav > 0 {
        let i = ibdsav as usize;
        v!(xnew, i) = v!(su, i);
    }
    let bigstp = adelt + adelt;
    let mut iflag = 0;
    let mut csave = 0.0;
    let mut cauchy;
    loop {
        // label 100
        let mut wfixsq = zero;
        let mut ggfree = zero;
        for i in 1..=n {
            v!(w, i) = zero;
            let tempa = min2(rb, v!(xopt, i) - v!(sl, i), v!(glag, i));
            let tempb = max2(rb, v!(xopt, i) - v!(su, i), v!(glag, i));
            if tempa > zero || tempb < zero {
                v!(w, i) = bigstp;
                let d1 = v!(glag, i);
                ggfree = fma(rb, d1, d1, ggfree);
            }
        }
        if ggfree == zero {
            return (alpha, zero);
        }
        loop {
            // label 120
            let temp = adelt * adelt - wfixsq;
            if temp > zero {
                let wsqsav = wfixsq;
                step = (temp / ggfree).sqrt();
                ggfree = zero;
                for i in 1..=n {
                    if v!(w, i) == bigstp {
                        let temp = fma(rb, -step, v!(glag, i), v!(xopt, i));
                        if temp <= v!(sl, i) {
                            v!(w, i) = v!(sl, i) - v!(xopt, i);
                            let d1 = v!(w, i);
                            wfixsq = fma(rb, d1, d1, wfixsq);
                        } else if temp >= v!(su, i) {
                            v!(w, i) = v!(su, i) - v!(xopt, i);
                            let d1 = v!(w, i);
                            wfixsq = fma(rb, d1, d1, wfixsq);
                        } else {
                            let d1 = v!(glag, i);
                            ggfree = fma(rb, d1, d1, ggfree);
                        }
                    }
                }
                if wfixsq > wsqsav && ggfree > zero {
                    continue;
                }
            }
            break;
        }
        let mut gw = zero;
        for i in 1..=n {
            if v!(w, i) == bigstp {
                v!(w, i) = -step * v!(glag, i);
                v!(xalt, i) = max2(rb, v!(sl, i), min2(rb, v!(su, i), v!(xopt, i) + v!(w, i)));
            } else if v!(w, i) == zero {
                v!(xalt, i) = v!(xopt, i);
            } else if v!(glag, i) > zero {
                v!(xalt, i) = v!(sl, i);
            } else {
                v!(xalt, i) = v!(su, i);
            }
            gw = fma(rb, v!(glag, i), v!(w, i), gw);
        }
        let mut curv = zero;
        for k in 1..=npt {
            let mut temp = zero;
            for j in 1..=n {
                temp = fma(rb, m!(xpt, k, j, xd), v!(w, j), temp);
            }
            curv = fma(rb, v!(hcol, k) * temp, temp, curv);
        }
        if iflag == 1 {
            curv = -curv;
        }
        if curv > -gw && curv < -const_ * gw {
            let scale = -gw / curv;
            for i in 1..=n {
                let temp = fma(rb, scale, v!(w, i), v!(xopt, i));
                v!(xalt, i) = max2(rb, v!(sl, i), min2(rb, v!(su, i), temp));
            }
            let d1 = half * gw * scale;
            cauchy = d1 * d1;
        } else {
            // gfortran's PRE moves HALF*CURV into its own block on the first
            // pass's CURV <= -GW branch, out of reach of the contraction.
            let d1 = fma(rb && (iflag == 1 || curv > -gw), half, curv, gw);
            cauchy = d1 * d1;
        }
        if iflag == 0 {
            for i in 1..=n {
                v!(glag, i) = -v!(glag, i);
                v!(w, n + i) = v!(xalt, i);
            }
            csave = cauchy;
            iflag = 1;
            continue;
        }
        if csave > cauchy {
            for i in 1..=n {
                v!(xalt, i) = v!(w, n + i);
            }
            cauchy = csave;
        }
        return (alpha, cauchy);
    }
}

#[derive(Clone, Copy)]
enum T {
    L20,
    L30,
    L50,
    L90,
    L100,
    L120,
    L150,
    L190,
    L210,
}

/// `trsbox_`: the truncated conjugate gradient step in the trust region and
/// the box. Returns `(dsq, crvmin)`. `rb` fuses minqa's contracted
/// statements ([`Stop::fused`]).
#[allow(clippy::too_many_arguments)]
fn trsbox(
    n: usize,
    npt: usize,
    xpt: &[f64],
    xopt: &[f64],
    gopt: &[f64],
    hq: &[f64],
    pq: &[f64],
    sl: &[f64],
    su: &[f64],
    delta: f64,
    xnew: &mut [f64],
    d: &mut [f64],
    gnew: &mut [f64],
    xbdi: &mut [f64],
    s: &mut [f64],
    hs: &mut [f64],
    hred: &mut [f64],
    rb: bool,
) -> (f64, f64) {
    let xd = npt;
    let half = 0.5;
    let one = 1.0;
    let onemin = -1.0;
    let zero = 0.0;
    let mut iterc = 0usize;
    let mut nact = 0usize;
    for i in 1..=n {
        v!(xbdi, i) = zero;
        if v!(xopt, i) <= v!(sl, i) {
            if v!(gopt, i) >= zero {
                v!(xbdi, i) = onemin;
            }
        } else if v!(xopt, i) >= v!(su, i) && v!(gopt, i) <= zero {
            v!(xbdi, i) = one;
        }
        if v!(xbdi, i) != zero {
            nact += 1;
        }
        v!(d, i) = zero;
        v!(gnew, i) = v!(gopt, i);
    }
    let mut delsq = delta * delta;
    let mut qred = zero;
    let mut crvmin = onemin;
    let mut beta = zero;
    let mut stepsq = zero;
    let mut gredsq = 0.0;
    let mut itermax = 0usize;
    let mut iact = 0usize;
    let mut xsav = 0.0;
    let mut angbd = 0.0;
    let mut dredg = 0.0;
    let mut sredg = 0.0;
    let mut ggsav = 0.0;
    let mut dredsq = 0.0;
    let mut itcsav = 0usize;
    let mut rdprev = 0.0;
    let mut rdnext = 0.0;
    let mut angt = 0.0;
    let mut shs;
    let mut st = T::L20;
    loop {
        match st {
            T::L20 => {
                beta = zero;
                st = T::L30;
            }
            T::L30 => {
                stepsq = zero;
                for i in 1..=n {
                    if v!(xbdi, i) != zero {
                        v!(s, i) = zero;
                    } else if beta == zero {
                        v!(s, i) = -v!(gnew, i);
                    } else {
                        v!(s, i) = fma(rb, beta, v!(s, i), -v!(gnew, i));
                    }
                    let d1 = v!(s, i);
                    stepsq += d1 * d1;
                }
                if stepsq == zero {
                    st = T::L190;
                    continue;
                }
                if beta == zero {
                    gredsq = stepsq;
                    itermax = iterc + n - nact;
                }
                if gredsq * delsq <= qred * 1e-4 * qred {
                    st = T::L190;
                    continue;
                }
                st = T::L210;
            }
            T::L50 => {
                let mut resid = delsq;
                let mut ds = zero;
                shs = zero;
                for i in 1..=n {
                    if v!(xbdi, i) == zero {
                        let d1 = v!(d, i);
                        resid = fma(rb, -d1, d1, resid);
                        ds = fma(rb, v!(s, i), v!(d, i), ds);
                        shs = fma(rb, v!(s, i), v!(hs, i), shs);
                    }
                }
                if resid <= zero {
                    st = T::L90;
                    continue;
                }
                let temp = fma(rb, stepsq, resid, ds * ds).sqrt();
                let blen = if ds < zero {
                    (temp - ds) / stepsq
                } else {
                    resid / (temp + ds)
                };
                let mut stplen = blen;
                if shs > zero {
                    stplen = min2(rb, blen, gredsq / shs);
                }
                iact = 0;
                for i in 1..=n {
                    if v!(s, i) != zero {
                        let xsum = v!(xopt, i) + v!(d, i);
                        let temp = if v!(s, i) > zero {
                            (v!(su, i) - xsum) / v!(s, i)
                        } else {
                            (v!(sl, i) - xsum) / v!(s, i)
                        };
                        if temp < stplen {
                            stplen = temp;
                            iact = i;
                        }
                    }
                }
                let mut sdec = zero;
                if stplen > zero {
                    iterc += 1;
                    let temp = shs / stepsq;
                    if iact == 0 && temp > zero {
                        crvmin = min2(rb, crvmin, temp);
                        if crvmin == onemin {
                            crvmin = temp;
                        }
                    }
                    ggsav = gredsq;
                    gredsq = zero;
                    for i in 1..=n {
                        v!(gnew, i) = fma(rb, stplen, v!(hs, i), v!(gnew, i));
                        if v!(xbdi, i) == zero {
                            let d1 = v!(gnew, i);
                            gredsq = fma(rb, d1, d1, gredsq);
                        }
                        v!(d, i) = fma(rb, stplen, v!(s, i), v!(d, i));
                    }
                    sdec = max2(rb, stplen * fma(rb, -(half * stplen), shs, ggsav), zero);
                    qred += sdec;
                }
                if iact > 0 {
                    nact += 1;
                    v!(xbdi, iact) = one;
                    if v!(s, iact) < zero {
                        v!(xbdi, iact) = onemin;
                    }
                    let d1 = v!(d, iact);
                    delsq = fma(rb, -d1, d1, delsq);
                    st = if delsq <= zero { T::L90 } else { T::L20 };
                    continue;
                }
                if stplen < blen {
                    if iterc == itermax || sdec <= qred * 0.01 {
                        st = T::L190;
                        continue;
                    }
                    beta = gredsq / ggsav;
                    st = T::L30;
                    continue;
                }
                st = T::L90;
            }
            T::L90 => {
                crvmin = zero;
                st = T::L100;
            }
            T::L100 => {
                if nact >= n - 1 {
                    st = T::L190;
                    continue;
                }
                dredsq = zero;
                dredg = zero;
                gredsq = zero;
                for i in 1..=n {
                    if v!(xbdi, i) == zero {
                        let d1 = v!(d, i);
                        dredsq = fma(rb, d1, d1, dredsq);
                        dredg = fma(rb, v!(d, i), v!(gnew, i), dredg);
                        let d1 = v!(gnew, i);
                        gredsq = fma(rb, d1, d1, gredsq);
                        v!(s, i) = v!(d, i);
                    } else {
                        v!(s, i) = zero;
                    }
                }
                itcsav = iterc;
                st = T::L210;
            }
            T::L120 => {
                iterc += 1;
                let mut temp = fma(rb, gredsq, dredsq, -(dredg * dredg));
                if temp <= qred * 1e-4 * qred {
                    st = T::L190;
                    continue;
                }
                temp = temp.sqrt();
                for i in 1..=n {
                    if v!(xbdi, i) == zero {
                        v!(s, i) = fma(rb, dredg, v!(d, i), -(dredsq * v!(gnew, i))) / temp;
                    } else {
                        v!(s, i) = zero;
                    }
                }
                sredg = -temp;
                angbd = one;
                iact = 0;
                st = T::L210;
                for i in 1..=n {
                    if v!(xbdi, i) == zero {
                        let tempa = v!(xopt, i) + v!(d, i) - v!(sl, i);
                        let tempb = v!(su, i) - v!(xopt, i) - v!(d, i);
                        if tempa <= zero {
                            nact += 1;
                            v!(xbdi, i) = onemin;
                            st = T::L100;
                            break;
                        } else if tempb <= zero {
                            nact += 1;
                            v!(xbdi, i) = one;
                            st = T::L100;
                            break;
                        }
                        let d1 = v!(d, i);
                        let d2 = v!(s, i);
                        let ssq = fma(rb, d1, d1, d2 * d2);
                        let d1 = v!(xopt, i) - v!(sl, i);
                        let temp = fma(rb, -d1, d1, ssq);
                        if temp > zero {
                            let temp = temp.sqrt() - v!(s, i);
                            if angbd * temp > tempa {
                                angbd = tempa / temp;
                                iact = i;
                                xsav = onemin;
                            }
                        }
                        let d1 = v!(su, i) - v!(xopt, i);
                        let temp = fma(rb, -d1, d1, ssq);
                        if temp > zero {
                            let temp = temp.sqrt() + v!(s, i);
                            if angbd * temp > tempb {
                                angbd = tempb / temp;
                                iact = i;
                                xsav = one;
                            }
                        }
                    }
                }
            }
            T::L150 => {
                shs = zero;
                let mut dhs = zero;
                let mut dhd = zero;
                for i in 1..=n {
                    if v!(xbdi, i) == zero {
                        shs = fma(rb, v!(s, i), v!(hs, i), shs);
                        dhs = fma(rb, v!(d, i), v!(hs, i), dhs);
                        dhd = fma(rb, v!(d, i), v!(hred, i), dhd);
                    }
                }
                let mut redmax = zero;
                let mut isav = 0usize;
                let mut redsav = zero;
                let iu = fma(rb, angbd, 17.0, 3.1) as usize;
                for i in 1..=iu {
                    angt = angbd * i as f64 / iu as f64;
                    let sth = (angt + angt) / (one + angt * angt);
                    let temp = fma(rb, angt, fma(rb, angt, dhd, -dhs) - dhs, shs);
                    let rednew = sth * fma(rb, -(half * sth), temp, fma(rb, angt, dredg, -sredg));
                    if rednew > redmax {
                        redmax = rednew;
                        isav = i;
                        rdprev = redsav;
                    } else if i == isav + 1 {
                        rdnext = rednew;
                    }
                    redsav = rednew;
                }
                if isav == 0 {
                    st = T::L190;
                    continue;
                }
                if isav < iu {
                    // gfortran writes REDMAX+REDMAX as REDMAX*2 and fuses it.
                    let temp = (rdnext - rdprev) / (fma(rb, redmax, 2.0, -rdprev) - rdnext);
                    angt = angbd * fma(rb, half, temp, isav as f64) / iu as f64;
                }
                let cth = (one - angt * angt) / (one + angt * angt);
                let sth = (angt + angt) / (one + angt * angt);
                let temp = fma(rb, angt, fma(rb, angt, dhd, -dhs) - dhs, shs);
                let sdec = sth * fma(rb, -(half * sth), temp, fma(rb, angt, dredg, -sredg));
                if sdec <= zero {
                    st = T::L190;
                    continue;
                }
                dredg = zero;
                gredsq = zero;
                for i in 1..=n {
                    // STH*HS(I) is rounded: gfortran shares it with HRED's line.
                    let sths = sth * v!(hs, i);
                    v!(gnew, i) = fma(rb, cth - one, v!(hred, i), v!(gnew, i)) + sths;
                    if v!(xbdi, i) == zero {
                        v!(d, i) = fma(rb, cth, v!(d, i), sth * v!(s, i));
                        dredg = fma(rb, v!(d, i), v!(gnew, i), dredg);
                        let d1 = v!(gnew, i);
                        gredsq = fma(rb, d1, d1, gredsq);
                    }
                    v!(hred, i) = fma(rb, cth, v!(hred, i), sths);
                }
                qred += sdec;
                if iact > 0 && isav == iu {
                    nact += 1;
                    v!(xbdi, iact) = xsav;
                    st = T::L100;
                    continue;
                }
                st = if sdec > qred * 0.01 { T::L120 } else { T::L190 };
            }
            T::L190 => {
                let mut dsq = zero;
                for i in 1..=n {
                    v!(xnew, i) = max2(rb, min2(rb, v!(xopt, i) + v!(d, i), v!(su, i)), v!(sl, i));
                    if v!(xbdi, i) == onemin {
                        v!(xnew, i) = v!(sl, i);
                    }
                    if v!(xbdi, i) == one {
                        v!(xnew, i) = v!(su, i);
                    }
                    v!(d, i) = v!(xnew, i) - v!(xopt, i);
                    let d1 = v!(d, i);
                    dsq = fma(rb, d1, d1, dsq);
                }
                return (dsq, crvmin);
            }
            T::L210 => {
                let mut ih = 0usize;
                for j in 1..=n {
                    v!(hs, j) = zero;
                    for i in 1..=j {
                        ih += 1;
                        if i < j {
                            v!(hs, j) = fma(rb, v!(hq, ih), v!(s, i), v!(hs, j));
                        }
                        v!(hs, i) = fma(rb, v!(hq, ih), v!(s, j), v!(hs, i));
                    }
                }
                for k in 1..=npt {
                    if v!(pq, k) != zero {
                        let mut temp = zero;
                        for j in 1..=n {
                            temp = fma(rb, m!(xpt, k, j, xd), v!(s, j), temp);
                        }
                        temp *= v!(pq, k);
                        for i in 1..=n {
                            v!(hs, i) = fma(rb, temp, m!(xpt, k, i, xd), v!(hs, i));
                        }
                    }
                }
                if crvmin != zero {
                    st = T::L50;
                    continue;
                }
                if iterc > itcsav {
                    st = T::L150;
                    continue;
                }
                for i in 1..=n {
                    v!(hred, i) = v!(hs, i);
                }
                st = T::L120;
            }
        }
    }
}

/// `prelim_`: the first NPT points and the initial quadratic model.
#[allow(clippy::too_many_arguments)]
fn prelim<E, F: FnMut(&[f64]) -> Result<f64, E>>(
    n: usize,
    npt: usize,
    x: &mut [f64],
    xl: &[f64],
    xu: &[f64],
    rhobeg: f64,
    stop: &Stop,
    nevals: &mut usize,
    calfun: &mut F,
    xbase: &mut [f64],
    xpt: &mut [f64],
    fval: &mut [f64],
    gopt: &mut [f64],
    hq: &mut [f64],
    pq: &mut [f64],
    bmat: &mut [f64],
    zmat: &mut [f64],
    ndim: usize,
    sl: &[f64],
    su: &[f64],
    kopt: &mut usize,
) -> Result<i32, E> {
    let rb = stop.r_arm64();
    let xd = npt;
    let zd = npt;
    let bd = ndim;
    let half = 0.5;
    let one = 1.0;
    let two = 2.0;
    let zero = 0.0;
    let rhosq = rhobeg * rhobeg;
    let recip = one / rhosq;
    let np = n + 1;
    for j in 1..=n {
        v!(xbase, j) = v!(x, j);
        for k in 1..=npt {
            m!(xpt, k, j, xd) = zero;
        }
        for i in 1..=ndim {
            m!(bmat, i, j, bd) = zero;
        }
    }
    for ih in 1..=(n * np / 2) {
        v!(hq, ih) = zero;
    }
    for k in 1..=npt {
        v!(pq, k) = zero;
        for j in 1..=(npt - np) {
            m!(zmat, k, j, zd) = zero;
        }
    }
    let mut nf = 0usize;
    let mut fbeg = 0.0;
    let mut stepa = 0.0;
    let mut stepb = 0.0;
    let mut ipt = 0usize;
    let mut jpt = 0usize;
    loop {
        // label 50
        let nfm = nf;
        nf += 1;
        if nfm <= 2 * n {
            if nfm >= 1 && nfm <= n {
                stepa = rhobeg;
                if v!(su, nfm) == zero {
                    stepa = -stepa;
                }
                m!(xpt, nf, nfm, xd) = stepa;
            } else if nfm > n {
                let nfx = nfm - n;
                stepa = m!(xpt, nf - n, nfx, xd);
                stepb = -rhobeg;
                if v!(sl, nfx) == zero {
                    stepb = min2(rb, two * rhobeg, v!(su, nfx));
                }
                if v!(su, nfx) == zero {
                    stepb = max2(rb, -two * rhobeg, v!(sl, nfx));
                }
                m!(xpt, nf, nfx, xd) = stepb;
            }
        } else {
            let mut itemp = (nfm - np) / n;
            jpt = nfm - itemp * n - n;
            ipt = jpt + itemp;
            if ipt > n {
                itemp = jpt;
                jpt = ipt - n;
                ipt = itemp;
            }
            m!(xpt, nf, ipt, xd) = m!(xpt, ipt + 1, ipt, xd);
            m!(xpt, nf, jpt, xd) = m!(xpt, jpt + 1, jpt, xd);
        }
        for j in 1..=n {
            v!(x, j) = min2(
                rb,
                max2(rb, v!(xl, j), v!(xbase, j) + m!(xpt, nf, j, xd)),
                v!(xu, j),
            );
            if m!(xpt, nf, j, xd) == v!(sl, j) {
                v!(x, j) = v!(xl, j);
            }
            if m!(xpt, nf, j, xd) == v!(su, j) {
                v!(x, j) = v!(xu, j);
            }
        }
        *nevals += 1;
        let f = calfun(&x[..n])?;
        v!(fval, nf) = f;
        if nf == 1 {
            fbeg = f;
            *kopt = 1;
        } else if f < v!(fval, *kopt) {
            *kopt = nf;
        }
        if nf <= 2 * n + 1 {
            if nf >= 2 && nf <= n + 1 {
                v!(gopt, nfm) = (f - fbeg) / stepa;
                if npt < nf + n {
                    m!(bmat, 1, nfm, bd) = -one / stepa;
                    m!(bmat, nf, nfm, bd) = one / stepa;
                    m!(bmat, npt + nfm, nfm, bd) = -half * rhosq;
                }
            } else if nf >= n + 2 {
                let nfx = nfm - n;
                let ih = nfx * (nfx + 1) / 2;
                let temp = (f - fbeg) / stepb;
                let diff = stepb - stepa;
                v!(hq, ih) = two * (temp - v!(gopt, nfx)) / diff;
                v!(gopt, nfx) = fma(rb, v!(gopt, nfx), stepb, -(temp * stepa)) / diff;
                if stepa * stepb < zero && f < v!(fval, nf - n) {
                    v!(fval, nf) = v!(fval, nf - n);
                    v!(fval, nf - n) = f;
                    if *kopt == nf {
                        *kopt = nf - n;
                    }
                    m!(xpt, nf - n, nfx, xd) = stepb;
                    m!(xpt, nf, nfx, xd) = stepa;
                }
                m!(bmat, 1, nfx, bd) = -(stepa + stepb) / (stepa * stepb);
                m!(bmat, nf, nfx, bd) = -half / m!(xpt, nf - n, nfx, xd);
                m!(bmat, nf - n, nfx, bd) = -m!(bmat, 1, nfx, bd) - m!(bmat, nf, nfx, bd);
                m!(zmat, 1, nfx, zd) = two.sqrt() / (stepa * stepb);
                m!(zmat, nf, nfx, zd) = half.sqrt() / rhosq;
                m!(zmat, nf - n, nfx, zd) = -m!(zmat, 1, nfx, zd) - m!(zmat, nf, nfx, zd);
            }
        } else {
            let nfx = nfm - n;
            let ih = ipt * (ipt - 1) / 2 + jpt;
            m!(zmat, 1, nfx, zd) = recip;
            m!(zmat, nf, nfx, zd) = recip;
            m!(zmat, ipt + 1, nfx, zd) = -recip;
            m!(zmat, jpt + 1, nfx, zd) = -recip;
            let temp = m!(xpt, nf, ipt, xd) * m!(xpt, nf, jpt, xd);
            v!(hq, ih) = (fbeg - v!(fval, ipt + 1) - v!(fval, jpt + 1) + f) / temp;
        }
        if stop.nlopt {
            if f < stop.minf_max {
                return Ok(NLOPT_MINF_MAX_REACHED);
            }
            if stop.evals(*nevals) {
                return Ok(NLOPT_MAXEVAL_REACHED);
            }
            if stop.time() {
                return Ok(NLOPT_MAXTIME_REACHED);
            }
            if nf < npt {
                continue;
            }
        } else if nf < npt && nf < stop.maxfun {
            continue;
        }
        return Ok(NLOPT_SUCCESS);
    }
}

/// `rescue_`: rebuilds the interpolation set and its BMAT, ZMAT and model
/// when the denominators of the updating formula have lost their accuracy.
/// minqa's MAXFUN exit (its `NF = -1`) is returned as MAXEVAL_REACHED.
#[allow(clippy::too_many_arguments)]
fn rescue<E, F: FnMut(&[f64]) -> Result<f64, E>>(
    n: usize,
    npt: usize,
    xl: &[f64],
    xu: &[f64],
    stop: &Stop,
    nevals: &mut usize,
    calfun: &mut F,
    xbase: &mut [f64],
    xpt: &mut [f64],
    fval: &mut [f64],
    xopt: &mut [f64],
    gopt: &mut [f64],
    hq: &mut [f64],
    pq: &mut [f64],
    bmat: &mut [f64],
    zmat: &mut [f64],
    ndim: usize,
    sl: &mut [f64],
    su: &mut [f64],
    delta: f64,
    kopt: &mut usize,
    vlag: &mut [f64],
    ptsaux: &mut [f64],
    ptsid: &mut [f64],
    w: &mut [f64],
) -> Result<i32, E> {
    let xd = npt;
    let zd = npt;
    let bd = ndim;
    let half = 0.5;
    let one = 1.0;
    let zero = 0.0;
    let np = n + 1;
    let sfrac = half / np as f64;
    let nptm = npt - np;
    let rb = stop.r_arm64();
    let mut sumpq = zero;
    let mut winc = zero;
    for k in 1..=npt {
        let mut distsq = zero;
        for j in 1..=n {
            m!(xpt, k, j, xd) -= v!(xopt, j);
            let d1 = m!(xpt, k, j, xd);
            distsq = fma(rb, d1, d1, distsq);
        }
        sumpq += v!(pq, k);
        v!(w, ndim + k) = distsq;
        winc = max2(rb, winc, distsq);
        for j in 1..=nptm {
            m!(zmat, k, j, zd) = zero;
        }
    }
    let mut ih = 0usize;
    for j in 1..=n {
        v!(w, j) = half * sumpq * v!(xopt, j);
        for k in 1..=npt {
            v!(w, j) = fma(rb, v!(pq, k), m!(xpt, k, j, xd), v!(w, j));
        }
        for i in 1..=j {
            ih += 1;
            v!(hq, ih) = fma(
                rb,
                v!(w, j),
                v!(xopt, i),
                fma(rb, v!(w, i), v!(xopt, j), v!(hq, ih)),
            );
        }
    }
    for j in 1..=n {
        v!(xbase, j) += v!(xopt, j);
        v!(sl, j) -= v!(xopt, j);
        v!(su, j) -= v!(xopt, j);
        v!(xopt, j) = zero;
        m!(ptsaux, 1, j, 2) = min2(rb, delta, v!(su, j));
        m!(ptsaux, 2, j, 2) = max2(rb, -delta, v!(sl, j));
        if m!(ptsaux, 1, j, 2) + m!(ptsaux, 2, j, 2) < zero {
            let temp = m!(ptsaux, 1, j, 2);
            m!(ptsaux, 1, j, 2) = m!(ptsaux, 2, j, 2);
            m!(ptsaux, 2, j, 2) = temp;
        }
        if m!(ptsaux, 2, j, 2).abs() < half * m!(ptsaux, 1, j, 2).abs() {
            m!(ptsaux, 2, j, 2) = half * m!(ptsaux, 1, j, 2);
        }
        for i in 1..=ndim {
            m!(bmat, i, j, bd) = zero;
        }
    }
    let fbase = v!(fval, *kopt);
    v!(ptsid, 1) = sfrac;
    for j in 1..=n {
        let jp = j + 1;
        let jpn = jp + n;
        v!(ptsid, jp) = j as f64 + sfrac;
        if jpn <= npt {
            v!(ptsid, jpn) = j as f64 / np as f64 + sfrac;
            let temp = one / (m!(ptsaux, 1, j, 2) - m!(ptsaux, 2, j, 2));
            m!(bmat, jp, j, bd) = -temp + one / m!(ptsaux, 1, j, 2);
            m!(bmat, jpn, j, bd) = temp + one / m!(ptsaux, 2, j, 2);
            m!(bmat, 1, j, bd) = -m!(bmat, jp, j, bd) - m!(bmat, jpn, j, bd);
            m!(zmat, 1, j, zd) = 2f64.sqrt() / (m!(ptsaux, 1, j, 2) * m!(ptsaux, 2, j, 2)).abs();
            m!(zmat, jp, j, zd) = m!(zmat, 1, j, zd) * m!(ptsaux, 2, j, 2) * temp;
            m!(zmat, jpn, j, zd) = -m!(zmat, 1, j, zd) * m!(ptsaux, 1, j, 2) * temp;
        } else {
            m!(bmat, 1, j, bd) = -one / m!(ptsaux, 1, j, 2);
            m!(bmat, jp, j, bd) = one / m!(ptsaux, 1, j, 2);
            let d1 = m!(ptsaux, 1, j, 2);
            m!(bmat, j + npt, j, bd) = -half * (d1 * d1);
        }
    }
    if npt >= n + np {
        for k in (2 * np)..=npt {
            let iw = (((k - np) as f64 - half) / n as f64) as usize;
            let ip = k - np - iw * n;
            let mut iq = ip + iw;
            if iq > n {
                iq -= n;
            }
            v!(ptsid, k) = ip as f64 + iq as f64 / np as f64 + sfrac;
            let temp = one / (m!(ptsaux, 1, ip, 2) * m!(ptsaux, 1, iq, 2));
            m!(zmat, 1, k - np, zd) = temp;
            m!(zmat, ip + 1, k - np, zd) = -temp;
            m!(zmat, iq + 1, k - np, zd) = -temp;
            m!(zmat, k, k - np, zd) = temp;
        }
    }
    let mut nrem = npt;
    let mut kold = 1usize;
    let mut knew = *kopt;
    let mut beta = 0.0;
    let mut denom = 0.0;
    'l80: loop {
        for j in 1..=n {
            let temp = m!(bmat, kold, j, bd);
            m!(bmat, kold, j, bd) = m!(bmat, knew, j, bd);
            m!(bmat, knew, j, bd) = temp;
        }
        for j in 1..=nptm {
            let temp = m!(zmat, kold, j, zd);
            m!(zmat, kold, j, zd) = m!(zmat, knew, j, zd);
            m!(zmat, knew, j, zd) = temp;
        }
        v!(ptsid, kold) = v!(ptsid, knew);
        v!(ptsid, knew) = zero;
        v!(w, ndim + knew) = zero;
        nrem -= 1;
        if knew != *kopt {
            let temp = v!(vlag, kold);
            v!(vlag, kold) = v!(vlag, knew);
            v!(vlag, knew) = temp;
            update(n, npt, bmat, zmat, ndim, vlag, beta, denom, knew, w, rb);
            if nrem == 0 {
                return Ok(NLOPT_SUCCESS);
            }
            for k in 1..=npt {
                v!(w, ndim + k) = v!(w, ndim + k).abs();
            }
        }
        loop {
            // label 120
            let mut dsqmin = zero;
            for k in 1..=npt {
                if v!(w, ndim + k) > zero && (dsqmin == zero || v!(w, ndim + k) < dsqmin) {
                    knew = k;
                    dsqmin = v!(w, ndim + k);
                }
            }
            if dsqmin == zero {
                break 'l80;
            }
            for j in 1..=n {
                v!(w, npt + j) = m!(xpt, knew, j, xd);
            }
            for k in 1..=npt {
                let mut sum = zero;
                if k == *kopt {
                } else if v!(ptsid, k) == zero {
                    for j in 1..=n {
                        sum = fma(rb, v!(w, npt + j), m!(xpt, k, j, xd), sum);
                    }
                } else {
                    let ip = v!(ptsid, k) as i64;
                    if ip > 0 {
                        sum = v!(w, npt + ip as usize) * m!(ptsaux, 1, ip as usize, 2);
                    }
                    let iq = fma(rb, np as f64, v!(ptsid, k), -((ip * np as i64) as f64)) as i64;
                    if iq > 0 {
                        let iw = if ip == 0 { 2 } else { 1 };
                        sum = fma(
                            rb,
                            v!(w, npt + iq as usize),
                            m!(ptsaux, iw, iq as usize, 2),
                            sum,
                        );
                    }
                }
                v!(w, k) = half * sum * sum;
            }
            for k in 1..=npt {
                let mut sum = zero;
                for j in 1..=n {
                    sum = fma(rb, m!(bmat, k, j, bd), v!(w, npt + j), sum);
                }
                v!(vlag, k) = sum;
            }
            beta = zero;
            for j in 1..=nptm {
                let mut sum = zero;
                for k in 1..=npt {
                    sum = fma(rb, m!(zmat, k, j, zd), v!(w, k), sum);
                }
                beta = fma(rb, -sum, sum, beta);
                for k in 1..=npt {
                    v!(vlag, k) = fma(rb, sum, m!(zmat, k, j, zd), v!(vlag, k));
                }
            }
            let mut bsum = zero;
            let mut distsq = zero;
            for j in 1..=n {
                let mut sum = zero;
                for k in 1..=npt {
                    sum = fma(rb, m!(bmat, k, j, bd), v!(w, k), sum);
                }
                let jp = j + npt;
                bsum += sum * v!(w, jp);
                for ip in (npt + 1)..=ndim {
                    sum = fma(rb, m!(bmat, ip, j, bd), v!(w, ip), sum);
                }
                bsum += sum * v!(w, jp);
                v!(vlag, jp) = sum;
                let d1 = m!(xpt, knew, j, xd);
                distsq = fma(rb, d1, d1, distsq);
            }
            beta = half * distsq * distsq + beta - bsum;
            v!(vlag, *kopt) += one;
            denom = zero;
            let mut vlmxsq = zero;
            for k in 1..=npt {
                if v!(ptsid, k) != zero {
                    let mut hdiag = zero;
                    for j in 1..=nptm {
                        let d1 = m!(zmat, k, j, zd);
                        hdiag = fma(rb, d1, d1, hdiag);
                    }
                    let d1 = v!(vlag, k);
                    let den = fma(rb, beta, hdiag, d1 * d1);
                    if den > denom {
                        kold = k;
                        denom = den;
                    }
                }
                let d3 = v!(vlag, k);
                vlmxsq = max2(rb, vlmxsq, d3 * d3);
            }
            if denom <= vlmxsq * 0.01 {
                v!(w, ndim + knew) = -v!(w, ndim + knew) - winc;
                continue;
            }
            continue 'l80;
        }
    }
    // label 260
    let mut xp = 0.0;
    let mut xq = 0.0;
    let mut ihp = 0i64;
    for kpt in 1..=npt {
        if v!(ptsid, kpt) == zero {
            continue;
        }
        if stop.nlopt {
            if stop.evals(*nevals) {
                return Ok(NLOPT_MAXEVAL_REACHED);
            }
            if stop.time() {
                return Ok(NLOPT_MAXTIME_REACHED);
            }
        } else if *nevals >= stop.maxfun {
            return Ok(NLOPT_MAXEVAL_REACHED);
        }
        let mut ih = 0usize;
        for j in 1..=n {
            v!(w, j) = m!(xpt, kpt, j, xd);
            m!(xpt, kpt, j, xd) = zero;
            let temp = v!(pq, kpt) * v!(w, j);
            for i in 1..=j {
                ih += 1;
                v!(hq, ih) = fma(rb, temp, v!(w, i), v!(hq, ih));
            }
        }
        v!(pq, kpt) = zero;
        let ip = v!(ptsid, kpt) as i64;
        let iq = fma(rb, np as f64, v!(ptsid, kpt), -((ip * np as i64) as f64)) as i64;
        if ip > 0 {
            xp = m!(ptsaux, 1, ip as usize, 2);
            m!(xpt, kpt, ip as usize, xd) = xp;
        }
        if iq > 0 {
            xq = m!(ptsaux, 1, iq as usize, 2);
            if ip == 0 {
                xq = m!(ptsaux, 2, iq as usize, 2);
            }
            m!(xpt, kpt, iq as usize, xd) = xq;
        }
        let mut vquad = fbase;
        if ip > 0 {
            ihp = (ip + ip * ip) / 2;
            vquad = fma(
                rb,
                xp,
                fma(rb, half * xp, v!(hq, ihp as usize), v!(gopt, ip as usize)),
                vquad,
            );
        }
        if iq > 0 {
            let ihq = (iq + iq * iq) / 2;
            vquad = fma(
                rb,
                xq,
                fma(rb, half * xq, v!(hq, ihq as usize), v!(gopt, iq as usize)),
                vquad,
            );
            if ip > 0 {
                let iw = ihp.max(ihq) - (ip - iq).abs();
                vquad = fma(rb, xp * xq, v!(hq, iw as usize), vquad);
            }
        }
        for k in 1..=npt {
            let mut temp = zero;
            if ip > 0 {
                temp = fma(rb, xp, m!(xpt, k, ip as usize, xd), temp);
            }
            if iq > 0 {
                temp = fma(rb, xq, m!(xpt, k, iq as usize, xd), temp);
            }
            vquad = fma(rb, half * v!(pq, k) * temp, temp, vquad);
        }
        for i in 1..=n {
            v!(w, i) = min2(
                rb,
                max2(rb, v!(xl, i), v!(xbase, i) + m!(xpt, kpt, i, xd)),
                v!(xu, i),
            );
            if m!(xpt, kpt, i, xd) == v!(sl, i) {
                v!(w, i) = v!(xl, i);
            }
            if m!(xpt, kpt, i, xd) == v!(su, i) {
                v!(w, i) = v!(xu, i);
            }
        }
        *nevals += 1;
        let f = calfun(&w[..n])?;
        v!(fval, kpt) = f;
        if f < v!(fval, *kopt) {
            *kopt = kpt;
        }
        if stop.nlopt {
            if f < stop.minf_max {
                return Ok(NLOPT_MINF_MAX_REACHED);
            }
            if stop.evals(*nevals) {
                return Ok(NLOPT_MAXEVAL_REACHED);
            }
            if stop.time() {
                return Ok(NLOPT_MAXTIME_REACHED);
            }
        }
        let diff = f - vquad;
        for i in 1..=n {
            v!(gopt, i) = fma(rb, diff, m!(bmat, kpt, i, bd), v!(gopt, i));
        }
        for k in 1..=npt {
            let mut sum = zero;
            for j in 1..=nptm {
                sum = fma(rb, m!(zmat, k, j, zd), m!(zmat, kpt, j, zd), sum);
            }
            let temp = diff * sum;
            if v!(ptsid, k) == zero {
                v!(pq, k) += temp;
            } else {
                let ip = v!(ptsid, k) as i64;
                let iq = fma(rb, np as f64, v!(ptsid, k), -((ip * np as i64) as f64)) as i64;
                let ihq = (iq * iq + iq) / 2;
                if ip == 0 {
                    let d1 = m!(ptsaux, 2, iq as usize, 2);
                    v!(hq, ihq as usize) = fma(rb, temp, d1 * d1, v!(hq, ihq as usize));
                } else {
                    ihp = (ip * ip + ip) / 2;
                    let d1 = m!(ptsaux, 1, ip as usize, 2);
                    v!(hq, ihp as usize) = fma(rb, temp, d1 * d1, v!(hq, ihp as usize));
                    if iq > 0 {
                        let d1 = m!(ptsaux, 1, iq as usize, 2);
                        v!(hq, ihq as usize) = fma(rb, temp, d1 * d1, v!(hq, ihq as usize));
                        let iw = ihp.max(ihq) - (iq - ip).abs();
                        v!(hq, iw as usize) = fma(
                            rb,
                            temp * m!(ptsaux, 1, ip as usize, 2),
                            m!(ptsaux, 1, iq as usize, 2),
                            v!(hq, iw as usize),
                        );
                    }
                }
            }
        }
        v!(ptsid, kpt) = zero;
    }
    Ok(NLOPT_SUCCESS)
}

#[derive(Clone, Copy)]
enum B {
    L20,
    L60,
    L90,
    L190,
    L210,
    L230,
    L360,
    L650,
    L680,
    L720,
}

/// The callback of minqa's `minqit`: the new RHO, the evaluations so far,
/// `FVAL(KOPT)` and `XBASE + XOPT`.
pub type Minqit<'a, E> = &'a mut dyn FnMut(f64, usize, f64, &[f64]) -> Result<(), E>;

/// `bobyqb_` (NLopt) or `BOBYQB` (minqa). `x`, `xl`, `xu`, `sl` and `su` are
/// `bobyqa()`'s arrays after its bound check; `x` comes back as the returned
/// point. `minqit`, when given, is called where `bobyqb.f` calls `minqit`,
/// after each reduction of RHO. Returns `(f, nevals, code)`: `code` is
/// NLopt's `nlopt_result`, or minqa's IERR (0, 320, 390 or 430).
#[allow(clippy::too_many_arguments)]
pub fn bobyqb<E, F: FnMut(&[f64]) -> Result<f64, E>>(
    calfun: &mut F,
    n: usize,
    npt: usize,
    x: &mut [f64],
    xl: &[f64],
    xu: &[f64],
    rhobeg: f64,
    rhoend: f64,
    stop: &Stop,
    sl_in: &[f64],
    su_in: &[f64],
    mut minqit: Option<Minqit<'_, E>>,
) -> Result<(f64, usize, i32), E> {
    let nlopt = stop.nlopt;
    let rb = stop.r_arm64();
    let half = 0.5;
    let one = 1.0;
    let ten = 10.0;
    let tenth = 0.1;
    let two = 2.0;
    let zero = 0.0;
    let np = n + 1;
    let nptm = npt - np;
    let nh = n * np / 2;
    let ndim = npt + n;
    let xd = npt;
    let zd = npt;
    let bd = ndim;
    let mut xbase = vec![0.0; n];
    let mut xpt = vec![0.0; npt * n];
    let mut fval = vec![0.0; npt];
    let mut xopt = vec![0.0; n];
    let mut gopt = vec![0.0; n];
    let mut hq = vec![0.0; nh];
    let mut pq = vec![0.0; npt];
    let mut bmat = vec![0.0; ndim * n];
    let mut zmat = vec![0.0; npt * nptm];
    let mut sl = sl_in.to_vec();
    let mut su = su_in.to_vec();
    let mut xnew = vec![0.0; n];
    let mut xalt = vec![0.0; n];
    let mut d = vec![0.0; n];
    let mut vlag = vec![0.0; ndim];
    // The tail of bobyqa()'s workspace after VLAG: (NPT+5)(NPT+N) +
    // 3N(N+5)/2 elements less those of the named arrays, which is 3·NDIM.
    let mut w = vec![0.0; 3 * ndim];
    let mut nevals = 0usize;
    let mut kopt = 0usize;
    let rc2 = prelim(
        n,
        npt,
        x,
        xl,
        xu,
        rhobeg,
        stop,
        &mut nevals,
        calfun,
        &mut xbase,
        &mut xpt,
        &mut fval,
        &mut gopt,
        &mut hq,
        &mut pq,
        &mut bmat,
        &mut zmat,
        ndim,
        &sl,
        &su,
        &mut kopt,
    )?;
    let mut xoptsq = zero;
    for i in 1..=n {
        v!(xopt, i) = m!(xpt, kopt, i, xd);
        let d1 = v!(xopt, i);
        xoptsq = fma(rb, d1, d1, xoptsq);
    }
    let mut fsave = v!(fval, 1);
    let mut rc = if nlopt { NLOPT_SUCCESS } else { 0 };
    let mut f = v!(fval, kopt);
    let mut st = B::L20;
    if nlopt {
        if rc2 != NLOPT_SUCCESS {
            rc = rc2;
            st = B::L720;
        }
    } else if nevals < npt {
        rc = 390;
        st = B::L720;
    }
    let mut kbase = 1usize;
    let mut rho = rhobeg;
    let mut delta = rho;
    let mut nresc = nevals;
    let mut ntrits: i64 = 0;
    let mut diffa = zero;
    let mut diffb = zero;
    let mut diffc = 0.0;
    let mut itest = 0i64;
    let mut nfsav = nevals;
    let mut knew = 0usize;
    let mut dnorm = 0.0;
    let mut dsq = 0.0;
    let mut crvmin = 0.0;
    let mut adelt = 0.0;
    let mut alpha = 0.0;
    let mut cauchy = 0.0;
    let mut beta = 0.0;
    let mut denom = 0.0;
    let mut ratio = 0.0;
    let mut vquad = 0.0;
    let mut distsq = 0.0;
    loop {
        match st {
            B::L20 => {
                if kopt != kbase {
                    let mut ih = 0usize;
                    for j in 1..=n {
                        for i in 1..=j {
                            ih += 1;
                            if i < j {
                                v!(gopt, j) = fma(rb, v!(hq, ih), v!(xopt, i), v!(gopt, j));
                            }
                            v!(gopt, i) = fma(rb, v!(hq, ih), v!(xopt, j), v!(gopt, i));
                        }
                    }
                    if nevals > npt {
                        for k in 1..=npt {
                            let mut temp = zero;
                            for j in 1..=n {
                                temp = fma(rb, m!(xpt, k, j, xd), v!(xopt, j), temp);
                            }
                            temp = v!(pq, k) * temp;
                            for i in 1..=n {
                                v!(gopt, i) = fma(rb, temp, m!(xpt, k, i, xd), v!(gopt, i));
                            }
                        }
                    }
                }
                st = B::L60;
            }
            B::L60 => {
                {
                    let (gnew, rest) = w.split_at_mut(n);
                    let (xbdi, rest) = rest.split_at_mut(n);
                    let (s, rest) = rest.split_at_mut(n);
                    let (hs, rest) = rest.split_at_mut(n);
                    let hred = &mut rest[..n];
                    (dsq, crvmin) = trsbox(
                        n, npt, &xpt, &xopt, &gopt, &hq, &pq, &sl, &su, delta, &mut xnew, &mut d,
                        gnew, xbdi, s, hs, hred, rb,
                    );
                }
                dnorm = min2(rb, delta, dsq.sqrt());
                if dnorm < half * rho {
                    ntrits = -1;
                    let d1 = ten * rho;
                    distsq = d1 * d1;
                    if nevals <= nfsav + 2 {
                        st = B::L650;
                        continue;
                    }
                    let errbig = max2(rb, max2(rb, diffa, diffb), diffc);
                    let frhosq = rho * 0.125 * rho;
                    if crvmin > zero && errbig > frhosq * crvmin {
                        st = B::L650;
                        continue;
                    }
                    let bdtol = errbig / rho;
                    st = B::L680;
                    for j in 1..=n {
                        let mut bdtest = bdtol;
                        if v!(xnew, j) == v!(sl, j) {
                            bdtest = v!(w, j);
                        }
                        if v!(xnew, j) == v!(su, j) {
                            bdtest = -v!(w, j);
                        }
                        if bdtest < bdtol {
                            let mut curv = v!(hq, (j + j * j) / 2);
                            for k in 1..=npt {
                                let d1 = m!(xpt, k, j, xd);
                                curv = fma(rb, v!(pq, k), d1 * d1, curv);
                            }
                            bdtest = fma(rb, half * curv, rho, bdtest);
                            if bdtest < bdtol {
                                st = B::L650;
                                break;
                            }
                        }
                    }
                    continue;
                }
                ntrits += 1;
                st = B::L90;
            }
            B::L90 => {
                if dsq <= xoptsq * 0.001 {
                    let fracsq = xoptsq * 0.25;
                    let mut sumpq = zero;
                    for k in 1..=npt {
                        sumpq += v!(pq, k);
                        let mut sum = -half * xoptsq;
                        for i in 1..=n {
                            sum = fma(rb, m!(xpt, k, i, xd), v!(xopt, i), sum);
                        }
                        v!(w, npt + k) = sum;
                        let temp = fma(rb, -half, sum, fracsq);
                        for i in 1..=n {
                            v!(w, i) = m!(bmat, k, i, bd);
                            v!(vlag, i) = fma(rb, sum, m!(xpt, k, i, xd), temp * v!(xopt, i));
                            let ip = npt + i;
                            for j in 1..=i {
                                m!(bmat, ip, j, bd) = fma(
                                    rb,
                                    v!(vlag, i),
                                    v!(w, j),
                                    fma(rb, v!(w, i), v!(vlag, j), m!(bmat, ip, j, bd)),
                                );
                            }
                        }
                    }
                    for jj in 1..=nptm {
                        let mut sumz = zero;
                        let mut sumw = zero;
                        for k in 1..=npt {
                            sumz += m!(zmat, k, jj, zd);
                            v!(vlag, k) = v!(w, npt + k) * m!(zmat, k, jj, zd);
                            sumw += v!(vlag, k);
                        }
                        for j in 1..=n {
                            let mut sum = fma(rb, fracsq, sumz, -(half * sumw)) * v!(xopt, j);
                            for k in 1..=npt {
                                sum = fma(rb, v!(vlag, k), m!(xpt, k, j, xd), sum);
                            }
                            v!(w, j) = sum;
                            for k in 1..=npt {
                                m!(bmat, k, j, bd) =
                                    fma(rb, sum, m!(zmat, k, jj, zd), m!(bmat, k, j, bd));
                            }
                        }
                        for i in 1..=n {
                            let ip = i + npt;
                            let temp = v!(w, i);
                            for j in 1..=i {
                                m!(bmat, ip, j, bd) = fma(rb, temp, v!(w, j), m!(bmat, ip, j, bd));
                            }
                        }
                    }
                    let mut ih = 0usize;
                    for j in 1..=n {
                        v!(w, j) = -half * sumpq * v!(xopt, j);
                        for k in 1..=npt {
                            v!(w, j) = fma(rb, v!(pq, k), m!(xpt, k, j, xd), v!(w, j));
                            m!(xpt, k, j, xd) -= v!(xopt, j);
                        }
                        for i in 1..=j {
                            ih += 1;
                            v!(hq, ih) = fma(
                                rb,
                                v!(xopt, i),
                                v!(w, j),
                                fma(rb, v!(w, i), v!(xopt, j), v!(hq, ih)),
                            );
                            m!(bmat, npt + i, j, bd) = m!(bmat, npt + j, i, bd);
                        }
                    }
                    for i in 1..=n {
                        v!(xbase, i) += v!(xopt, i);
                        v!(xnew, i) -= v!(xopt, i);
                        v!(sl, i) -= v!(xopt, i);
                        v!(su, i) -= v!(xopt, i);
                        v!(xopt, i) = zero;
                    }
                    xoptsq = zero;
                }
                st = if ntrits == 0 { B::L210 } else { B::L230 };
            }
            B::L190 => {
                nfsav = nevals;
                kbase = kopt;
                let rc2 = {
                    let (ptsaux, rest) = w.split_at_mut(2 * n);
                    let (ptsid, wr) = rest.split_at_mut(npt);
                    rescue(
                        n,
                        npt,
                        xl,
                        xu,
                        stop,
                        &mut nevals,
                        calfun,
                        &mut xbase,
                        &mut xpt,
                        &mut fval,
                        &mut xopt,
                        &mut gopt,
                        &mut hq,
                        &mut pq,
                        &mut bmat,
                        &mut zmat,
                        ndim,
                        &mut sl,
                        &mut su,
                        delta,
                        &mut kopt,
                        &mut vlag,
                        ptsaux,
                        ptsid,
                        wr,
                    )?
                };
                xoptsq = zero;
                if kopt != kbase {
                    for i in 1..=n {
                        v!(xopt, i) = m!(xpt, kopt, i, xd);
                        let d1 = v!(xopt, i);
                        xoptsq = fma(rb, d1, d1, xoptsq);
                    }
                }
                if rc2 != NLOPT_SUCCESS {
                    rc = if nlopt { rc2 } else { 390 };
                    st = B::L720;
                    continue;
                }
                nresc = nevals;
                if nfsav < nevals {
                    nfsav = nevals;
                    st = B::L20;
                    continue;
                }
                st = if ntrits > 0 { B::L60 } else { B::L210 };
            }
            B::L210 => {
                {
                    let (glag, rest) = w.split_at_mut(n);
                    let (hcol, wa) = rest.split_at_mut(npt);
                    (alpha, cauchy) = altmov(
                        n,
                        npt,
                        &xpt,
                        &xopt,
                        &bmat,
                        &zmat,
                        ndim,
                        &sl,
                        &su,
                        kopt,
                        knew,
                        adelt,
                        &mut xnew,
                        &mut xalt,
                        glag,
                        hcol,
                        wa,
                        nlopt,
                        v!(xbase, n),
                        rb,
                    );
                }
                for i in 1..=n {
                    v!(d, i) = v!(xnew, i) - v!(xopt, i);
                }
                st = B::L230;
            }
            B::L230 => {
                for k in 1..=npt {
                    let mut suma = zero;
                    let mut sumb = zero;
                    let mut sum = zero;
                    for j in 1..=n {
                        suma = fma(rb, m!(xpt, k, j, xd), v!(d, j), suma);
                        sumb = fma(rb, m!(xpt, k, j, xd), v!(xopt, j), sumb);
                        sum = fma(rb, m!(bmat, k, j, bd), v!(d, j), sum);
                    }
                    v!(w, k) = suma * fma(rb, half, suma, sumb);
                    v!(vlag, k) = sum;
                    v!(w, npt + k) = suma;
                }
                beta = zero;
                for jj in 1..=nptm {
                    let mut sum = zero;
                    for k in 1..=npt {
                        sum = fma(rb, m!(zmat, k, jj, zd), v!(w, k), sum);
                    }
                    beta = fma(rb, -sum, sum, beta);
                    for k in 1..=npt {
                        v!(vlag, k) = fma(rb, sum, m!(zmat, k, jj, zd), v!(vlag, k));
                    }
                }
                dsq = zero;
                let mut bsum = zero;
                let mut dx = zero;
                for j in 1..=n {
                    let d1 = v!(d, j);
                    dsq = fma(rb, d1, d1, dsq);
                    let mut sum = zero;
                    for k in 1..=npt {
                        sum = fma(rb, v!(w, k), m!(bmat, k, j, bd), sum);
                    }
                    bsum = fma(rb, sum, v!(d, j), bsum);
                    let jp = npt + j;
                    for i in 1..=n {
                        sum = fma(rb, m!(bmat, jp, i, bd), v!(d, i), sum);
                    }
                    v!(vlag, jp) = sum;
                    bsum = fma(rb, sum, v!(d, j), bsum);
                    dx = fma(rb, v!(d, j), v!(xopt, j), dx);
                }
                // The fused product is DSQ*(...): gfortran's PRE keeps DX*DX
                // in a separate block.
                beta = fma(rb, dsq, xoptsq + dx + dx + half * dsq, dx * dx) + beta - bsum;
                v!(vlag, kopt) += one;
                if ntrits == 0 {
                    let d1 = v!(vlag, knew);
                    denom = fma(rb, alpha, beta, d1 * d1);
                    if denom < cauchy && cauchy > zero {
                        for i in 1..=n {
                            v!(xnew, i) = v!(xalt, i);
                            v!(d, i) = v!(xnew, i) - v!(xopt, i);
                        }
                        cauchy = zero;
                        continue;
                    }
                    let d1 = v!(vlag, knew);
                    if denom <= half * (d1 * d1) {
                        if nevals > nresc {
                            st = B::L190;
                            continue;
                        }
                        rc = if nlopt { NLOPT_ROUNDOFF_LIMITED } else { 320 };
                        st = B::L720;
                        continue;
                    }
                } else {
                    let delsq = delta * delta;
                    let mut scaden = zero;
                    let mut biglsq = zero;
                    knew = 0;
                    for k in 1..=npt {
                        if k == kopt {
                            continue;
                        }
                        let mut hdiag = zero;
                        for jj in 1..=nptm {
                            let d1 = m!(zmat, k, jj, zd);
                            hdiag = fma(rb, d1, d1, hdiag);
                        }
                        let d1 = v!(vlag, k);
                        let den = fma(rb, beta, hdiag, d1 * d1);
                        distsq = zero;
                        for j in 1..=n {
                            let d1 = m!(xpt, k, j, xd) - v!(xopt, j);
                            distsq = fma(rb, d1, d1, distsq);
                        }
                        let d3 = distsq / delsq;
                        let temp = max2(rb, one, d3 * d3);
                        if temp * den > scaden {
                            scaden = temp * den;
                            knew = k;
                            denom = den;
                        }
                        let d3 = v!(vlag, k);
                        biglsq = max2(rb, biglsq, temp * (d3 * d3));
                    }
                    if scaden <= half * biglsq {
                        if nevals > nresc {
                            st = B::L190;
                            continue;
                        }
                        rc = if nlopt { NLOPT_ROUNDOFF_LIMITED } else { 320 };
                        st = B::L720;
                        continue;
                    }
                }
                st = B::L360;
            }
            B::L360 => {
                for i in 1..=n {
                    v!(x, i) = min2(
                        rb,
                        max2(rb, v!(xl, i), v!(xbase, i) + v!(xnew, i)),
                        v!(xu, i),
                    );
                    if v!(xnew, i) == v!(sl, i) {
                        v!(x, i) = v!(xl, i);
                    }
                    if v!(xnew, i) == v!(su, i) {
                        v!(x, i) = v!(xu, i);
                    }
                }
                if nlopt {
                    if stop.evals(nevals) {
                        rc = NLOPT_MAXEVAL_REACHED;
                        st = B::L720;
                        continue;
                    }
                    if stop.time() {
                        rc = NLOPT_MAXTIME_REACHED;
                        st = B::L720;
                        continue;
                    }
                } else if nevals >= stop.maxfun {
                    rc = 390;
                    st = B::L720;
                    continue;
                }
                nevals += 1;
                f = calfun(&x[..n])?;
                if ntrits == -1 {
                    fsave = f;
                    if nlopt {
                        rc = NLOPT_XTOL_REACHED;
                        if fsave < v!(fval, kopt) {
                            return Ok((f, nevals, rc));
                        }
                    }
                    st = B::L720;
                    continue;
                }
                if nlopt && f < stop.minf_max {
                    return Ok((f, nevals, NLOPT_MINF_MAX_REACHED));
                }
                let fopt = v!(fval, kopt);
                vquad = zero;
                let mut ih = 0usize;
                for j in 1..=n {
                    vquad = fma(rb, v!(d, j), v!(gopt, j), vquad);
                    for i in 1..=j {
                        ih += 1;
                        let mut temp = v!(d, i) * v!(d, j);
                        if i == j {
                            temp = half * temp;
                        }
                        vquad = fma(rb, v!(hq, ih), temp, vquad);
                    }
                }
                for k in 1..=npt {
                    let d1 = v!(w, npt + k);
                    vquad = fma(rb, half * v!(pq, k), d1 * d1, vquad);
                }
                let diff = f - fopt - vquad;
                diffc = diffb;
                diffb = diffa;
                diffa = diff.abs();
                if dnorm > rho {
                    nfsav = nevals;
                }
                if ntrits > 0 {
                    if vquad >= zero {
                        rc = if nlopt { NLOPT_ROUNDOFF_LIMITED } else { 430 };
                        st = B::L720;
                        continue;
                    }
                    ratio = (f - fopt) / vquad;
                    if ratio <= tenth {
                        delta = min2(rb, half * delta, dnorm);
                    } else if ratio <= 0.7 {
                        delta = max2(rb, half * delta, dnorm);
                    } else {
                        delta = max2(rb, half * delta, dnorm + dnorm);
                    }
                    if delta <= rho * 1.5 {
                        delta = rho;
                    }
                    if f < fopt {
                        let ksav = knew;
                        let densav = denom;
                        let delsq = delta * delta;
                        let mut scaden = zero;
                        let mut biglsq = zero;
                        knew = 0;
                        for k in 1..=npt {
                            let mut hdiag = zero;
                            for jj in 1..=nptm {
                                let d1 = m!(zmat, k, jj, zd);
                                hdiag = fma(rb, d1, d1, hdiag);
                            }
                            let d1 = v!(vlag, k);
                            let den = fma(rb, beta, hdiag, d1 * d1);
                            distsq = zero;
                            for j in 1..=n {
                                let d1 = m!(xpt, k, j, xd) - v!(xnew, j);
                                distsq = fma(rb, d1, d1, distsq);
                            }
                            let d3 = distsq / delsq;
                            let temp = max2(rb, one, d3 * d3);
                            if temp * den > scaden {
                                scaden = temp * den;
                                knew = k;
                                denom = den;
                            }
                            let d3 = v!(vlag, k);
                            biglsq = max2(rb, biglsq, temp * (d3 * d3));
                        }
                        if scaden <= half * biglsq {
                            knew = ksav;
                            denom = densav;
                        }
                    }
                }
                update(
                    n, npt, &mut bmat, &mut zmat, ndim, &mut vlag, beta, denom, knew, &mut w, rb,
                );
                let mut ih = 0usize;
                let pqold = v!(pq, knew);
                v!(pq, knew) = zero;
                for i in 1..=n {
                    let temp = pqold * m!(xpt, knew, i, xd);
                    for j in 1..=i {
                        ih += 1;
                        v!(hq, ih) = fma(rb, temp, m!(xpt, knew, j, xd), v!(hq, ih));
                    }
                }
                for jj in 1..=nptm {
                    let temp = diff * m!(zmat, knew, jj, zd);
                    for k in 1..=npt {
                        v!(pq, k) = fma(rb, temp, m!(zmat, k, jj, zd), v!(pq, k));
                    }
                }
                v!(fval, knew) = f;
                for i in 1..=n {
                    m!(xpt, knew, i, xd) = v!(xnew, i);
                    v!(w, i) = m!(bmat, knew, i, bd);
                }
                let mut singular = false;
                for k in 1..=npt {
                    let mut suma = zero;
                    for jj in 1..=nptm {
                        suma = fma(rb, m!(zmat, knew, jj, zd), m!(zmat, k, jj, zd), suma);
                    }
                    if nlopt && suma.is_infinite() {
                        singular = true;
                        break;
                    }
                    let mut sumb = zero;
                    for j in 1..=n {
                        sumb = fma(rb, m!(xpt, k, j, xd), v!(xopt, j), sumb);
                    }
                    let temp = suma * sumb;
                    for i in 1..=n {
                        v!(w, i) = fma(rb, temp, m!(xpt, k, i, xd), v!(w, i));
                    }
                }
                if singular {
                    rc = NLOPT_ROUNDOFF_LIMITED;
                    st = B::L720;
                    continue;
                }
                for i in 1..=n {
                    v!(gopt, i) = fma(rb, diff, v!(w, i), v!(gopt, i));
                }
                if f < fopt {
                    kopt = knew;
                    xoptsq = zero;
                    let mut ih = 0usize;
                    for j in 1..=n {
                        v!(xopt, j) = v!(xnew, j);
                        let d1 = v!(xopt, j);
                        xoptsq = fma(rb, d1, d1, xoptsq);
                        for i in 1..=j {
                            ih += 1;
                            if i < j {
                                v!(gopt, j) = fma(rb, v!(hq, ih), v!(d, i), v!(gopt, j));
                            }
                            v!(gopt, i) = fma(rb, v!(hq, ih), v!(d, j), v!(gopt, i));
                        }
                    }
                    for k in 1..=npt {
                        let mut temp = zero;
                        for j in 1..=n {
                            temp = fma(rb, m!(xpt, k, j, xd), v!(d, j), temp);
                        }
                        temp = v!(pq, k) * temp;
                        for i in 1..=n {
                            v!(gopt, i) = fma(rb, temp, m!(xpt, k, i, xd), v!(gopt, i));
                        }
                    }
                    if nlopt && stop.ftol(f, fopt) {
                        rc = NLOPT_FTOL_REACHED;
                        st = B::L720;
                        continue;
                    }
                }
                if ntrits > 0 {
                    for k in 1..=npt {
                        v!(vlag, k) = v!(fval, k) - v!(fval, kopt);
                        v!(w, k) = zero;
                    }
                    for j in 1..=nptm {
                        let mut sum = zero;
                        for k in 1..=npt {
                            sum = fma(rb, m!(zmat, k, j, zd), v!(vlag, k), sum);
                        }
                        for k in 1..=npt {
                            v!(w, k) = fma(rb, sum, m!(zmat, k, j, zd), v!(w, k));
                        }
                    }
                    for k in 1..=npt {
                        let mut sum = zero;
                        for j in 1..=n {
                            sum = fma(rb, m!(xpt, k, j, xd), v!(xopt, j), sum);
                        }
                        v!(w, k + npt) = v!(w, k);
                        v!(w, k) = sum * v!(w, k);
                    }
                    let mut gqsq = zero;
                    let mut gisq = zero;
                    for i in 1..=n {
                        let mut sum = zero;
                        for k in 1..=npt {
                            sum = fma(
                                rb,
                                m!(xpt, k, i, xd),
                                v!(w, k),
                                fma(rb, m!(bmat, k, i, bd), v!(vlag, k), sum),
                            );
                        }
                        if v!(xopt, i) == v!(sl, i) {
                            let d1 = min2(rb, zero, v!(gopt, i));
                            gqsq = fma(rb, d1, d1, gqsq);
                            let d1 = min2(rb, zero, sum);
                            gisq = fma(rb, d1, d1, gisq);
                        } else if v!(xopt, i) == v!(su, i) {
                            let d1 = max2(rb, zero, v!(gopt, i));
                            gqsq = fma(rb, d1, d1, gqsq);
                            let d1 = max2(rb, zero, sum);
                            gisq = fma(rb, d1, d1, gisq);
                        } else {
                            let d1 = v!(gopt, i);
                            gqsq = fma(rb, d1, d1, gqsq);
                            gisq = fma(rb, sum, sum, gisq);
                        }
                        v!(vlag, npt + i) = sum;
                    }
                    itest += 1;
                    if gqsq < ten * gisq {
                        itest = 0;
                    }
                    if itest >= 3 {
                        for i in 1..=npt.max(nh) {
                            if i <= n {
                                v!(gopt, i) = v!(vlag, npt + i);
                            }
                            if i <= npt {
                                v!(pq, i) = v!(w, npt + i);
                            }
                            if i <= nh {
                                v!(hq, i) = zero;
                            }
                            itest = 0;
                        }
                    }
                }
                if ntrits == 0 || f <= fma(rb, tenth, vquad, fopt) {
                    st = B::L60;
                    continue;
                }
                let d3 = two * delta;
                let d4 = ten * rho;
                distsq = max2(rb, d3 * d3, d4 * d4);
                st = B::L650;
            }
            B::L650 => {
                knew = 0;
                for k in 1..=npt {
                    let mut sum = zero;
                    for j in 1..=n {
                        let d1 = m!(xpt, k, j, xd) - v!(xopt, j);
                        sum = fma(rb, d1, d1, sum);
                    }
                    if sum > distsq {
                        knew = k;
                        distsq = sum;
                    }
                }
                if knew > 0 {
                    let dist = distsq.sqrt();
                    if ntrits == -1 {
                        delta = min2(rb, tenth * delta, half * dist);
                        if delta <= rho * 1.5 {
                            delta = rho;
                        }
                    }
                    ntrits = 0;
                    adelt = max2(rb, min2(rb, tenth * dist, delta), rho);
                    dsq = adelt * adelt;
                    st = B::L90;
                    continue;
                }
                if ntrits == -1 {
                    st = B::L680;
                    continue;
                }
                if ratio > zero || max2(rb, delta, dnorm) > rho {
                    st = B::L60;
                    continue;
                }
                st = B::L680;
            }
            B::L680 => {
                if rho > rhoend {
                    delta = half * rho;
                    ratio = rho / rhoend;
                    if ratio <= 16.0 {
                        rho = rhoend;
                    } else if ratio <= 250.0 {
                        rho = ratio.sqrt() * rhoend;
                    } else {
                        rho = tenth * rho;
                    }
                    delta = max2(rb, delta, rho);
                    if let Some(trace) = minqit.as_mut() {
                        let xs: Vec<f64> = (1..=n).map(|i| v!(xbase, i) + v!(xopt, i)).collect();
                        trace(rho, nevals, v!(fval, kopt), &xs)?;
                    }
                    ntrits = 0;
                    nfsav = nevals;
                    st = B::L60;
                    continue;
                }
                st = if ntrits == -1 { B::L360 } else { B::L720 };
            }
            B::L720 => {
                if nlopt || v!(fval, kopt) <= fsave {
                    for i in 1..=n {
                        v!(x, i) = min2(
                            rb,
                            max2(rb, v!(xl, i), v!(xbase, i) + v!(xopt, i)),
                            v!(xu, i),
                        );
                        if v!(xopt, i) == v!(sl, i) {
                            v!(x, i) = v!(xl, i);
                        }
                        if v!(xopt, i) == v!(su, i) {
                            v!(x, i) = v!(xu, i);
                        }
                    }
                    f = v!(fval, kopt);
                }
                return Ok((f, nevals, rc));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{max2, min2};

    /// `fminnm`/`fmaxnm` as the arm64 build of minqa compiles `DMIN1`/`DMAX1`,
    /// and NLopt's conditionals, on the pairs where they part.
    #[test]
    fn min2_max2() {
        let nan = f64::NAN;
        let bits = |x: f64| if x.is_nan() { u64::MAX } else { x.to_bits() };
        let cases: [(f64, f64, f64, f64, f64, f64); 6] = [
            // a, b, fminnm, fmaxnm, MIN2, MAX2
            (0.0, -0.0, -0.0, 0.0, 0.0, 0.0),
            (-0.0, 0.0, -0.0, 0.0, -0.0, -0.0),
            (1.0, nan, 1.0, 1.0, nan, nan),
            (nan, 1.0, 1.0, 1.0, 1.0, 1.0),
            (nan, nan, nan, nan, nan, nan),
            (-2.5, 1.0, -2.5, 1.0, -2.5, 1.0),
        ];
        for (a, b, mn, mx, mn2, mx2) in cases {
            assert_eq!(bits(min2(true, a, b)), bits(mn), "fminnm({a}, {b})");
            assert_eq!(bits(max2(true, a, b)), bits(mx), "fmaxnm({a}, {b})");
            assert_eq!(bits(min2(false, a, b)), bits(mn2), "MIN2({a}, {b})");
            assert_eq!(bits(max2(false, a, b)), bits(mx2), "MAX2({a}, {b})");
        }
    }
}
