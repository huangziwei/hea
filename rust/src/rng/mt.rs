use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::nmath::norm::qnorm5_scalar;
use crate::nmath::util::{r_pow_di, rfma};

// --- MT period parameters (RNG.c:650-654) -----------------------------------
const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER: u32 = 0x8000_0000;
const LOWER: u32 = 0x7fff_ffff;
// MT_genrand scale factor (RNG.c:726) — IEEE-754 nearest-double to 2^-32.
const INV_2P32: f64 = 2.3283064365386963e-10;
// fixup() boundary epsilon (RNG.c:86) — R's i2_32m1.
const I2_32M1: f64 = 2.328306437080797e-10;
const EXPMAX: f64 = 1024.0 * 0.6931471805599453;
const DBL_MAX: f64 = f64::MAX;
const M_1_SQRT_2PI: f64 = 0.398942280401432677939946059934;
const BIG: f64 = 134217728.0; // 2^27 (snorm.c INVERSION)

#[pyclass]
pub struct RsMt {
    mt: [u32; N],
    buf: [f64; N],
    pos: usize,
}

impl RsMt {
    fn refill(&mut self) {
        {
            let mt = &mut self.mt;
            for kk in 0..(N - M) {
                let y = (mt[kk] & UPPER) | (mt[kk + 1] & LOWER);
                mt[kk] = mt[kk + M] ^ (y >> 1) ^ if y & 1 == 1 { MATRIX_A } else { 0 };
            }
            for kk in (N - M)..(N - 1) {
                let y = (mt[kk] & UPPER) | (mt[kk + 1] & LOWER);
                mt[kk] = mt[kk - (N - M)] ^ (y >> 1) ^ if y & 1 == 1 { MATRIX_A } else { 0 };
            }
            let y = (mt[N - 1] & UPPER) | (mt[0] & LOWER);
            mt[N - 1] = mt[M - 1] ^ (y >> 1) ^ if y & 1 == 1 { MATRIX_A } else { 0 };
        }
        // Tempering (RNG.c:720-723) + fixup to the open interval (0, 1).
        for i in 0..N {
            let mut t = self.mt[i];
            t ^= t >> 11;
            t ^= (t << 7) & 0x9D2C_5680;
            t ^= (t << 15) & 0xEFC6_0000;
            t ^= t >> 18;
            let mut u = t as f64 * INV_2P32;
            if u <= 0.0 {
                u = 0.5 * I2_32M1;
            }
            if 1.0 - u <= 0.0 {
                u = 1.0 - 0.5 * I2_32M1;
            }
            self.buf[i] = u;
        }
        self.pos = 0;
    }

    fn next_unif(&mut self) -> f64 {
        if self.pos >= N {
            self.refill();
        }
        let v = self.buf[self.pos];
        self.pos += 1;
        v
    }

    fn unif_vec(&mut self, n: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(n);
        let mut filled = 0;
        while filled < n {
            if self.pos >= N {
                self.refill();
            }
            let take = std::cmp::min(n - filled, N - self.pos);
            out.extend_from_slice(&self.buf[self.pos..self.pos + take]);
            self.pos += take;
            filled += take;
        }
        out
    }

    fn next_norm(&mut self) -> f64 {
        let u1 = self.next_unif();
        let u1 = (BIG * u1).trunc() + self.next_unif();
        qnorm5_scalar(u1 / BIG, 0.0, 1.0, true, false)
    }

    fn next_exp(&mut self) -> f64 {
        let q = EXP_Q[0];
        let mut a = 0.0;
        let mut u = self.next_unif();
        while u <= 0.0 || u >= 1.0 {
            u = self.next_unif();
        }
        loop {
            u += u;
            if u > 1.0 {
                break;
            }
            a += q;
        }
        u -= 1.0;
        if u <= q {
            return a + u;
        }
        let mut i = 0usize;
        let mut ustar = self.next_unif();
        let mut umin = ustar;
        loop {
            ustar = self.next_unif();
            if umin > ustar {
                umin = ustar;
            }
            i += 1;
            if u <= EXP_Q[i] {
                break;
            }
        }
        rfma(umin, q, a)
    }

    fn next_unif_index(&mut self, dn: i64) -> i64 {
        if dn <= 0 {
            return 0;
        }
        let bits = (dn as f64).log2().ceil() as i32;
        loop {
            let dv = self.rbits(bits);
            if dv < dn {
                return dv;
            }
        }
    }

    /// rbits (RNG.c:879-889): a random non-negative integer < 2^bits, 16 bits per
    /// `unif_rand` draw.
    fn rbits(&mut self, bits: i32) -> i64 {
        let mut v: u64 = 0;
        let mut nb = 0i32;
        while nb <= bits {
            let v1 = (self.next_unif() * 65536.0).floor() as u64;
            v = 65536 * v + v1;
            nb += 16;
        }
        (v & ((1u64 << bits) - 1)) as i64
    }
}

#[inline]
fn horner(x: f64, c: &[f64]) -> f64 {
    let mut v = c[0];
    for &k in &c[1..] {
        v = rfma(v, x, k);
    }
    v
}

fn beta_vw(aa: f64, u1: f64, beta: f64) -> (f64, f64) {
    let v = beta * (u1 / (1.0 - u1)).ln();
    let w = if v <= EXPMAX {
        let w = aa * v.exp();
        if !w.is_finite() {
            DBL_MAX
        } else {
            w
        }
    } else {
        DBL_MAX
    };
    (v, w)
}

#[pymethods]
impl RsMt {
    #[new]
    fn new(seed: i64) -> Self {
        let mut s = RsMt {
            mt: [0u32; N],
            buf: [0.0; N],
            pos: N,
        };
        s.set_seed(seed);
        s
    }

    fn set_seed(&mut self, seed: i64) {
        let mut s = seed as u32;
        for _ in 0..50 {
            s = s.wrapping_mul(69069).wrapping_add(1);
        }
        for j in 0..625usize {
            s = s.wrapping_mul(69069).wrapping_add(1);
            if j >= 1 {
                self.mt[j - 1] = s;
            }
        }
        self.pos = N; // mti = 624 >= N ⇒ first draw refills
    }

    fn unif_rand(&mut self) -> f64 {
        self.next_unif()
    }

    fn unif_rand_n<'py>(&mut self, py: Python<'py>, n: usize) -> Bound<'py, PyArray1<f64>> {
        self.unif_vec(n).into_pyarray(py)
    }

    fn norm_rand(&mut self) -> f64 {
        self.next_norm()
    }

    fn rnorm_n<'py>(&mut self, py: Python<'py>, n: usize) -> Bound<'py, PyArray1<f64>> {
        let u = self.unif_vec(2 * n);
        let out = crate::par::map_index(py, n, |i| {
            let comb = (BIG * u[2 * i]).trunc() + u[2 * i + 1];
            qnorm5_scalar(comb / BIG, 0.0, 1.0, true, false)
        });
        out.into_pyarray(py)
    }

    fn exp_rand(&mut self) -> f64 {
        self.next_exp()
    }

    fn unif_index(&mut self, dn: i64) -> i64 {
        self.next_unif_index(dn)
    }

    fn sample_int<'py>(
        &mut self,
        py: Python<'py>,
        n: i64,
        k: i64,
        replace: bool,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        if replace {
            let out: Vec<i64> = (0..k).map(|_| self.next_unif_index(n)).collect();
            return Ok(out.into_pyarray(py));
        }
        if k < 0 || k > n {
            return Err(PyValueError::new_err(format!("k={k} not in [0, n={n}]")));
        }
        let mut pool: Vec<i64> = (0..n).collect();
        let mut out: Vec<i64> = Vec::with_capacity(k as usize);
        let mut m = n;
        for _ in 0..k {
            let j = self.next_unif_index(m) as usize;
            out.push(pool[j]);
            m -= 1;
            pool[j] = pool[m as usize];
        }
        Ok(out.into_pyarray(py))
    }

    /// rpois.c. Its persistent table (`mu < 10`) and parameters hold values a
    /// fresh call recomputes identically, so they are recomputed: a call
    /// draws the same variates as R's at any position of the stream. The
    /// table walk redraws `u` past `pp[35]`, as R's `continue` does.
    fn rpois(&mut self, mu: f64) -> f64 {
        if !mu.is_finite() || mu < 0.0 {
            return f64::NAN;
        }
        if mu <= 0.0 {
            return 0.0;
        }
        if mu < 10.0 {
            let p0 = (-mu).exp();
            loop {
                let u = self.next_unif();
                if u <= p0 {
                    return 0.0;
                }
                let mut p = p0;
                let mut q = p0;
                for k in 1..=35 {
                    p *= mu / k as f64;
                    q += p;
                    if u <= q {
                        return k as f64;
                    }
                }
            }
        }
        const A0: f64 = -0.5;
        const A1: f64 = 0.3333333;
        const A2: f64 = -0.2500068;
        const A3: f64 = 0.2000118;
        const A4: f64 = -0.1661269;
        const A5: f64 = 0.1421878;
        const A6: f64 = -0.1384794;
        const A7: f64 = 0.1250060;
        const FACT: [f64; 10] = [1., 1., 2., 6., 24., 120., 720., 5040., 40320., 362880.];
        const ONE_7: f64 = 0.1428571428571428571;
        const ONE_12: f64 = 0.0833333333333333333;
        const ONE_24: f64 = 0.0416666666666666667;
        let s = mu.sqrt();
        let d = 6.0 * mu * mu;
        let big_l = (mu - 1.1484).floor();
        let omega = M_1_SQRT_2PI / s;
        let b1 = ONE_24 / mu;
        let b2 = 0.3 * b1 * b1;
        let c3 = ONE_7 * b1 * b2;
        let c2 = rfma(-15.0, c3, b2);
        let c1 = rfma(45.0, c3, rfma(-6.0, b2, b1));
        let c0 = rfma(-15.0, c3, rfma(3.0, b2, 1.0 - b1));
        let c = 0.1069 / mu;

        // Step F: px, py, fx, fy.
        let step_f = |pois: f64, fk: f64, difmuk: f64| -> (f64, f64, f64, f64) {
            let (px, py);
            if pois < 10.0 {
                px = -mu;
                py = mu.powf(pois) / FACT[pois as usize];
            } else {
                let mut del = ONE_12 / fk;
                del *= rfma(-4.8 * del, del, 1.0);
                let v = difmuk / fk;
                if v.abs() <= 0.25 {
                    let poly = rfma(
                        rfma(
                            rfma(
                                rfma(rfma(rfma(rfma(A7, v, A6), v, A5), v, A4), v, A3),
                                v,
                                A2,
                            ),
                            v,
                            A1,
                        ),
                        v,
                        A0,
                    );
                    px = rfma(fk * v * v, poly, -del);
                } else {
                    px = rfma(fk, (1.0 + v).ln(), -difmuk) - del;
                }
                py = M_1_SQRT_2PI / fk.sqrt();
            }
            let mut x = (0.5 - difmuk) / s;
            x *= x;
            let fx = -0.5 * x;
            let fy = omega * rfma(rfma(rfma(c3, x, c2), x, c1), x, c0);
            (px, py, fx, fy)
        };

        // Step N: normal sample; I: immediate, S: squeeze acceptance.
        let g = rfma(s, self.next_norm(), mu);
        if g >= 0.0 {
            let pois = g.floor();
            if pois >= big_l {
                return pois;
            }
            let fk = pois;
            let difmuk = mu - fk;
            let u = self.next_unif();
            if d * u >= difmuk * difmuk * difmuk {
                return pois;
            }
            // Step Q: quotient acceptance.
            let (px, py, fx, fy) = step_f(pois, fk, difmuk);
            if rfma(-u, fy, fy) <= py * (px - fx).exp() {
                return pois;
            }
        }
        loop {
            // Step E: exponential sample; H: hat acceptance.
            let e = self.next_exp();
            let u = rfma(2.0, self.next_unif(), -1.0);
            let t = 1.8 + if u >= 0.0 { e.abs() } else { -e.abs() };
            if t > -0.6744 {
                let pois = rfma(s, t, mu).floor();
                let fk = pois;
                let difmuk = mu - fk;
                let (px, py, fx, fy) = step_f(pois, fk, difmuk);
                if c * u.abs() <= rfma(py, (px + e).exp(), -(fy * (fx + e).exp())) {
                    return pois;
                }
            }
        }
    }

    #[pyo3(signature = (size, prob))]
    /// rbinom.c (Kachitvichyanukul & Schmeiser's BTPE). Its persistent setup
    /// holds values a fresh call recomputes identically.
    fn rbinom(&mut self, size: f64, prob: f64) -> f64 {
        if !size.is_finite() {
            return f64::NAN;
        }
        let r_n = size.round_ties_even();
        if r_n != size || !prob.is_finite() || r_n < 0.0 || !(0.0..=1.0).contains(&prob) {
            return f64::NAN;
        }
        if r_n == 0.0 || prob == 0.0 {
            return 0.0;
        }
        if prob == 1.0 {
            return r_n;
        }
        if r_n >= i32::MAX as f64 {
            let u = self.next_unif();
            return crate::nmath::discrete::qbinom_scalar(u, r_n, prob, false, false);
        }
        let n = r_n as i64;
        let finis = |ix: i64| {
            if prob > 0.5 {
                (n - ix) as f64
            } else {
                ix as f64
            }
        };
        let p = prob.min(1.0 - prob);
        let q = 1.0 - p;
        let np_ = n as f64 * p;
        let r = p / q;
        let g = r * (n + 1) as f64;
        if np_ < 30.0 {
            let qn = r_pow_di(q, n);
            loop {
                let mut ix = 0i64;
                let mut f = qn;
                let mut u = self.next_unif();
                loop {
                    if u < f {
                        return finis(ix);
                    }
                    if ix > 110 {
                        break;
                    }
                    u -= f;
                    ix += 1;
                    f *= g / ix as f64 - r;
                }
            }
        }
        let ffm = np_ + p;
        let m = ffm as i64;
        let fm = m as f64;
        let npq = np_ * q;
        let p1 = (rfma(npq.sqrt(), 2.195, -4.6 * q) as i32) as f64 + 0.5;
        let xm = fm + 0.5;
        let xl = xm - p1;
        let xr = xm + p1;
        let c = 0.134 + 20.5 / (15.3 + fm);
        let mut al = (ffm - xl) / rfma(-xl, p, ffm);
        let xll = al * rfma(al, 0.5, 1.0);
        al = (xr - ffm) / (xr * q);
        let xlr = al * rfma(al, 0.5, 1.0);
        let p2 = p1 * (1.0 + c + c);
        let p3 = p2 + c / xll;
        let p4 = p3 + c / xlr;
        loop {
            let u = self.next_unif() * p4;
            let mut v = self.next_unif();
            // triangular region
            if u <= p1 {
                return finis((rfma(-p1, v, xm) + u) as i32 as i64);
            }
            let ix: i64;
            if u <= p2 {
                // parallelogram region
                let x = xl + (u - p1) / c;
                v = rfma(v, c, 1.0) - (xm - x).abs() / p1;
                if v > 1.0 || v <= 0.0 {
                    continue;
                }
                ix = x as i32 as i64;
            } else if u > p3 {
                // right tail
                ix = (xr - v.ln() / xlr) as i32 as i64;
                if ix > n {
                    continue;
                }
                v = v * (u - p3) * xlr;
            } else {
                // left tail
                ix = (xl + v.ln() / xll) as i32 as i64;
                if ix < 0 {
                    continue;
                }
                v = v * (u - p2) * xll;
            }
            let k = (ix - m).abs();
            if k <= 20 || k as f64 >= npq / 2.0 - 1.0 {
                // explicit evaluation
                let mut f = 1.0;
                if m < ix {
                    for i in (m + 1)..=ix {
                        f *= g / i as f64 - r;
                    }
                } else if m != ix {
                    for i in (ix + 1)..=m {
                        f /= g / i as f64 - r;
                    }
                }
                if v <= f {
                    return finis(ix);
                }
            } else {
                // squeezing using upper and lower bounds on log(f(x))
                let kf = k as f64;
                let amaxp = (kf / npq) * (rfma(kf, kf / 3.0 + 0.625, 0.1666666666666) / npq + 0.5);
                let ynorm = (-k * k) as f64 / (2.0 * npq);
                let alv = v.ln();
                if alv < ynorm - amaxp {
                    return finis(ix);
                }
                if alv <= ynorm + amaxp {
                    // Stirling's formula to machine accuracy
                    let x1 = (ix + 1) as f64;
                    let f1 = fm + 1.0;
                    let z = (n + 1) as f64 - fm;
                    let w = (n - ix) as f64 + 1.0;
                    let z2 = z * z;
                    let x2 = x1 * x1;
                    let f2 = f1 * f1;
                    let w2 = w * w;
                    let head = rfma(
                        (ix - m) as f64,
                        (w * p / (x1 * q)).ln(),
                        rfma(xm, (f1 / x1).ln(), ((n - m) as f64 + 0.5) * (z / w).ln()),
                    );
                    let bound = head
                        + (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / f2) / f2) / f2) / f2)
                            / f1
                            / 166320.0
                        + (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / z2) / z2) / z2) / z2)
                            / z
                            / 166320.0
                        + (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / x2) / x2) / x2) / x2)
                            / x1
                            / 166320.0
                        + (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / w2) / w2) / w2) / w2)
                            / w
                            / 166320.0;
                    if alv <= bound {
                        return finis(ix);
                    }
                }
            }
        }
    }

    #[pyo3(signature = (shape, scale=1.0))]
    fn rgamma(&mut self, shape: f64, scale: f64) -> f64 {
        let a = shape;
        if a < 1.0 {
            if a == 0.0 {
                return 0.0;
            }
            let e1 = 0.36787944117144232159; // exp(-1)
            let e = rfma(e1, a, 1.0);
            loop {
                let p = e * self.next_unif();
                if p >= 1.0 {
                    let x = -((e - p) / a).ln();
                    if self.next_exp() >= (1.0 - a) * x.ln() {
                        return scale * x;
                    }
                } else {
                    let x = (p.ln() / a).exp();
                    if self.next_exp() >= x {
                        return scale * x;
                    }
                }
            }
        }
        let sqrt32 = 5.656854;
        let s2 = a - 0.5;
        let s = s2.sqrt();
        let d = rfma(-12.0, s, sqrt32);
        let t0 = self.next_norm();
        let x0 = rfma(0.5, t0, s);
        let ret = x0 * x0;
        if t0 >= 0.0 {
            return scale * ret;
        }
        let u0 = self.next_unif();
        if d * u0 <= t0 * t0 * t0 {
            return scale * ret;
        }
        let r = 1.0 / a;
        let q0 = horner(
            r,
            &[
                GA_Q[6], GA_Q[5], GA_Q[4], GA_Q[3], GA_Q[2], GA_Q[1], GA_Q[0],
            ],
        ) * r;
        let (b, si, c);
        if a <= 3.686 {
            b = rfma(0.178, s2, 0.463 + s);
            si = 1.235;
            c = rfma(0.16, s, 0.195 / s - 0.079);
        } else if a <= 13.022 {
            b = rfma(0.0076, s2, 1.654);
            si = 1.68 / s + 0.275;
            c = 0.062 / s + 0.024;
        } else {
            b = 1.77;
            si = 0.75;
            c = 0.1515 / s;
        }
        if x0 > 0.0 {
            let v = t0 / (s + s);
            let qq = if v.abs() <= 0.25 {
                rfma(
                    0.5 * t0
                        * t0
                        * horner(
                            v,
                            &[
                                GA_A[6], GA_A[5], GA_A[4], GA_A[3], GA_A[2], GA_A[1], GA_A[0],
                            ],
                        ),
                    v,
                    q0,
                )
            } else {
                rfma(
                    s2 + s2,
                    (1.0 + v).ln(),
                    rfma(0.25 * t0, t0, rfma(-s, t0, q0)),
                )
            };
            if (1.0 - u0).ln() <= qq {
                return scale * ret;
            }
        }
        loop {
            let e = self.next_exp();
            let u = 2.0 * self.next_unif() - 1.0;
            let t = if u < 0.0 {
                rfma(-si, e, b)
            } else {
                rfma(si, e, b)
            };
            if t >= -0.71874483771719 {
                let v = t / (s + s);
                let qq = if v.abs() <= 0.25 {
                    rfma(
                        0.5 * t
                            * t
                            * horner(
                                v,
                                &[
                                    GA_A[6], GA_A[5], GA_A[4], GA_A[3], GA_A[2], GA_A[1], GA_A[0],
                                ],
                            ),
                        v,
                        q0,
                    )
                } else {
                    rfma(s2 + s2, (1.0 + v).ln(), rfma(0.25 * t, t, rfma(-s, t, q0)))
                };
                if qq > 0.0 {
                    let w = qq.exp_m1();
                    if c * u.abs() <= w * rfma(-(0.5 * t), t, e).exp() {
                        let x = rfma(0.5, t, s);
                        return scale * x * x;
                    }
                }
            }
        }
    }

    fn rnbinom(&mut self, size: f64, mu: f64) -> f64 {
        if mu <= 0.0 {
            return 0.0;
        }
        let g = self.rgamma(size, mu / size);
        self.rpois(g)
    }

    #[pyo3(signature = (df, ncp=0.0))]
    fn rchisq(&mut self, df: f64, ncp: f64) -> f64 {
        if ncp == 0.0 {
            return if df == 0.0 {
                0.0
            } else {
                self.rgamma(df / 2.0, 2.0)
            };
        }
        let r = self.rpois(ncp / 2.0);
        let mut out = if r > 0.0 { self.rgamma(r, 2.0) } else { 0.0 };
        if df > 0.0 {
            out += self.rgamma(df / 2.0, 2.0);
        }
        out
    }

    fn rt(&mut self, df: f64) -> f64 {
        if !df.is_finite() {
            return self.next_norm();
        }
        self.next_norm() / (self.rchisq(df, 0.0) / df).sqrt()
    }

    fn rf(&mut self, df1: f64, df2: f64) -> f64 {
        let v1 = if df1.is_finite() {
            self.rchisq(df1, 0.0) / df1
        } else {
            1.0
        };
        let v2 = if df2.is_finite() {
            self.rchisq(df2, 0.0) / df2
        } else {
            1.0
        };
        v1 / v2
    }

    /// rbeta.c (Cheng's algorithms BB and BC).
    fn rbeta(&mut self, aa: f64, bb: f64) -> PyResult<f64> {
        if aa.is_nan() || bb.is_nan() || aa < 0.0 || bb < 0.0 {
            return Ok(f64::NAN);
        }
        if !aa.is_finite() && !bb.is_finite() {
            return Ok(0.5);
        }
        if aa == 0.0 && bb == 0.0 {
            return Ok(if self.next_unif() < 0.5 { 0.0 } else { 1.0 });
        }
        if !aa.is_finite() || bb == 0.0 {
            return Ok(1.0);
        }
        if !bb.is_finite() || aa == 0.0 {
            return Ok(0.0);
        }
        let a = aa.min(bb);
        let b = aa.max(bb);
        let alpha = a + b;
        if a <= 1.0 {
            // Algorithm BC
            let beta = 1.0 / a;
            let delta = 1.0 + b - a;
            let k1 = delta * rfma(a, 0.0416667, 0.0138889) / rfma(b, beta, -0.777778);
            let k2 = rfma(0.5 + 0.25 / delta, a, 0.25);
            let w = loop {
                let u1 = self.next_unif();
                let u2 = self.next_unif();
                let z;
                if u1 < 0.5 {
                    let y = u1 * u2;
                    z = u1 * y;
                    if rfma(0.25, u2, z) - y >= k1 {
                        continue;
                    }
                } else {
                    z = u1 * u1 * u2;
                    if z <= 0.25 {
                        break beta_vw(b, u1, beta).1;
                    }
                    if z >= k2 {
                        continue;
                    }
                }
                let (v, ww) = beta_vw(b, u1, beta);
                if rfma(alpha, (alpha / (a + ww)).ln() + v, -1.3862944) >= z.ln() {
                    break ww;
                }
            };
            return Ok(if aa == a { a / (a + w) } else { w / (a + w) });
        }
        // Algorithm BB
        let beta = ((alpha - 2.0) / rfma(2.0 * a, b, -alpha)).sqrt();
        let gamma = a + 1.0 / beta;
        let w = loop {
            let u1 = self.next_unif();
            let u2 = self.next_unif();
            let (v, ww) = beta_vw(a, u1, beta);
            let z = u1 * u1 * u2;
            let r = rfma(gamma, v, -1.3862944);
            let s = a + r - ww;
            if s + 2.609438 >= 5.0 * z {
                break ww;
            }
            let t = z.ln();
            if s > t {
                break ww;
            }
            if rfma(alpha, (alpha / (b + ww)).ln(), r) >= t {
                break ww;
            }
        };
        Ok(if aa != a { b / (b + w) } else { w / (b + w) })
    }

    fn rpois_n<'py>(
        &mut self,
        py: Python<'py>,
        mu: PyReadonlyArray1<'py, f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        let mu = mu.as_array();
        let out: Vec<f64> = (0..mu.len()).map(|i| self.rpois(mu[i])).collect();
        out.into_pyarray(py)
    }

    fn rbinom_n<'py>(
        &mut self,
        py: Python<'py>,
        size: PyReadonlyArray1<'py, f64>,
        prob: PyReadonlyArray1<'py, f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        let (sz, pr) = (size.as_array(), prob.as_array());
        let out: Vec<f64> = (0..sz.len()).map(|i| self.rbinom(sz[i], pr[i])).collect();
        out.into_pyarray(py)
    }

    fn rgamma_n<'py>(
        &mut self,
        py: Python<'py>,
        shape: PyReadonlyArray1<'py, f64>,
        scale: PyReadonlyArray1<'py, f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        let (sh, sc) = (shape.as_array(), scale.as_array());
        let out: Vec<f64> = (0..sh.len()).map(|i| self.rgamma(sh[i], sc[i])).collect();
        out.into_pyarray(py)
    }

    fn rt_n<'py>(
        &mut self,
        py: Python<'py>,
        df: PyReadonlyArray1<'py, f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        let df = df.as_array();
        let out: Vec<f64> = (0..df.len()).map(|i| self.rt(df[i])).collect();
        out.into_pyarray(py)
    }

    fn rf_n<'py>(
        &mut self,
        py: Python<'py>,
        df1: PyReadonlyArray1<'py, f64>,
        df2: PyReadonlyArray1<'py, f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        let (a, b) = (df1.as_array(), df2.as_array());
        let out: Vec<f64> = (0..a.len()).map(|i| self.rf(a[i], b[i])).collect();
        out.into_pyarray(py)
    }

    fn rchisq_n<'py>(
        &mut self,
        py: Python<'py>,
        df: PyReadonlyArray1<'py, f64>,
        ncp: PyReadonlyArray1<'py, f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        let (d, c) = (df.as_array(), ncp.as_array());
        let out: Vec<f64> = (0..d.len()).map(|i| self.rchisq(d[i], c[i])).collect();
        out.into_pyarray(py)
    }

    fn rnbinom_n<'py>(
        &mut self,
        py: Python<'py>,
        size: PyReadonlyArray1<'py, f64>,
        mu: PyReadonlyArray1<'py, f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        let (s, m) = (size.as_array(), mu.as_array());
        let out: Vec<f64> = (0..s.len()).map(|i| self.rnbinom(s[i], m[i])).collect();
        out.into_pyarray(py)
    }

    fn exp_rand_n<'py>(&mut self, py: Python<'py>, n: usize) -> Bound<'py, PyArray1<f64>> {
        let out: Vec<f64> = (0..n).map(|_| self.next_exp()).collect();
        out.into_pyarray(py)
    }

    fn rbeta_n<'py>(
        &mut self,
        py: Python<'py>,
        aa: PyReadonlyArray1<'py, f64>,
        bb: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (a, b) = (aa.as_array(), bb.as_array());
        let mut out: Vec<f64> = Vec::with_capacity(a.len());
        for i in 0..a.len() {
            out.push(self.rbeta(a[i], b[i])?);
        }
        Ok(out.into_pyarray(py))
    }
}

const GA_Q: [f64; 7] = [
    0.04166669, 0.02083148, 0.00801191, 0.00144121, -7.388e-5, 2.4511e-4, 2.424e-4,
];
const GA_A: [f64; 7] = [
    0.3333333, -0.250003, 0.2000062, -0.1662921, 0.1423657, -0.1367177, 0.1233795,
];

const EXP_Q: [f64; 16] = [
    0.6931471805599453,
    0.9333736875190459,
    0.9888777961838675,
    0.9984959252914960040,
    0.9998292811061389,
    0.9999833164100727,
    0.9999985691438767,
    0.9999998906925558,
    0.9999999924734159,
    0.9999999995283275,
    0.9999999999728814,
    0.9999999999985598,
    0.9999999999999289,
    0.9999999999999968,
    0.9999999999999999,
    1.0000000000000000,
];
