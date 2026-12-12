//! quantreg's `rqbr` (rqbr.f, quantreg 6.1, GPL >= 2): Koenker and
//! d'Orey's version of the Barrodale-Roberts simplex for a regression
//! quantile (algorithm AS 229), with the whole quantile process when `t`
//! is outside [0, 1] and the rank-inversion confidence intervals when
//! `lci1`.
//!
//! The control flow follows the compiled Ratfor output label by label, and
//! the arithmetic follows R's arm64 build of quantreg: the marginal costs
//! `wa(m2,j) + wa(m3,j)*t`, the pivot's `wa(i,j) - d*wa(out,j)`, the sums
//! of the primal and dual objectives, the next `t` and the rank statistics
//! are fused multiply-adds there (`rfma`), its products by a sign or by one
//! half exact either way; `float(m)` is the single-precision REAL of `m`.

use crate::nmath::util::rfma;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::ops::{Index, IndexMut};

/// A column-major matrix indexed from 1, as the Fortran declares it.
struct Mat {
    data: Vec<f64>,
    nr: usize,
}

impl Mat {
    fn new(nr: usize, nc: usize) -> Self {
        Mat {
            data: vec![0.0; nr * nc],
            nr,
        }
    }
}

impl Index<(usize, usize)> for Mat {
    type Output = f64;
    #[inline(always)]
    fn index(&self, (i, j): (usize, usize)) -> &f64 {
        &self.data[(i - 1) + (j - 1) * self.nr]
    }
}

impl IndexMut<(usize, usize)> for Mat {
    #[inline(always)]
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut f64 {
        &mut self.data[(i - 1) + (j - 1) * self.nr]
    }
}

#[derive(Clone, Copy)]
enum Label {
    L23016,
    L23045,
    L23052,
    L23055,
    L23072,
    L23079,
    L23081,
    L10,
    L20,
    L30,
    L23054,
    L80,
    L23047,
    L40,
    L50,
    L60,
    L70,
}

pub struct RqbrOut {
    pub flag: i32,
    pub coef: Vec<f64>,
    pub resid: Vec<f64>,
    pub sol: Vec<f64>,
    pub dsol: Vec<f64>,
    pub lsol: i32,
    pub h: Vec<i32>,
    pub ci: Vec<f64>,
    pub tnmat: Vec<f64>,
}

#[inline(always)]
fn sign1(x: f64) -> f64 {
    1f64.copysign(x)
}

const ABSENT: usize = usize::MAX;

/// Observations a block of the confidence-interval step's sums covers: two
/// sums each, in sixteen of the 32 vector registers.
const SUM_BLOCK: usize = 16;

/// The ratio test's candidates, `wb(1..k)` (the ratios) and `s(1..k)` (their
/// rows) as the Fortran keeps them, under a winner tree: a complete binary
/// tree whose `n` leaves are the positions `1..n` and whose every node holds
/// the least (ratio, position) of its subtree, a NaN or a removed position
/// being +inf at no position. The root is what the Fortran's scan
/// `min = big; do i = 1, k: if (wb(i) < min) ...` finds when it finds one:
/// the first of the smallest ratios (-0 and 0 are one value). The order is
/// total, so the tree's shape does not change the answer. Building it costs
/// `n - 1` comparisons and taking a candidate O(log n), where the scan costs
/// O(k) a candidate; the Barrodale-Roberts step can pass through thousands
/// of candidates before it pivots.
struct Candidates {
    wb: Vec<f64>,
    s: Vec<usize>,
    k: usize,
    n: usize,
    tv: Vec<f64>,
    tp: Vec<usize>,
}

impl Candidates {
    fn new(m: usize) -> Self {
        Candidates {
            wb: vec![0.0; m + 2],
            s: vec![0; m + 2],
            k: 0,
            n: 0,
            tv: vec![f64::INFINITY; 2 * m + 2],
            tp: vec![ABSENT; 2 * m + 2],
        }
    }

    #[inline(always)]
    fn join(&mut self, node: usize) {
        let (l, r) = (2 * node, 2 * node + 1);
        let (vl, vr) = (self.tv[l], self.tv[r]);
        let (pl, pr) = (self.tp[l], self.tp[r]);
        // `|` and `&`, not `||` and `&&`: which child wins is a coin flip,
        // and a select costs less than the branch it mispredicts
        let right = (vr < vl) | ((vr == vl) & (pr < pl));
        self.tv[node] = if right { vr } else { vl };
        self.tp[node] = if right { pr } else { pl };
    }

    #[inline(always)]
    fn set_leaf(&mut self, p: usize, v: f64) {
        let mut node = self.n + p - 1;
        if v.is_nan() {
            self.tv[node] = f64::INFINITY;
            self.tp[node] = ABSENT;
        } else {
            self.tv[node] = v;
            self.tp[node] = p;
        }
        node /= 2;
        while node >= 1 {
            self.join(node);
            node /= 2;
        }
    }

    /// The tree over positions `1..=k`, after the ratio test wrote them.
    fn rebuild(&mut self) {
        let n = self.k;
        self.n = n;
        for p in 1..=n {
            let v = self.wb[p];
            let leaf = n + p - 1;
            if v.is_nan() {
                self.tv[leaf] = f64::INFINITY;
                self.tp[leaf] = ABSENT;
            } else {
                self.tv[leaf] = v;
                self.tp[leaf] = p;
            }
        }
        for node in (1..n).rev() {
            self.join(node);
        }
    }

    /// The Fortran's scan for the smallest ratio (`jmin` and `out` kept as
    /// they were when no ratio is below `big`), then `wb(jmin) = wb(k);
    /// s(jmin) = s(k); k = k - 1`.
    fn take(&mut self, big: f64, jmin: &mut usize, out: &mut usize) {
        if self.tv[1] < big {
            *jmin = self.tp[1];
            *out = self.s[*jmin];
        }
        let (j, k) = (*jmin, self.k);
        self.wb[j] = self.wb[k];
        self.s[j] = self.s[k];
        self.k = k - 1;
        self.set_leaf(k, f64::NAN);
        if j < k {
            self.set_leaf(j, self.wb[j]);
        }
    }
}

/// `rqbr(m, nn, m+5, nn+3, nn+4, a, b, t, toler, ift, x, e, s, wa, wb,
/// nsol, ndsol, sol, dsol, lsol, h, qn, cutoff, ci, tnmat, big, lci1)` on
/// the column-major `m x nn` design `a`, its work and output arrays
/// zero-filled as R allocates them.
#[allow(clippy::cognitive_complexity)]
pub fn rqbr(
    m: usize,
    nn: usize,
    a_in: &[f64],
    b_in: &[f64],
    mut t: f64,
    toler: f64,
    nsol: usize,
    ndsol: usize,
    qn_in: &[f64],
    cutoff: f64,
    big: f64,
    mut lci1: bool,
) -> RqbrOut {
    let m5 = m + 5;
    let n3d = nn + 3;
    let n4d = nn + 4;
    let a = |i: usize, j: usize| a_in[(i - 1) + (j - 1) * m];
    let b = |i: usize| b_in[i - 1];
    let qn = |j: usize| qn_in[j - 1];
    let mut x = vec![0.0f64; nn + 1];
    let mut e = vec![0.0f64; m + 1];
    let mut wa = Mat::new(m5, n4d);
    let mut cand = Candidates::new(m);
    let mut ya = vec![0.0f64; m];
    let mut coef: Vec<(usize, f64, f64)> = Vec::with_capacity(nn);
    let mut yb = vec![0.0f64; m];
    let mut dcol = vec![0.0f64; m5];
    let mut sol = Mat::new(n3d, nsol);
    let mut dsol = Mat::new(m, ndsol);
    let mut h = vec![0i32; nn * nsol];
    let mut ci = Mat::new(4, nn.max(1));
    let mut tnmat = Mat::new(4, nn.max(1));
    let mut lsol: usize = 0;

    let mut n = nn;
    let mut ift: i32 = 0;
    wa[(m + 2, nn + 1)] = 1.0;
    if m == 0 || n == 0 {
        ift = 6;
    }
    if ift <= 2 {
        let half = 0.5f64;
        let mut iend = true;
        let mut lci2 = false;
        let mut lup = true;
        let mut idxcf: usize = 0;
        let mut tnew = 0.0f64;
        let mut tn: f64;
        let mut told = 0.0f64;
        let (m1, m2, m3, m4) = (m + 1, m + 2, m + 3, m + 4);
        let mut n1 = n + 1;
        let mut n2 = n + 2;
        let mut n3 = n3d;
        let mut n4 = n4d;
        let mut t1 = 0.0f64;
        let fm = (m as f32) as f64;
        if t < 0.0 || t > 1.0 {
            let t0 = 1.0 / (2.0 * fm);
            t1 = 1.0 - t0;
            t = t0;
            iend = false;
            lci1 = false;
        }
        let mut smax = 0.0f64;
        let mut dif = 0.0f64;
        let mut init = false;
        let mut stage = false;
        let mut test = false;
        let (mut kr, mut kl, mut kount) = (1usize, 1usize, 0usize);
        let (mut inn, mut out, mut jmin) = (1usize, 1usize, 1usize);
        let mut pivot = 0.0f64;
        let mut label = Label::L23016;
        loop {
            match label {
                Label::L23016 => {
                    for i in 1..=m {
                        let mut kk = 1usize;
                        for j in 1..=nn {
                            if kk <= nn && j != idxcf {
                                wa[(i, kk)] = a(i, j);
                                kk += 1;
                            }
                        }
                        wa[(i, n4)] = (n + i) as f64;
                        wa[(i, n2)] = b(i);
                        wa[(i, n3)] = if idxcf != 0 { tnew * a(i, idxcf) } else { 0.0 };
                        wa[(i, n1)] = wa[(i, n2)] - wa[(i, n3)];
                        if wa[(i, n1)] < 0.0 {
                            for j in 1..=n4 {
                                wa[(i, j)] = -wa[(i, j)];
                            }
                        }
                    }
                    for j in 1..=n {
                        wa[(m4, j)] = j as f64;
                        wa[(m2, j)] = 0.0;
                        wa[(m3, j)] = 0.0;
                        for i in 1..=m {
                            let aux = sign1(wa[(m4, j)]) * wa[(i, j)];
                            let si = sign1(wa[(i, n4)]);
                            wa[(m2, j)] = rfma(aux, 1.0 - si, wa[(m2, j)]);
                            wa[(m3, j)] += aux * si;
                        }
                        wa[(m3, j)] = wa[(m3, j)] + wa[(m3, j)];
                    }
                    dif = 0.0;
                    init = false;
                    if !lci2 {
                        for kk in 1..=n {
                            wa[(m5, kk)] = 0.0;
                            for i in 1..=m {
                                wa[(m5, kk)] += a(i, kk);
                            }
                            wa[(m5, kk)] /= fm;
                        }
                    }
                    lsol = 1;
                    kount = 0;
                    label = Label::L23045;
                }
                Label::L23045 => {
                    for j in 1..=n {
                        wa[(m1, j)] = rfma(wa[(m3, j)], t, wa[(m2, j)]);
                    }
                    if !init {
                        stage = true;
                        kr = 1;
                        kl = 1;
                        label = Label::L30;
                    } else {
                        label = Label::L23052;
                    }
                }
                Label::L23052 => {
                    stage = false;
                    label = Label::L23055;
                }
                Label::L23055 => {
                    let mut mx = -big;
                    for j in kr..=n {
                        let mut d = wa[(m1, j)];
                        if d < 0.0 {
                            if d > -2.0 {
                                continue;
                            }
                            d = -d - 2.0;
                        }
                        if d > mx {
                            mx = d;
                            inn = j;
                        }
                    }
                    if mx <= toler {
                        label = Label::L23054;
                        continue;
                    }
                    if wa[(m1, inn)] <= 0.0 {
                        for i in 1..=m4 {
                            wa[(i, inn)] = -wa[(i, inn)];
                        }
                        wa[(m1, inn)] -= 2.0;
                        wa[(m2, inn)] -= 2.0;
                    }
                    label = Label::L23072;
                }
                Label::L23072 => {
                    // every row's ratio is written at k + 1 and the count
                    // moves past the rows that qualify, so the loop does not
                    // branch on the data
                    let nr = wa.nr;
                    let col = &wa.data[(inn - 1) * nr..(inn - 1) * nr + m];
                    let rhs = &wa.data[(n1 - 1) * nr..(n1 - 1) * nr + m];
                    let mut k = 0;
                    for i in kl..=m {
                        let d = col[i - 1];
                        cand.wb[k + 1] = rhs[i - 1] / d;
                        cand.s[k + 1] = i;
                        k += (d > toler) as usize;
                    }
                    if k > 0 {
                        test = true;
                    }
                    cand.k = k;
                    cand.rebuild();
                    label = Label::L23079;
                }
                Label::L23079 => {
                    if cand.k == 0 {
                        test = false;
                    } else {
                        cand.take(big, &mut jmin, &mut out);
                    }
                    if !test && stage {
                        label = Label::L23081;
                        continue;
                    }
                    if !test {
                        label = Label::L23047;
                        continue;
                    }
                    pivot = wa[(out, inn)];
                    if wa[(m1, inn)] - pivot - pivot <= toler {
                        label = Label::L10;
                        continue;
                    }
                    for j in kr..=n3 {
                        let d = wa[(out, j)];
                        wa[(m1, j)] = wa[(m1, j)] - d - d;
                        wa[(m2, j)] = wa[(m2, j)] - d - d;
                        wa[(out, j)] = -d;
                    }
                    wa[(out, n4)] = -wa[(out, n4)];
                }
                Label::L23081 => {
                    for i in 1..=m4 {
                        let d = wa[(i, kr)];
                        wa[(i, kr)] = wa[(i, inn)];
                        wa[(i, inn)] = d;
                    }
                    kr += 1;
                    label = Label::L20;
                }
                Label::L10 => {
                    for j in kr..=n3 {
                        if j != inn {
                            wa[(out, j)] /= pivot;
                        }
                    }
                    // wa(i,j) - wa(i,inn)*wa(out,j) for i != out, j != inn:
                    // column inn and row out are not written, so the
                    // elements are visited a column at a time (contiguous
                    // rows, the same fused multiply-add each)
                    let nr = wa.nr;
                    dcol[..m3].copy_from_slice(&wa.data[(inn - 1) * nr..(inn - 1) * nr + m3]);
                    for j in kr..=n3 {
                        if j == inn {
                            continue;
                        }
                        let w = wa[(out, j)];
                        let col = &mut wa.data[(j - 1) * nr..(j - 1) * nr + m3];
                        let (above, below) = col.split_at_mut(out - 1);
                        for (c, &d) in above.iter_mut().zip(&dcol[..out - 1]) {
                            *c = rfma(-d, w, *c);
                        }
                        for (c, &d) in below[1..].iter_mut().zip(&dcol[out..m3]) {
                            *c = rfma(-d, w, *c);
                        }
                    }
                    let pcol = &mut wa.data[(inn - 1) * nr..(inn - 1) * nr + m3];
                    let (above, below) = pcol.split_at_mut(out - 1);
                    for c in above.iter_mut().chain(below[1..].iter_mut()) {
                        *c = -*c / pivot;
                    }
                    wa[(out, inn)] = 1.0 / pivot;
                    let d = wa[(out, n4)];
                    wa[(out, n4)] = wa[(m4, inn)];
                    wa[(m4, inn)] = d;
                    kount += 1;
                    if !stage {
                        label = Label::L23055;
                        continue;
                    }
                    kl += 1;
                    for j in kr..=n4 {
                        let d = wa[(out, j)];
                        wa[(out, j)] = wa[(kount, j)];
                        wa[(kount, j)] = d;
                    }
                    label = Label::L20;
                }
                Label::L20 => {
                    if kount + kr == n1 {
                        label = Label::L23052;
                        continue;
                    }
                    label = Label::L30;
                }
                Label::L30 => {
                    let mut mx = -1.0f64;
                    for j in kr..=n {
                        if wa[(m4, j)].abs() <= n as f64 {
                            let d = wa[(m1, j)].abs();
                            if d > mx {
                                mx = d;
                                inn = j;
                            }
                        }
                    }
                    if wa[(m1, inn)] < 0.0 {
                        for i in 1..=m4 {
                            wa[(i, inn)] = -wa[(i, inn)];
                        }
                    }
                    label = Label::L23072;
                }
                Label::L23054 => {
                    if kr == 1 {
                        for j in 1..=n {
                            let d = wa[(m1, j)].abs();
                            if d <= toler || 2.0 - d <= toler {
                                ift = 1;
                                wa[(m2, nn + 1)] = 0.0;
                                break;
                            }
                        }
                    }
                    label = Label::L80;
                }
                Label::L80 => {
                    kount = 0;
                    let mut sum = 0.0f64;
                    if !lci2 {
                        for i in 1..kl {
                            let kk = wa[(i, n4)].abs() as usize;
                            x[kk] = wa[(i, n1)] * sign1(wa[(i, n4)]);
                        }
                    }
                    for i in 1..=n {
                        let kd = (wa[(m4, i)].abs() - n as f64) as usize;
                        dsol[(kd, lsol)] = rfma(wa[(m1, i)], 0.5, 1.0);
                        if wa[(m4, i)] < 0.0 {
                            dsol[(kd, lsol)] = 1.0 - dsol[(kd, lsol)];
                        }
                        if !lci2 {
                            sum = rfma(x[i], wa[(m5, i)], sum);
                            sol[(i + 3, lsol)] = x[i];
                            h[(i - 1) + (lsol - 1) * nn] = kd as i32;
                        }
                    }
                    for i in kl..=m {
                        let w = wa[(i, n4)];
                        let kd = (w.abs() - n as f64) as usize;
                        let cur = dsol[(kd, lsol)];
                        dsol[(kd, lsol)] = if w < 0.0 {
                            0.0
                        } else if w > 0.0 {
                            1.0
                        } else {
                            cur
                        };
                    }
                    if !lci2 {
                        sol[(1, lsol)] = smax;
                        sol[(2, lsol)] = sum;
                        sum = 0.0;
                        for j in kl..=m {
                            let d = wa[(j, n1)] * sign1(wa[(j, n4)]);
                            sum = rfma(rfma(sign1(d) - 1.0, half, smax), d, sum);
                        }
                        sol[(3, lsol)] = sum;
                        for i in 1..=m {
                            dsol[(i, lsol + 1)] = dsol[(i, lsol)];
                        }
                    }
                    if lci2 {
                        let mut a1 = 0.0f64;
                        for i in 1..=m {
                            a1 = rfma(a(i, idxcf), (dsol[(i, lsol)] + t) - 1.0, a1);
                        }
                        tn = a1 / (qn(idxcf) * t * (1.0 - t)).sqrt();
                        if tn.abs() < cutoff {
                            smax = if lup { big } else { -big };
                            for i in 1..kl {
                                let kk = wa[(i, n4)].abs() as usize;
                                let sg = sign1(wa[(i, n4)]);
                                sol[(kk, 1)] = wa[(i, n2)] * sg;
                                sol[(kk, 2)] = wa[(i, n3)] * sg / tnew;
                            }
                            // a1 and b1 of every observation, each the sum over
                            // j = 1..n of a(kk,l)*sol(j,1) (and sol(j,2)) in
                            // the order of j, accumulated a column at a time
                            // over a block of observations whose sums stay in
                            // registers until they are complete
                            coef.clear();
                            for j in 1..=n {
                                let l = if j >= idxcf { j + 1 } else { j };
                                coef.push(((l - 1) * m, sol[(j, 1)], sol[(j, 2)]));
                            }
                            let mut r0 = 0;
                            while r0 + SUM_BLOCK <= m {
                                let mut u = [0.0f64; SUM_BLOCK];
                                let mut v = [0.0f64; SUM_BLOCK];
                                for &(off, s1, s2) in &coef {
                                    let col: &[f64; SUM_BLOCK] = a_in
                                        [off + r0..off + r0 + SUM_BLOCK]
                                        .try_into()
                                        .expect("a block of SUM_BLOCK rows");
                                    for ((uu, vv), &c) in u.iter_mut().zip(v.iter_mut()).zip(col) {
                                        *uu = rfma(c, s1, *uu);
                                        *vv = rfma(c, s2, *vv);
                                    }
                                }
                                ya[r0..r0 + SUM_BLOCK].copy_from_slice(&u);
                                yb[r0..r0 + SUM_BLOCK].copy_from_slice(&v);
                                r0 += SUM_BLOCK;
                            }
                            let (y1, y2) = (&mut ya[r0..m], &mut yb[r0..m]);
                            y1.fill(0.0);
                            y2.fill(0.0);
                            for &(off, s1, s2) in &coef {
                                let col = &a_in[off + r0..off + m];
                                for ((uu, vv), &c) in y1.iter_mut().zip(y2.iter_mut()).zip(col) {
                                    *uu = rfma(c, s1, *uu);
                                    *vv = rfma(c, s2, *vv);
                                }
                            }
                            for i in kl..=m {
                                let kk = (wa[(i, n4)].abs() - n as f64) as usize;
                                let (a1, b1) = (ya[kk - 1], yb[kk - 1]);
                                let tnt = (b(kk) - a1) / (a(kk, idxcf) - b1);
                                // one branch on both comparisons: the first is a
                                // coin flip, both together are rare
                                let better = if lup {
                                    (tnt > tnew) & (tnt < smax)
                                } else {
                                    (tnt < tnew) & (tnt > smax)
                                };
                                if better {
                                    smax = tnt;
                                    out = i;
                                }
                            }
                            if lup {
                                told = tnew;
                                tnew = smax + toler;
                                ci[(3, idxcf)] = told - toler;
                                tnmat[(3, idxcf)] = tn;
                                if !(tnew < big - toler) {
                                    ci[(3, idxcf)] = big;
                                    ci[(4, idxcf)] = big;
                                    tnmat[(3, idxcf)] = tn;
                                    tnmat[(4, idxcf)] = tn;
                                    lup = false;
                                    label = Label::L70;
                                    continue;
                                }
                            } else {
                                told = tnew;
                                tnew = smax - toler;
                                ci[(2, idxcf)] = told + toler;
                                tnmat[(2, idxcf)] = tn;
                                if !(tnew > -big + toler) {
                                    ci[(2, idxcf)] = -big;
                                    ci[(1, idxcf)] = -big;
                                    tnmat[(2, idxcf)] = tn;
                                    tnmat[(1, idxcf)] = tn;
                                    lup = true;
                                    label = Label::L60;
                                    continue;
                                }
                            }
                            // columns n1, n2 and n3 are adjacent
                            let nr = wa.nr;
                            let cols = &mut wa.data[(n1 - 1) * nr..(n1 + 2) * nr];
                            let (c1, rest) = cols.split_at_mut(nr);
                            let (c2, c3) = rest.split_at_mut(nr);
                            for ((x1, &x2), x3) in
                                c1[..m].iter_mut().zip(&c2[..m]).zip(c3[..m].iter_mut())
                            {
                                *x3 = *x3 / told * tnew;
                                *x1 = x2 - *x3;
                            }
                            for j in kr..=n3 {
                                let d = wa[(out, j)];
                                wa[(m1, j)] = wa[(m1, j)] - d - d;
                                wa[(m2, j)] = wa[(m2, j)] - d - d;
                                wa[(out, j)] = -d;
                            }
                            wa[(out, n4)] = -wa[(out, n4)];
                            init = true;
                        } else if lup {
                            ci[(4, idxcf)] = tnew - toler;
                            tnmat[(4, idxcf)] = tn;
                            lup = false;
                            label = Label::L70;
                            continue;
                        } else {
                            ci[(1, idxcf)] = tnew + toler;
                            tnmat[(1, idxcf)] = tn;
                            lup = true;
                            label = Label::L60;
                            continue;
                        }
                    }
                    if iend && !lci2 {
                        label = Label::L40;
                        continue;
                    }
                    if !lci2 {
                        init = true;
                        lsol += 1;
                        cand.s[1..=m].fill(0);
                        for j in 1..=n {
                            x[j] = 0.0;
                        }
                        smax = 2.0;
                        for j in 1..=n {
                            let mut b1 = wa[(m3, j)];
                            let a1 = (-2.0 - wa[(m2, j)]) / b1;
                            b1 = -(wa[(m2, j)] / b1);
                            if a1 >= t && a1 < smax {
                                smax = a1;
                                dif = (b1 - a1) / 2.0;
                            }
                            if b1 > t && b1 < smax {
                                smax = b1;
                                dif = (b1 - a1) / 2.0;
                            }
                        }
                        let tnt = rfma(1.0 + dif.abs(), toler, smax);
                        if tnt >= t1 + toler {
                            iend = true;
                        }
                        t = tnt;
                        if iend {
                            t = t1;
                        }
                    }
                    label = Label::L23045;
                }
                Label::L23047 => {
                    wa[(m2, nn + 1)] = 2.0;
                    ift = 2;
                    label = Label::L50;
                }
                Label::L40 => {
                    if lsol > 2 {
                        sol[(1, 1)] = 0.0;
                        sol[(3, 1)] = 0.0;
                        sol[(1, lsol)] = 1.0;
                        sol[(3, lsol)] = 0.0;
                        for i in 1..=m {
                            dsol[(i, 1)] = 1.0;
                            dsol[(i, lsol)] = 0.0;
                            dsol[(i, lsol + 1)] = 0.0;
                        }
                    }
                    for i in 1..kl {
                        if wa[(i, n1)] < 0.0 {
                            for j in kr..=n4 {
                                wa[(i, j)] = -wa[(i, j)];
                            }
                        }
                    }
                    label = Label::L50;
                }
                Label::L50 => {
                    if !lci2 {
                        let mut sum = 0.0f64;
                        for i in kl..=m {
                            let kk = wa[(i, n4)].abs() as usize;
                            let d = wa[(i, n1)] * sign1(wa[(i, n4)]);
                            let sd = sign1(d);
                            sum = rfma(d * sd, rfma(sd, t - half, half), sum);
                            e[kk - n] = d;
                        }
                        wa[(m2, n2)] = kount as f64;
                        wa[(m1, n2)] = n1 as f64 - kr as f64;
                        wa[(m1, n1)] = sum;
                    }
                    if wa[(m2, nn + 1)] == 2.0 || !lci1 {
                        break;
                    }
                    if lci2 {
                        label = Label::L23016;
                        continue;
                    }
                    lci2 = true;
                    n = nn - 1;
                    n1 = n + 1;
                    n2 = n + 2;
                    n3 = n + 3;
                    n4 = n + 4;
                    label = Label::L60;
                }
                Label::L60 => {
                    idxcf += 1;
                    if idxcf > nn {
                        break;
                    }
                    label = Label::L70;
                }
                Label::L70 => {
                    if lup {
                        tnew = x[idxcf] + toler;
                        told = tnew;
                        ci[(3, idxcf)] = x[idxcf];
                        tnmat[(3, idxcf)] = 0.0;
                    } else {
                        tnew = x[idxcf] - toler;
                        told = tnew;
                        ci[(2, idxcf)] = x[idxcf];
                        tnmat[(2, idxcf)] = 0.0;
                    }
                    label = Label::L23016;
                }
            }
        }
        for i in 1..=m {
            dsol[(i, lsol)] = dsol[(i, lsol + 1)];
        }
    }
    let ci_out = if nn == 0 { Vec::new() } else { ci.data };
    let tn_out = if nn == 0 { Vec::new() } else { tnmat.data };
    RqbrOut {
        flag: ift,
        coef: x[1..].to_vec(),
        resid: e[1..].to_vec(),
        sol: sol.data,
        dsol: dsol.data,
        lsol: lsol as i32,
        h,
        ci: ci_out,
        tnmat: tn_out,
    }
}

type RqbrPy<'py> = (
    i32,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    i32,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// `rqbr_impl`: [`rqbr`] on the column-major `m x nn` design `a`; the
/// flag, coefficients, residuals, `sol`, `dsol`, `lsol`, `h`, `ci` and
/// `tnmat`, each array column-major.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn rqbr_impl<'py>(
    py: Python<'py>,
    a: PyReadonlyArray1<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    m: usize,
    nn: usize,
    t: f64,
    toler: f64,
    nsol: usize,
    ndsol: usize,
    qn: PyReadonlyArray1<'py, f64>,
    cutoff: f64,
    big: f64,
    lci1: bool,
) -> PyResult<RqbrPy<'py>> {
    let av: Vec<f64> = a.as_array().iter().copied().collect();
    let bv: Vec<f64> = b.as_array().iter().copied().collect();
    let qv: Vec<f64> = qn.as_array().iter().copied().collect();
    if av.len() != m * nn || bv.len() != m || qv.len() != nn {
        return Err(PyValueError::new_err("rqbr: inconsistent dimensions"));
    }
    let out = py
        .allow_threads(|| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                rqbr(
                    m, nn, &av, &bv, t, toler, nsol, ndsol, &qv, cutoff, big, lci1,
                )
            }))
        })
        .map_err(|_| PyValueError::new_err("rqbr: an index left the work arrays"))?;
    Ok((
        out.flag,
        out.coef.into_pyarray(py),
        out.resid.into_pyarray(py),
        out.sol.into_pyarray(py),
        out.dsol.into_pyarray(py),
        out.lsol,
        out.h.into_pyarray(py),
        out.ci.into_pyarray(py),
        out.tnmat.into_pyarray(py),
    ))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rqbr_impl, m)?)?;
    Ok(())
}
