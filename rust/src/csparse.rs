//! CXSparse's sparse QR as Matrix's `qr()` factors a `dgCMatrix`
//! (`dgCMatrix_orf`, `src/factor.c`): `cs_sqr` — a column ordering, the
//! elimination tree of `A'A` and the row permutation — then `cs_qr`'s
//! Householder factorization, for a real matrix (`cs_di_*`). A mechanical port
//! of the CXSparse Matrix 1.7-5 bundles (`src/SuiteSparse/CXSparse`).
//!
//! `cs_sqr` also runs `cs_post` and `cs_counts`, which only size `R`'s
//! allocation; they are not ported, and neither is `R` above its diagonal,
//! which `rankMatrix` does not read. Everything that decides a value is
//! upstream's statement by statement: the minimum-degree ordering of `A'A`
//! (`cs_amd` at `order = 3`), `cs_etree`, `cs_vcount`'s leftmost-row queues,
//! and each column's reflection.
//!
//! `cs_qr`'s column loop runs in two passes: its structure first — the
//! pattern of each column of `R` and `V`, which it finds from the elimination
//! tree and the patterns of earlier columns alone ([`pattern`]) — then its
//! arithmetic ([`numeric`]). Column `k` applies the reflections of earlier
//! columns in a fixed order and needs each only when it reaches it, so with
//! enough work the columns run concurrently, each with its own workspace and
//! each one's arithmetic exactly the sequential loop's.
//!
//! The arithmetic is Matrix.so's on arm64 (Apple clang `-O2`, read off its
//! `cs_di_happly` and `cs_di_house`): the two reductions, `tau += v*x` and
//! `s += x*x`, are interleaved by four as an in-order reduction once they have
//! four terms — the first `4 floor(len/4)` products rounded and added in
//! order, the rest fused ([`strict4`]) — and `x -= v*tau` is one fused
//! multiply-subtract. [`rfma`] is the fused step, split off arm64.
//!
//! `cs_amd` keeps `CS_INT` (`int`) arithmetic where it can wrap: the hash of a
//! node's adjacency and the `mark + lemax` test that resets the marks.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::nmath::util::rfma;
use crate::sparse::super_numeric::numeric_pool;

/// `CS_FLIP`.
#[inline]
fn flip(i: i64) -> i64 {
    -i - 2
}

/// A compressed-column `cs` (`nz == -1`). `nzmax` is upstream's, which
/// `cs_amd`'s garbage collection reads.
struct Cs {
    m: usize,
    n: usize,
    nzmax: usize,
    p: Vec<i64>,
    i: Vec<i64>,
    x: Option<Vec<f64>>,
}

impl Cs {
    /// `cs_spalloc (m, n, nzmax, values, 0)`.
    fn spalloc(m: usize, n: usize, nzmax: usize, values: bool) -> Cs {
        let nzmax = nzmax.max(1);
        Cs {
            m,
            n,
            nzmax,
            p: vec![0; n + 1],
            i: vec![0; nzmax],
            x: values.then(|| vec![0.0; nzmax]),
        }
    }

    /// `cs_sprealloc (A, nzmax)` on a compressed-column matrix.
    fn sprealloc(&mut self, nzmax: i64) {
        let nzmax = if nzmax <= 0 {
            self.p[self.n] as usize
        } else {
            nzmax as usize
        }
        .max(1);
        self.i.resize(nzmax, 0);
        if let Some(x) = self.x.as_mut() {
            x.resize(nzmax, 0.0);
        }
        self.nzmax = nzmax;
    }
}

/// `cs_cumsum`: `p[0..n]` the cumulative sum of `c`, copied back into `c`.
fn cumsum(p: &mut [i64], c: &mut [i64], n: usize) {
    let mut nz = 0i64;
    for i in 0..n {
        p[i] = nz;
        nz += c[i];
        c[i] = p[i];
    }
    p[n] = nz;
}

/// `cs_transpose`.
fn transpose(a: &Cs, values: bool) -> Cs {
    let (m, n) = (a.m, a.n);
    let mut c = Cs::spalloc(n, m, a.p[n] as usize, values && a.x.is_some());
    let mut w = vec![0i64; m];
    for p in 0..a.p[n] as usize {
        w[a.i[p] as usize] += 1;
    }
    cumsum(&mut c.p, &mut w, m);
    for j in 0..n {
        for p in a.p[j] as usize..a.p[j + 1] as usize {
            let q = w[a.i[p] as usize] as usize;
            w[a.i[p] as usize] += 1;
            c.i[q] = j as i64;
            if let (Some(cx), Some(ax)) = (c.x.as_mut(), a.x.as_ref()) {
                cx[q] = ax[p];
            }
        }
    }
    c
}

/// `cs_scatter` without values (`x == NULL`): append `A(:,j)`'s rows not yet
/// marked with `mark` to `ci`, from `nz`.
fn scatter_pattern(
    a: &Cs,
    j: usize,
    w: &mut [i64],
    mark: i64,
    ci: &mut Vec<i64>,
    nz: usize,
) -> usize {
    let mut nz = nz;
    for p in a.p[j] as usize..a.p[j + 1] as usize {
        let i = a.i[p] as usize;
        if w[i] < mark {
            w[i] = mark;
            if ci.len() <= nz {
                ci.resize(nz + 1, 0);
            }
            ci[nz] = i as i64;
            nz += 1;
        }
    }
    nz
}

/// `cs_multiply (A, B)` for two pattern matrices (`values` is false).
fn multiply_pattern(a: &Cs, b: &Cs) -> Cs {
    let (m, n) = (a.m, b.n);
    let mut w = vec![0i64; m];
    let mut c = Cs::spalloc(m, n, a.p[a.n] as usize + b.p[n] as usize, false);
    let mut nz = 0usize;
    for j in 0..n {
        c.p[j] = nz as i64;
        for p in b.p[j] as usize..b.p[j + 1] as usize {
            nz = scatter_pattern(a, b.i[p] as usize, &mut w, j as i64 + 1, &mut c.i, nz);
        }
    }
    c.p[n] = nz as i64;
    c.i.truncate(nz.max(1));
    c.sprealloc(0);
    c
}

/// `cs_fkeep (C, &cs_diag, NULL)` on a pattern matrix: drop the diagonal.
fn drop_diag(c: &mut Cs) {
    let n = c.n;
    let mut nz = 0usize;
    for j in 0..n {
        let mut p = c.p[j] as usize;
        c.p[j] = nz as i64;
        while p < c.p[j + 1] as usize {
            if c.i[p] != j as i64 {
                c.i[nz] = c.i[p];
                nz += 1;
            }
            p += 1;
        }
    }
    c.p[n] = nz as i64;
    c.sprealloc(0);
}

/// `cs_permute (A, NULL, q, 0)`: `A(:,q)`, pattern only.
fn permute_cols(a: &Cs, q: &[i64]) -> Cs {
    let n = a.n;
    let mut c = Cs::spalloc(a.m, n, a.p[n] as usize, false);
    let mut nz = 0usize;
    for k in 0..n {
        c.p[k] = nz as i64;
        let j = q[k] as usize;
        for t in a.p[j] as usize..a.p[j + 1] as usize {
            c.i[nz] = a.i[t];
            nz += 1;
        }
    }
    c.p[n] = nz as i64;
    c
}

/// `cs_tdfs`: postorder the tree rooted at `j`, from position `k`.
fn tdfs(
    j: i64,
    mut k: usize,
    head: &mut [i64],
    next: &[i64],
    post: &mut [i64],
    stack: &mut [i64],
) -> usize {
    let mut top: i64 = 0;
    stack[0] = j;
    while top >= 0 {
        let p = stack[top as usize];
        let i = head[p as usize];
        if i == -1 {
            top -= 1;
            post[k] = p;
            k += 1;
        } else {
            head[p as usize] = next[i as usize];
            top += 1;
            stack[top as usize] = i;
        }
    }
    k
}

/// `cs_wclear`.
fn wclear(mark: i32, lemax: i32, w: &mut [i64], n: usize) -> i32 {
    if mark < 2 || mark.wrapping_add(lemax) < 0 {
        for wk in w.iter_mut().take(n) {
            if *wk != 0 {
                *wk = 1;
            }
        }
        return 2;
    }
    mark
}

/// `cs_amd (3, A)`: the approximate minimum degree ordering of `A'A`.
fn amd_ata(a: &Cs) -> Vec<i64> {
    let n = a.n;
    let at = transpose(a, false);
    let dense = {
        let d = 16f64.max(10.0 * (n as f64).sqrt()) as i64;
        d.min(n as i64 - 2)
    };
    let mut c = multiply_pattern(&at, a);
    drop(at);
    drop_diag(&mut c);
    let mut cnz = c.p[n] as usize;
    let t = cnz as i64 + cnz as i64 / 5 + 2 * n as i64;
    c.sprealloc(t);
    let nzmax = c.nzmax;
    let (cp, ci) = (&mut c.p, &mut c.i);

    let np1 = n + 1;
    let mut pv = vec![0i64; np1];
    let mut len = vec![0i64; np1];
    let mut nv = vec![0i64; np1];
    let mut next = vec![0i64; np1];
    let mut head = vec![0i64; np1];
    let mut elen = vec![0i64; np1];
    let mut degree = vec![0i64; np1];
    let mut w = vec![0i64; np1];
    let mut hhead = vec![0i64; np1];
    let last = &mut pv;

    for k in 0..n {
        len[k] = cp[k + 1] - cp[k];
    }
    len[n] = 0;
    for i in 0..=n {
        head[i] = -1;
        last[i] = -1;
        next[i] = -1;
        hhead[i] = -1;
        nv[i] = 1;
        w[i] = 1;
        elen[i] = 0;
        degree[i] = len[i];
    }
    let mut lemax: i64 = 0;
    let mut mark = wclear(0, 0, &mut w, n);
    elen[n] = -2;
    cp[n] = -1;
    w[n] = 0;
    let mut nel: i64 = 0;
    for i in 0..n {
        let d = degree[i];
        if d == 0 {
            elen[i] = -2;
            nel += 1;
            cp[i] = -1;
            w[i] = 0;
        } else if d > dense {
            nv[i] = 0;
            elen[i] = -1;
            nel += 1;
            cp[i] = flip(n as i64);
            nv[n] += 1;
        } else {
            if head[d as usize] != -1 {
                last[head[d as usize] as usize] = i as i64;
            }
            next[i] = head[d as usize];
            head[d as usize] = i as i64;
        }
    }
    let mut mindeg: usize = 0;
    while nel < n as i64 {
        /* --- Select node of minimum approximate degree */
        let mut k: i64 = -1;
        while mindeg < n {
            k = head[mindeg];
            if k != -1 {
                break;
            }
            mindeg += 1;
        }
        let ku = k as usize;
        if next[ku] != -1 {
            last[next[ku] as usize] = -1;
        }
        head[mindeg] = next[ku];
        let elenk = elen[ku];
        let mut nvk = nv[ku];
        nel += nvk;
        /* --- Garbage collection */
        if elenk > 0 && cnz + mindeg >= nzmax {
            for j in 0..n {
                let p = cp[j];
                if p >= 0 {
                    cp[j] = ci[p as usize];
                    ci[p as usize] = flip(j as i64);
                }
            }
            let (mut q, mut p) = (0usize, 0usize);
            while p < cnz {
                let j = flip(ci[p]);
                p += 1;
                if j >= 0 {
                    let ju = j as usize;
                    ci[q] = cp[ju];
                    cp[ju] = q as i64;
                    q += 1;
                    for _ in 0..(len[ju] - 1).max(0) {
                        ci[q] = ci[p];
                        q += 1;
                        p += 1;
                    }
                }
            }
            cnz = q;
        }
        /* --- Construct new element */
        let mut dk: i64 = 0;
        nv[ku] = -nvk;
        let mut p = cp[ku] as usize;
        let pk1 = if elenk == 0 { p } else { cnz };
        let mut pk2 = pk1;
        for k1 in 1..=elenk + 1 {
            let (e, mut pj, ln);
            if k1 > elenk {
                e = k;
                pj = p;
                ln = len[ku] - elenk;
            } else {
                e = ci[p];
                p += 1;
                pj = cp[e as usize] as usize;
                ln = len[e as usize];
            }
            for _ in 1..=ln {
                let i = ci[pj] as usize;
                pj += 1;
                let nvi = nv[i];
                if nvi <= 0 {
                    continue;
                }
                dk += nvi;
                nv[i] = -nvi;
                ci[pk2] = i as i64;
                pk2 += 1;
                if next[i] != -1 {
                    last[next[i] as usize] = last[i];
                }
                if last[i] != -1 {
                    next[last[i] as usize] = next[i];
                } else {
                    head[degree[i] as usize] = next[i];
                }
            }
            if e != k {
                cp[e as usize] = flip(k);
                w[e as usize] = 0;
            }
        }
        if elenk != 0 {
            cnz = pk2;
        }
        degree[ku] = dk;
        cp[ku] = pk1 as i64;
        len[ku] = (pk2 - pk1) as i64;
        elen[ku] = -2;
        /* --- Find set differences */
        mark = wclear(mark, lemax as i32, &mut w, n);
        for pk in pk1..pk2 {
            let i = ci[pk] as usize;
            let eln = elen[i];
            if eln <= 0 {
                continue;
            }
            let nvi = -nv[i];
            let wnvi = mark as i64 - nvi;
            let start = cp[i];
            let mut pp = start;
            while pp <= start + eln - 1 {
                let e = ci[pp as usize] as usize;
                if w[e] >= mark as i64 {
                    w[e] -= nvi;
                } else if w[e] != 0 {
                    w[e] = degree[e] + wnvi;
                }
                pp += 1;
            }
        }
        /* --- Degree update */
        for pk in pk1..pk2 {
            let i = ci[pk] as usize;
            let p1 = cp[i];
            let p2 = p1 + elen[i] - 1;
            let mut pn = p1;
            let mut h: i32 = 0;
            let mut d: i64 = 0;
            let mut pp = p1;
            while pp <= p2 {
                let e = ci[pp as usize] as usize;
                if w[e] != 0 {
                    let dext = w[e] - mark as i64;
                    if dext > 0 {
                        d += dext;
                        ci[pn as usize] = e as i64;
                        pn += 1;
                        h = h.wrapping_add(e as i32);
                    } else {
                        cp[e] = flip(k);
                        w[e] = 0;
                    }
                }
                pp += 1;
            }
            elen[i] = pn - p1 + 1;
            let p3 = pn;
            let p4 = p1 + len[i];
            let mut pp = p2 + 1;
            while pp < p4 {
                let j = ci[pp as usize] as usize;
                pp += 1;
                let nvj = nv[j];
                if nvj <= 0 {
                    continue;
                }
                d += nvj;
                ci[pn as usize] = j as i64;
                pn += 1;
                h = h.wrapping_add(j as i32);
            }
            if d == 0 {
                cp[i] = flip(k);
                let nvi = -nv[i];
                dk -= nvi;
                nvk += nvi;
                nel += nvi;
                nv[i] = 0;
                elen[i] = -1;
            } else {
                degree[i] = degree[i].min(d);
                ci[pn as usize] = ci[p3 as usize];
                ci[p3 as usize] = ci[p1 as usize];
                ci[p1 as usize] = k;
                len[i] = pn - p1 + 1;
                let hh = (if h < 0 { h.wrapping_neg() } else { h }) % n as i32;
                let hu = hh as usize;
                next[i] = hhead[hu];
                hhead[hu] = i as i64;
                last[i] = hh as i64;
            }
        }
        degree[ku] = dk;
        lemax = lemax.max(dk);
        mark = wclear(mark.wrapping_add(lemax as i32), lemax as i32, &mut w, n);
        /* --- Supernode detection */
        for pk in pk1..pk2 {
            let mut i = ci[pk];
            if nv[i as usize] >= 0 {
                continue;
            }
            let h = last[i as usize] as usize;
            i = hhead[h];
            hhead[h] = -1;
            while i != -1 && next[i as usize] != -1 {
                let iu = i as usize;
                let ln = len[iu];
                let eln = elen[iu];
                let mut pp = cp[iu] + 1;
                while pp <= cp[iu] + ln - 1 {
                    w[ci[pp as usize] as usize] = mark as i64;
                    pp += 1;
                }
                let mut jlast = i;
                let mut j = next[iu];
                while j != -1 {
                    let ju = j as usize;
                    let mut ok = len[ju] == ln && elen[ju] == eln;
                    let mut pp = cp[ju] + 1;
                    while ok && pp <= cp[ju] + ln - 1 {
                        if w[ci[pp as usize] as usize] != mark as i64 {
                            ok = false;
                        }
                        pp += 1;
                    }
                    if ok {
                        cp[ju] = flip(i);
                        nv[iu] += nv[ju];
                        nv[ju] = 0;
                        elen[ju] = -1;
                        j = next[ju];
                        next[jlast as usize] = j;
                    } else {
                        jlast = j;
                        j = next[ju];
                    }
                }
                i = next[iu];
                mark = mark.wrapping_add(1);
            }
        }
        /* --- Finalize new element */
        let mut p = pk1;
        for pk in pk1..pk2 {
            let i = ci[pk] as usize;
            let nvi = -nv[i];
            if nvi <= 0 {
                continue;
            }
            nv[i] = nvi;
            let mut d = degree[i] + dk - nvi;
            d = d.min(n as i64 - nel - nvi);
            let du = d as usize;
            if head[du] != -1 {
                last[head[du] as usize] = i as i64;
            }
            next[i] = head[du];
            last[i] = -1;
            head[du] = i as i64;
            mindeg = mindeg.min(du);
            degree[i] = d;
            ci[p] = i as i64;
            p += 1;
        }
        nv[ku] = nvk;
        len[ku] = (p - pk1) as i64;
        if len[ku] == 0 {
            cp[ku] = -1;
            w[ku] = 0;
        }
        if elenk != 0 {
            cnz = p;
        }
    }
    /* --- Postordering */
    for cpi in cp.iter_mut().take(n) {
        *cpi = flip(*cpi);
    }
    for hj in head.iter_mut() {
        *hj = -1;
    }
    for j in (0..=n).rev() {
        if nv[j] > 0 {
            continue;
        }
        let parent = cp[j] as usize;
        next[j] = head[parent];
        head[parent] = j as i64;
    }
    for e in (0..=n).rev() {
        if nv[e] <= 0 {
            continue;
        }
        if cp[e] != -1 {
            let parent = cp[e] as usize;
            next[e] = head[parent];
            head[parent] = e as i64;
        }
    }
    let mut k = 0usize;
    for i in 0..=n {
        if cp[i] == -1 {
            k = tdfs(i as i64, k, &mut head, &next, &mut pv, &mut w);
        }
    }
    pv
}

/// `cs_etree (A, 1)`: the elimination tree of `A'A`.
fn etree_ata(a: &Cs) -> Vec<i64> {
    let (m, n) = (a.m, a.n);
    let mut parent = vec![0i64; n];
    let mut ancestor = vec![0i64; n];
    let mut prev = vec![-1i64; m];
    for k in 0..n {
        parent[k] = -1;
        ancestor[k] = -1;
        for p in a.p[k] as usize..a.p[k + 1] as usize {
            let mut i = prev[a.i[p] as usize];
            while i != -1 && i < k as i64 {
                let inext = ancestor[i as usize];
                ancestor[i as usize] = k as i64;
                if inext == -1 {
                    parent[i as usize] = k as i64;
                }
                i = inext;
            }
            prev[a.i[p] as usize] = k as i64;
        }
    }
    parent
}

/// `cs_sqr`'s symbolic analysis for QR.
struct Css {
    q: Option<Vec<i64>>,
    parent: Vec<i64>,
    pinv: Vec<i64>,
    leftmost: Vec<i64>,
    m2: usize,
}

/// `cs_vcount`: `pinv`, `leftmost` and `m2` from `C = A(:,q)` and its tree.
fn vcount(a: &Cs, parent: &[i64]) -> (Vec<i64>, Vec<i64>, usize) {
    let (m, n) = (a.m, a.n);
    let mut pinv = vec![0i64; m + n];
    let mut leftmost = vec![-1i64; m];
    let mut next = vec![0i64; m];
    let mut head = vec![-1i64; n];
    let mut tail = vec![-1i64; n];
    let mut nque = vec![0i64; n];
    for k in (0..n).rev() {
        for p in a.p[k] as usize..a.p[k + 1] as usize {
            leftmost[a.i[p] as usize] = k as i64;
        }
    }
    for i in (0..m).rev() {
        pinv[i] = -1;
        let k = leftmost[i];
        if k == -1 {
            continue;
        }
        let ku = k as usize;
        if nque[ku] == 0 {
            tail[ku] = i as i64;
        }
        nque[ku] += 1;
        next[i] = head[ku];
        head[ku] = i as i64;
    }
    let mut m2 = m;
    let mut k = 0usize;
    while k < n {
        let mut i = head[k];
        if i < 0 {
            i = m2 as i64;
            m2 += 1;
        }
        pinv[i as usize] = k as i64;
        nque[k] -= 1;
        if nque[k] <= 0 {
            k += 1;
            continue;
        }
        let pa = parent[k];
        if pa != -1 {
            let pa = pa as usize;
            if nque[pa] == 0 {
                tail[pa] = tail[k];
            }
            next[tail[k] as usize] = head[pa];
            head[pa] = next[i as usize];
            nque[pa] += nque[k];
        }
        k += 1;
    }
    let mut k = n as i64;
    for pi in pinv.iter_mut().take(m) {
        if *pi < 0 {
            *pi = k;
            k += 1;
        }
    }
    (pinv, leftmost, m2)
}

/// `cs_sqr (order, A, 1)` for `order` 0 (natural) or 3 (`A'A`).
fn sqr(order: i32, a: &Cs) -> Css {
    let n = a.n;
    let q = (order == 3).then(|| {
        let mut p = amd_ata(a);
        p.truncate(n);
        p
    });
    let permuted;
    let c = match &q {
        Some(q) => {
            permuted = permute_cols(a, q);
            &permuted
        }
        None => a,
    };
    let parent = etree_ata(c);
    let (pinv, leftmost, m2) = vcount(c, &parent);
    Css {
        q,
        parent,
        pinv,
        leftmost,
        m2,
    }
}

/// `s = 0; for (k < len) s += a(k)*b(k)` as clang interleaves it by four:
/// with four or more terms the first `4 floor(len/4)` products are rounded and
/// added in order, unfused; the rest are fused.
#[inline]
fn strict4(len: usize, mut term: impl FnMut(usize) -> (f64, f64)) -> f64 {
    let nv = if len >= 4 { len - len % 4 } else { 0 };
    let mut s = 0.0f64;
    for k in 0..nv {
        let (a, b) = term(k);
        s += a * b;
    }
    for k in nv..len {
        let (a, b) = term(k);
        s = rfma(a, b, s);
    }
    s
}

/// `cs_happly (V, i, beta, x)` on the column of `V` held in `vi`, `vx`:
/// `x -= v (beta (v'x))`, the dot product ordered as [`strict4`] and each
/// update one fused multiply-subtract.
///
/// Every row index in `vi` is below `x.len()`: [`qr`] checks the row
/// permutation it takes them from.
#[inline(always)]
fn happly(vi: &[u32], vx: &[f64], beta: f64, x: &mut [f64]) {
    let len = vi.len();
    let vx = &vx[..len];
    debug_assert!(vi.iter().all(|&r| (r as usize) < x.len()));
    let nv = if len >= 4 { len - len % 4 } else { 0 };
    let mut tau = 0.0f64;
    // SAFETY: the row indices are below x.len() (above).
    unsafe {
        for q in 0..nv {
            tau += vx[q] * *x.get_unchecked(vi[q] as usize);
        }
        for q in nv..len {
            tau = rfma(vx[q], *x.get_unchecked(vi[q] as usize), tau);
        }
        tau *= beta;
        for q in 0..len {
            let xr = x.get_unchecked_mut(vi[q] as usize);
            *xr = rfma(-vx[q], tau, *xr);
        }
    }
}

/// `cs_house`: overwrite `x` with the Householder vector, return `-s`.
fn house(x: &mut [f64], beta: &mut f64) -> f64 {
    let mut s = strict4(x.len(), |k| (x[k], x[k]));
    s = s.sqrt();
    if s == 0.0 {
        *beta = 0.0;
        x[0] = 1.0;
    } else {
        if x[0] != 0.0 {
            s *= x[0] / x[0].abs();
        }
        x[0] += s;
        *beta = 1.0 / (s * x[0]);
    }
    -s
}

/// `cs_qr`'s result, as `dgCMatrix_orf` keeps it.
pub(crate) struct Qr {
    /// The column ordering (`S->q`), empty at `order = 0`.
    pub q: Vec<i64>,
    /// `cs_pinv (S->pinv, S->m2)`: Matrix's `p` slot.
    pub p: Vec<i64>,
    /// `S->m2`, the rows of `V` and `R`.
    pub m2: usize,
    /// `R(k,k)`, column by column.
    pub rdiag: Vec<f64>,
    /// `N->B`.
    pub beta: Vec<f64>,
}

/// The structure of `cs_qr`'s factorization, found ahead of its values:
/// the row pattern of `V` column by column (`vp`, `vi`) in the order `cs_qr`
/// inserts it, and the reflections `cs_qr` applies to each column (`rp`, `rs`:
/// the pattern of `R(:,k)` above its diagonal) in the order it applies them.
/// `work` counts the multiply-adds of those applications.
struct Pattern {
    vp: Vec<usize>,
    vi: Vec<u32>,
    rp: Vec<usize>,
    rs: Vec<u32>,
    work: f64,
}

/// `cs_qr`'s column loop without its arithmetic: the climb up the
/// elimination tree that finds `R(:,k)`'s pattern, and `V(:,k)`'s pattern
/// from `A(:,col)` and `cs_scatter` of the columns whose parent is `k`.
fn pattern(a: &Cs, s: &Css) -> Pattern {
    let (n, m2) = (a.n, s.m2);
    let (parent, pinv, leftmost) = (&s.parent, &s.pinv, &s.leftmost);
    let mut w = vec![-1i64; m2];
    let mut stack = vec![0i64; n];
    let mut vp = vec![0usize; n + 1];
    let mut vi: Vec<u32> = Vec::new();
    let mut rp = vec![0usize; n + 1];
    let mut rs: Vec<u32> = Vec::new();
    let mut work = 0.0f64;
    for k in 0..n {
        vp[k] = vi.len();
        rp[k] = rs.len();
        w[k] = k as i64;
        vi.push(k as u32);
        let mut top = n;
        let col = s.q.as_ref().map_or(k, |q| q[k] as usize);
        for p in a.p[col] as usize..a.p[col + 1] as usize {
            let mut i = leftmost[a.i[p] as usize];
            let mut len = 0usize;
            while w[i as usize] != k as i64 {
                stack[len] = i;
                len += 1;
                w[i as usize] = k as i64;
                i = parent[i as usize];
            }
            while len > 0 {
                top -= 1;
                len -= 1;
                stack[top] = stack[len];
            }
            let i = pinv[a.i[p] as usize] as usize;
            if i > k && w[i] < k as i64 {
                vi.push(i as u32);
                w[i] = k as i64;
            }
        }
        for &i in &stack[top..n] {
            let i = i as usize;
            rs.push(i as u32);
            let (va, vb) = (vp[i], vp[i + 1]);
            work += (vb - va) as f64;
            if parent[i] == k as i64 {
                /* cs_scatter (V, i, 0, w, NULL, k, V, vnz) */
                for q in va..vb {
                    let r = vi[q];
                    if w[r as usize] < k as i64 {
                        w[r as usize] = k as i64;
                        vi.push(r);
                    }
                }
            }
        }
        vp[k + 1] = vi.len();
    }
    rp[n] = rs.len();
    Pattern {
        vp,
        vi,
        rp,
        rs,
        work,
    }
}

/// Column `k` of `cs_qr`'s arithmetic on the workspace `x`, zero on entry and
/// on return: `x = A(:,col)` scattered by `pinv`, then each reflection of
/// `R(:,k)`'s pattern applied in `cs_qr`'s order (`get(i)` gives `V(:,i)`'s
/// values and `beta(i)`) with `x(i)` zeroed after it, then `V(:,k)` gathered
/// into `vk` and its own reflection formed. Returns `(R(k,k), beta(k))`.
#[inline(always)]
fn column<'v>(
    k: usize,
    a: &Cs,
    s: &Css,
    pat: &Pattern,
    x: &mut [f64],
    vk: &mut [f64],
    get: impl Fn(usize) -> (&'v [f64], f64),
) -> (f64, f64) {
    let ax = a.x.as_ref().unwrap();
    let col = s.q.as_ref().map_or(k, |q| q[k] as usize);
    for p in a.p[col] as usize..a.p[col + 1] as usize {
        x[s.pinv[a.i[p] as usize] as usize] = ax[p];
    }
    for &i in &pat.rs[pat.rp[k]..pat.rp[k + 1]] {
        let i = i as usize;
        let (vxi, bi) = get(i);
        happly(&pat.vi[pat.vp[i]..pat.vp[i + 1]], vxi, bi, x);
        x[i] = 0.0;
    }
    for (v, &r) in vk.iter_mut().zip(&pat.vi[pat.vp[k]..pat.vp[k + 1]]) {
        *v = x[r as usize];
        x[r as usize] = 0.0;
    }
    let mut beta = 0.0;
    let rkk = house(vk, &mut beta);
    (rkk, beta)
}

/// Below this many multiply-adds the columns run one after another: the
/// workers' start-up costs more than they save.
const PAR_MIN_WORK: f64 = 5.0e4;

/// How many workers [`numeric`] runs for a factorization of `work`
/// multiply-adds: the performance cores (`numeric_pool`), else the global
/// pool's threads, once there is enough work.
fn workers_for(work: f64) -> usize {
    if work < PAR_MIN_WORK {
        return 1;
    }
    numeric_pool().map_or_else(rayon::current_num_threads, |p| p.current_num_threads())
}

/// Where `numeric` writes, shared by its workers: each writes only the
/// columns it claimed, and reads only columns marked done.
struct Out {
    vx: *mut f64,
    beta: *mut f64,
    rdiag: *mut f64,
}
// SAFETY: the workers' writes are to disjoint columns, and a column is read
// only after its writer has released it (`numeric`).
unsafe impl Sync for Out {}

/// `cs_qr`'s arithmetic: `(R(k,k), beta(k))` for every column. A column
/// reads only the columns of its pattern, which come before it, so with two
/// or more `workers` the columns run concurrently: workers claim columns in
/// order, and each waits for a column of its pattern only when it reaches
/// that column's reflection. Every column's arithmetic is the sequential
/// loop's, operation for operation, so the result does not depend on
/// `workers`.
fn numeric(a: &Cs, s: &Css, pat: &Pattern, workers: usize) -> (Vec<f64>, Vec<f64>) {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let n = a.n;
    let mut vx = vec![0.0f64; pat.vi.len()];
    let mut beta = vec![0.0f64; n];
    let mut rdiag = vec![0.0f64; n];
    if workers < 2 {
        let mut x = vec![0.0f64; s.m2];
        for k in 0..n {
            let (prev, rest) = vx.split_at_mut(pat.vp[k]);
            let vk = &mut rest[..pat.vp[k + 1] - pat.vp[k]];
            let (prev, bprev): (&[f64], &[f64]) = (prev, &beta[..k]);
            let (rkk, bk) = column(k, a, s, pat, &mut x, vk, |i| {
                (&prev[pat.vp[i]..pat.vp[i + 1]], bprev[i])
            });
            rdiag[k] = rkk;
            beta[k] = bk;
        }
        return (rdiag, beta);
    }
    let done: Vec<AtomicBool> = (0..n).map(|_| AtomicBool::new(false)).collect();
    let next = AtomicUsize::new(0);
    let out = Out {
        vx: vx.as_mut_ptr(),
        beta: beta.as_mut_ptr(),
        rdiag: rdiag.as_mut_ptr(),
    };
    let (out, done, next) = (&out, &done, &next);
    let run = || {
        rayon::scope(|sc| {
            for _ in 0..workers {
                sc.spawn(|_| {
                    let mut x = vec![0.0f64; s.m2];
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        if k >= n {
                            break;
                        }
                        let (va, vb) = (pat.vp[k], pat.vp[k + 1]);
                        // SAFETY: column k is this worker's alone.
                        let vk = unsafe { std::slice::from_raw_parts_mut(out.vx.add(va), vb - va) };
                        let (rkk, bk) = column(k, a, s, pat, &mut x, vk, |i| {
                            let mut spins = 0u32;
                            while !done[i].load(Ordering::Acquire) {
                                spins += 1;
                                if spins < 1 << 12 {
                                    std::hint::spin_loop();
                                } else {
                                    std::thread::yield_now();
                                }
                            }
                            // SAFETY: column i is done: written once, never again.
                            unsafe {
                                (
                                    std::slice::from_raw_parts(
                                        out.vx.add(pat.vp[i]),
                                        pat.vp[i + 1] - pat.vp[i],
                                    ),
                                    *out.beta.add(i),
                                )
                            }
                        });
                        // SAFETY: column k is this worker's alone.
                        unsafe {
                            *out.rdiag.add(k) = rkk;
                            *out.beta.add(k) = bk;
                        }
                        done[k].store(true, Ordering::Release);
                    }
                });
            }
        });
    };
    match numeric_pool() {
        Some(p) => p.install(run),
        None => run(),
    }
    (rdiag, beta)
}

/// `dgCMatrix_orf`'s `cs_sqr (order, A, 1)` and `cs_qr (A, S)` on the
/// `m`-by-`n` compressed-column `(ap, ai, ax)`, `m >= n`, its row indices
/// increasing within each column as a `dgCMatrix`'s are.
pub(crate) fn qr(
    m: usize,
    n: usize,
    ap: &[i64],
    ai: &[i64],
    ax: &[f64],
    order: i32,
) -> Result<Qr, String> {
    if m < n {
        return Err(format!(
            "QR factorization of m-by-n matrix requires m >= n (m = {m}, n = {n})"
        ));
    }
    if ap.len() != n + 1 || ap[0] != 0 || ap.windows(2).any(|w| w[1] < w[0]) {
        return Err("invalid column pointers".into());
    }
    let nnz = ap[n] as usize;
    if ai.len() < nnz || ax.len() < nnz || ai[..nnz].iter().any(|&i| i < 0 || i as usize >= m) {
        return Err("invalid row indices or values".into());
    }
    if (0..n).any(|j| {
        ai[ap[j] as usize..ap[j + 1] as usize]
            .windows(2)
            .any(|w| w[1] <= w[0])
    }) {
        return Err("row indices not increasing within a column".into());
    }
    let a = Cs {
        m,
        n,
        nzmax: nnz.max(1),
        p: ap.to_vec(),
        i: ai[..nnz].to_vec(),
        x: Some(ax[..nnz].to_vec()),
    };
    let s = sqr(order, &a);
    let m2 = s.m2;
    if m2 > u32::MAX as usize || s.pinv[..m].iter().any(|&r| r < 0 || r as usize >= m2) {
        return Err("row permutation out of range".into());
    }
    let pat = pattern(&a, &s);
    let (rdiag, beta) = numeric(&a, &s, &pat, workers_for(pat.work));
    /* cs_pinv (S->pinv, S->m2) */
    let mut p = vec![0i64; m2];
    for (k, &pk) in s.pinv.iter().take(m2).enumerate() {
        p[pk as usize] = k as i64;
    }
    Ok(Qr {
        q: s.q.unwrap_or_default(),
        p,
        m2,
        rdiag,
        beta,
    })
}

#[pyfunction]
#[pyo3(signature = (m, n, ap, ai, ax, order = 3))]
#[allow(clippy::type_complexity)]
fn cs_qr<'py>(
    py: Python<'py>,
    m: usize,
    n: usize,
    ap: PyReadonlyArray1<'_, i64>,
    ai: PyReadonlyArray1<'_, i64>,
    ax: PyReadonlyArray1<'_, f64>,
    order: i32,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    usize,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    if order != 0 && order != 3 {
        return Err(PyValueError::new_err("cs_qr: order must be 0 or 3"));
    }
    let (ap, ai, ax) = (ap.as_slice()?, ai.as_slice()?, ax.as_slice()?);
    let r = py
        .allow_threads(|| qr(m, n, ap, ai, ax, order))
        .map_err(|e| PyValueError::new_err(format!("cs_qr: {e}")))?;
    Ok((
        r.q.into_pyarray(py),
        r.p.into_pyarray(py),
        r.m2,
        r.rdiag.into_pyarray(py),
        r.beta.into_pyarray(py),
    ))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(cs_qr, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The random-intercept-and-slope by random-intercept design of a
    /// crossed mixed model: `n` rows, levels drawn by a fixed LCG.
    fn crossed(n: usize, k1: usize, k2: usize) -> Cs {
        let mut st = 0x2545_f491_4f6c_dd1du64;
        let mut draw = || {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            st >> 33
        };
        let rows: Vec<(usize, usize, f64)> = (0..n)
            .map(|_| {
                let (g1, g2) = (draw() as usize % k1, draw() as usize % k2);
                (g1, g2, (draw() % 2001) as f64 / 1000.0 - 1.0)
            })
            .collect();
        let ncol = 2 * k1 + k2;
        let mut cols: Vec<Vec<(i64, f64)>> = vec![Vec::new(); ncol];
        for (r, &(g1, g2, x)) in rows.iter().enumerate() {
            cols[g1].push((r as i64, 1.0));
            cols[k1 + g1].push((r as i64, x));
            cols[2 * k1 + g2].push((r as i64, 1.0));
        }
        let (mut p, mut i, mut v) = (vec![0i64], Vec::new(), Vec::new());
        for c in cols {
            for (r, x) in c {
                i.push(r);
                v.push(x);
            }
            p.push(i.len() as i64);
        }
        Cs {
            m: n,
            n: ncol,
            nzmax: i.len(),
            p,
            i,
            x: Some(v),
        }
    }

    #[test]
    fn columns_in_parallel_are_the_sequential_columns() {
        let a = crossed(3000, 40, 40);
        let s = sqr(3, &a);
        let pat = pattern(&a, &s);
        assert!(pat.work > PAR_MIN_WORK);
        let (r1, b1) = numeric(&a, &s, &pat, 1);
        for workers in [2, 4, 7] {
            let (r, b) = numeric(&a, &s, &pat, workers);
            assert!(r.iter().zip(&r1).all(|(x, y)| x.to_bits() == y.to_bits()));
            assert!(b.iter().zip(&b1).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
    }
}
