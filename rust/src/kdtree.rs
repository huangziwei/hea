//! mgcv's kd tree and k nearest neighbours (sparse-smooth.c): `k_order`,
//! `kd_tree`, `which_box`, `update_heap`, `box_dist`, `ijdist` and
//! `k_nn_work`, which `nearest()` (sparse.r:129) reaches through `k_nn`.
//!
//! Each point's neighbours come back in the order of the distance heap
//! `k_nn_work` leaves them in (the farthest of the `k` first), not sorted.
//! Distances accumulate one `rfma` per coordinate, as clang compiles
//! `dist += x*x` in `ijdist` and `box_dist`. Python twin:
//! `hea/models/_kdtree.py`.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;

use crate::nmath::util::rfma;

const HUGE: f64 = 1e100;

/// `k_order`: permute `ind` so `x[ind[k]]` is the `k`th smallest, those
/// before it no larger and those after no smaller.
fn k_order(k: isize, ind: &mut [usize], x: &[f64]) {
    let n = ind.len() as isize;
    let (mut l, mut r): (isize, isize) = (0, n - 1);
    let at = |ind: &[usize], i: isize| x[ind[i as usize]];
    loop {
        if r > l + 1 {
            let m = (l + r) / 2;
            ind.swap((l + 1) as usize, m as usize);
            if at(ind, l) > at(ind, r) {
                ind.swap(r as usize, l as usize);
            }
            if at(ind, l) > at(ind, l + 1) {
                ind.swap(l as usize, (l + 1) as usize);
            } else if at(ind, l + 1) > at(ind, r) {
                ind.swap((l + 1) as usize, r as usize);
            }
            let ip = ind[(l + 1) as usize];
            let xp = x[ip];
            let mut ri = r;
            let mut li = l + 1;
            loop {
                li += 1;
                ri -= 1;
                while at(ind, li) < xp {
                    li += 1;
                }
                while at(ind, ri) > xp {
                    ri -= 1;
                }
                if ri < li {
                    break;
                }
                ind.swap(ri as usize, li as usize);
            }
            ind[(l + 1) as usize] = ind[ri as usize];
            ind[ri as usize] = ip;
            if ri >= k {
                r = ri - 1;
            }
            if ri <= k {
                l = li;
            }
        } else {
            if r == l + 1 && at(ind, r) < at(ind, l) {
                ind.swap(r as usize, l as usize);
            }
            return;
        }
    }
}

/// `kd_tree`'s boxes: bounds `lo`/`hi` (`d` per box), `parent`, `child1`,
/// `child2`, and the range `ind[p0..=p1]` of the points each holds.
struct KdTree {
    ind: Vec<usize>,
    rind: Vec<usize>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    parent: Vec<usize>,
    child1: Vec<usize>,
    child2: Vec<usize>,
    p0: Vec<usize>,
    p1: Vec<usize>,
    d: usize,
}

impl KdTree {
    /// `kd_tree` on the `n` points whose `d` coordinates are the columns of
    /// the column-major `xc`.
    fn new(xc: &[f64], n: usize, d: usize) -> Self {
        let mut ind: Vec<usize> = (0..n).collect();
        let mut m = 2usize;
        while m < n {
            m *= 2;
        }
        let nb = (n * 2 - m / 2 - 1).min(m - 1).max(1);
        let mut lo = vec![0.0; nb * d];
        let mut hi = vec![0.0; nb * d];
        let mut parent = vec![0usize; nb];
        let mut child1 = vec![0usize; nb];
        let mut child2 = vec![0usize; nb];
        let mut p0 = vec![0usize; nb];
        let mut p1 = vec![0usize; nb];
        for j in 0..d {
            lo[j] = -HUGE;
            hi[j] = HUGE;
        }
        p1[0] = n - 1;
        let mut todo = [0usize; 50];
        let mut todo_d = [0usize; 50];
        let mut item: isize = 0;
        let mut bi = 0usize;
        while item >= 0 {
            let b = todo[item as usize];
            let dim = todo_d[item as usize];
            let (b0, b1) = (p0[b], p1[b]);
            let npt = b1 - b0 + 1;
            let x = &xc[dim * n..(dim + 1) * n];
            let k = (npt - 1) / 2;
            k_order(k as isize, &mut ind[b0..b0 + npt], x);
            item -= 1;
            let split = x[ind[b0 + k]];
            let next_d = if dim + 1 < d { dim + 1 } else { 0 };
            bi += 1;
            child1[b] = bi;
            lo.copy_within(b * d..(b + 1) * d, bi * d);
            hi.copy_within(b * d..(b + 1) * d, bi * d);
            hi[bi * d + dim] = split;
            parent[bi] = b;
            p0[bi] = b0;
            p1[bi] = b0 + k;
            if k > 1 {
                item += 1;
                todo[item as usize] = bi;
                todo_d[item as usize] = next_d;
            }
            bi += 1;
            child2[b] = bi;
            lo.copy_within(b * d..(b + 1) * d, bi * d);
            hi.copy_within(b * d..(b + 1) * d, bi * d);
            lo[bi * d + dim] = split;
            parent[bi] = b;
            p1[bi] = b1;
            p0[bi] = b0 + k + 1;
            if npt - k > 3 {
                item += 1;
                todo[item as usize] = bi;
                todo_d[item as usize] = next_d;
            }
        }
        let mut rind = vec![0usize; n];
        for (i, &j) in ind.iter().enumerate() {
            rind[j] = i;
        }
        KdTree {
            ind,
            rind,
            lo,
            hi,
            parent,
            child1,
            child2,
            p0,
            p1,
            d,
        }
    }

    /// `which_box`: the smallest box holding point `j`.
    fn which_box(&self, j: usize) -> usize {
        let i = self.rind[j];
        let mut bi = 0usize;
        while self.child1[bi] != 0 {
            let b1 = self.child1[bi];
            bi = if self.p1[b1] >= i {
                b1
            } else {
                self.child2[bi]
            };
        }
        bi
    }

    /// `box_dist`: distance from point `x` to box `b`.
    fn box_dist(&self, b: usize, x: &[f64]) -> f64 {
        let lo = &self.lo[b * self.d..(b + 1) * self.d];
        let hi = &self.hi[b * self.d..(b + 1) * self.d];
        let mut d2 = 0.0;
        for j in 0..self.d {
            if x[j] < lo[j] {
                let z = x[j] - lo[j];
                d2 = rfma(z, z, d2);
            }
            if x[j] > hi[j] {
                let z = x[j] - hi[j];
                d2 = rfma(z, z, d2);
            }
        }
        d2.sqrt()
    }
}

/// `update_heap`: sift `h[0]` down the max-heap `h`, moving `ind` with it.
fn update_heap(h: &mut [f64], ind: &mut [usize]) {
    let n = h.len();
    let h0 = h[0];
    let ind0 = ind[0];
    let mut i0 = 0usize;
    let mut i = 1usize;
    while i < n {
        if i < n - 1 && h[i] < h[i + 1] {
            i += 1;
        }
        if h0 > h[i] {
            break;
        }
        h[i0] = h[i];
        ind[i0] = ind[i];
        i0 = i;
        i = 2 * i + 1;
    }
    h[i0] = h0;
    ind[i0] = ind0;
}

/// `ijdist`: Euclidean distance between rows `i` and `j` of the row-major
/// `xr` (`d` coordinates per row).
fn ijdist(xr: &[f64], d: usize, i: usize, j: usize) -> f64 {
    let mut dist = 0.0;
    for (a, b) in xr[i * d..(i + 1) * d].iter().zip(&xr[j * d..(j + 1) * d]) {
        let x = a - b;
        dist = rfma(x, x, dist);
    }
    dist.sqrt()
}

/// `k_nn_work` for point `i`: its `k` nearest other points and their
/// distances, in heap order.
fn k_nn_point(kd: &KdTree, xr: &[f64], i: usize, dk: &mut [f64], ik: &mut [usize]) {
    let d = kd.d;
    let k = dk.len();
    let x = &xr[i * d..(i + 1) * d];
    dk.fill(HUGE);
    ik.fill(0);
    let mut bi = kd.which_box(i);
    while kd.p1[bi] - kd.p0[bi] < k {
        bi = kd.parent[bi];
    }
    for j in kd.p0[bi]..=kd.p1[bi] {
        let pj = kd.ind[j];
        if pj != i {
            let dij = ijdist(xr, d, i, pj);
            if dij < dk[0] {
                dk[0] = dij;
                ik[0] = pj;
                if k > 1 {
                    update_heap(dk, ik);
                }
            }
        }
    }
    let mut todo = [0usize; 100];
    let mut item: isize = 0;
    let bii = bi;
    while item >= 0 {
        if todo[item as usize] == bii {
            item -= 1;
            continue;
        }
        let b = todo[item as usize];
        item -= 1;
        if kd.box_dist(b, x) < dk[0] {
            if kd.child1[b] != 0 {
                item += 1;
                todo[item as usize] = kd.child1[b];
                item += 1;
                todo[item as usize] = kd.child2[b];
            } else {
                for j in kd.p0[b]..=kd.p1[b] {
                    let pj = kd.ind[j];
                    let dij = ijdist(xr, d, i, pj);
                    if dij < dk[0] {
                        dk[0] = dij;
                        ik[0] = pj;
                        if k > 1 {
                            update_heap(dk, ik);
                        }
                    }
                }
            }
        }
    }
}

/// mgcv's `k_nn` without areas: for each row of `x` (n by d) the 0-based
/// rows of its `k` nearest other rows and their distances, each n by k, in
/// heap order. Points are searched independently, so large sets are split
/// over threads.
#[pyfunction]
fn k_nn<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    k: usize,
) -> (Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f64>>) {
    let xa = x.as_array();
    let (n, d) = xa.dim();
    let mut xc = vec![0.0; n * d];
    let mut xr = vec![0.0; n * d];
    for i in 0..n {
        for j in 0..d {
            xc[j * n + i] = xa[[i, j]];
            xr[i * d + j] = xa[[i, j]];
        }
    }
    let mut dist = vec![0.0; n * k];
    let mut ni = vec![0usize; n * k];
    py.allow_threads(|| {
        let kd = KdTree::new(&xc, n, d);
        let work = |(i, (dk, ik)): (usize, (&mut [f64], &mut [usize]))| {
            k_nn_point(&kd, &xr, i, dk, ik);
        };
        if n >= 2048 {
            use rayon::prelude::*;
            dist.par_chunks_mut(k)
                .zip(ni.par_chunks_mut(k))
                .enumerate()
                .for_each(work);
        } else {
            dist.chunks_mut(k)
                .zip(ni.chunks_mut(k))
                .enumerate()
                .for_each(work);
        }
    });
    let ni: Vec<i64> = ni.into_iter().map(|v| v as i64).collect();
    (
        Array2::from_shape_vec((n, k), ni).unwrap().into_pyarray(py),
        Array2::from_shape_vec((n, k), dist)
            .unwrap()
            .into_pyarray(py),
    )
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(k_nn, m)?)?;
    Ok(())
}
