//! isoband's marching squares (isoband.cpp, isoband 0.3.0, MIT): the
//! `isoliner` that `isoband::isolines` runs and the `isobander` of
//! `isoband::isobands`.
//!
//! Each cell crossing a level contributes a segment between two edge
//! intersections (a band, the polygons between its two levels), merged
//! into lines (polygons) in a map from grid point to its neighbours.
//! `collect` walks that map in its iteration order, so the order and the
//! starting points of the lines and rings are those of the
//! `std::unordered_map` R's binary was built with: libc++'s, whose node
//! list, bucket chains, growth and removal `LibcxxMap` reproduces.

use crate::nmath::util::rfma;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

// point_type
const GRID: u8 = 0;
const HINTERSECT_LO: u8 = 1;
const HINTERSECT_HI: u8 = 2;
const VINTERSECT_LO: u8 = 3;
const VINTERSECT_HI: u8 = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
struct GridPoint {
    r: i32,
    c: i32,
    t: u8,
}

/// `grid_point()`: the point off the grid that marks "no neighbour".
const NONE: GridPoint = GridPoint {
    r: -1,
    c: -1,
    t: GRID,
};

const fn gp(r: usize, c: usize, t: u8) -> GridPoint {
    GridPoint {
        r: r as i32,
        c: c as i32,
        t,
    }
}

/// `point_connect`: a point's neighbours on its line or ring, and a
/// second pair (`altpoint`) when two rings of a band touch at the point.
#[derive(Clone, Copy)]
struct PointConnect {
    prev: GridPoint,
    next: GridPoint,
    prev2: GridPoint,
    next2: GridPoint,
    altpoint: bool,
    collected: bool,
    collected2: bool,
}

const NEW_CONNECT: PointConnect = PointConnect {
    prev: NONE,
    next: NONE,
    prev2: NONE,
    next2: NONE,
    altpoint: false,
    collected: false,
    collected2: false,
};

/// grid_point_hasher: `hash<long long>` (the identity) of
/// `(r << 30) ^ (c << 3) ^ type`.
fn grid_hash(p: GridPoint) -> usize {
    (((p.r as i64) << 30) ^ ((p.c as i64) << 3) ^ (p.t as i64)) as usize
}

/// libc++'s `__constrain_hash`: a mask for a power-of-two bucket count,
/// else the remainder.
fn constrain_hash(h: usize, bc: usize) -> usize {
    if bc & (bc - 1) == 0 {
        h & (bc - 1)
    } else if h < bc {
        h
    } else {
        h % bc
    }
}

fn is_hash_power2(bc: usize) -> bool {
    bc > 2 && bc & (bc - 1) == 0
}

/// libc++'s `__next_prime` for `n >= 2`: the smallest prime at least `n`.
fn next_prime(mut n: usize) -> usize {
    if n <= 2 {
        return 2;
    }
    if n.is_multiple_of(2) {
        n += 1;
    }
    loop {
        let mut d = 3;
        let mut prime = true;
        while d * d <= n {
            if n.is_multiple_of(d) {
                prime = false;
                break;
            }
            d += 2;
        }
        if prime {
            return n;
        }
        n += 2;
    }
}

struct Node {
    key: GridPoint,
    hash: usize,
    next: u32,
    val: PointConnect,
}

/// a null node pointer
const NIL: u32 = u32::MAX;
/// the table's before-begin node, whose `next` is the first node
const BB: u32 = u32::MAX - 1;

/// libc++'s `unordered_map<grid_point, point_connect, grid_point_hasher>`:
/// the nodes in one singly linked list that iteration follows, each bucket
/// holding the node before its first. A new key goes first in its bucket,
/// or first in the list when its bucket is empty; when one more key would
/// pass a load factor of 1 (compared in `float`), the buckets grow to the
/// next prime above twice their number and the list is regrouped bucket by
/// bucket (`__do_rehash`). `clear` keeps the bucket count.
struct LibcxxMap {
    nodes: Vec<Node>,
    first: u32,
    buckets: Vec<u32>,
    size: usize,
}

impl LibcxxMap {
    fn new() -> Self {
        LibcxxMap {
            nodes: Vec::new(),
            first: NIL,
            buckets: Vec::new(),
            size: 0,
        }
    }

    fn next_of(&self, p: u32) -> u32 {
        if p == BB {
            self.first
        } else {
            self.nodes[p as usize].next
        }
    }

    fn set_next(&mut self, p: u32, v: u32) {
        if p == BB {
            self.first = v;
        } else {
            self.nodes[p as usize].next = v;
        }
    }

    fn clear(&mut self) {
        if self.size > 0 {
            self.nodes.clear();
            self.first = NIL;
            self.buckets.fill(NIL);
            self.size = 0;
        }
    }

    /// `find`: the node of `key`, or `NIL`.
    fn find(&self, key: GridPoint) -> u32 {
        let bc = self.buckets.len();
        if bc == 0 {
            return NIL;
        }
        let h = grid_hash(key);
        let chash = constrain_hash(h, bc);
        let pn = self.buckets[chash];
        if pn == NIL {
            return NIL;
        }
        let mut nd = self.next_of(pn);
        while nd != NIL {
            let node = &self.nodes[nd as usize];
            if !(node.hash == h || constrain_hash(node.hash, bc) == chash) {
                break;
            }
            if node.hash == h && node.key == key {
                return nd;
            }
            nd = node.next;
        }
        NIL
    }

    /// `operator[]`'s value, read.
    fn value(&mut self, key: GridPoint) -> PointConnect {
        let i = self.get(key);
        self.nodes[i].val
    }

    fn contains(&self, key: GridPoint) -> bool {
        self.find(key) != NIL
    }

    /// `operator[]` (`__emplace_unique_key_args`): the node of `key`,
    /// inserted with a new `point_connect` when absent.
    fn get(&mut self, key: GridPoint) -> usize {
        let nd = self.find(key);
        if nd != NIL {
            return nd as usize;
        }
        let h = grid_hash(key);
        let mut bc = self.buckets.len();
        let load = (self.size + 1) as f32;
        if load > (bc as f32) * 1.0f32 {
            let grow = 2 * bc + usize::from(!is_hash_power2(bc));
            self.rehash(grow.max((load / 1.0f32).ceil() as usize));
            bc = self.buckets.len();
        }
        let chash = constrain_hash(h, bc);
        let idx = self.nodes.len() as u32;
        self.nodes.push(Node {
            key,
            hash: h,
            next: NIL,
            val: NEW_CONNECT,
        });
        let pn = self.buckets[chash];
        if pn == NIL {
            let following = self.first;
            self.nodes[idx as usize].next = following;
            self.first = idx;
            self.buckets[chash] = BB;
            if following != NIL {
                let fh = constrain_hash(self.nodes[following as usize].hash, bc);
                self.buckets[fh] = idx;
            }
        } else {
            self.nodes[idx as usize].next = self.next_of(pn);
            self.set_next(pn, idx);
        }
        self.size += 1;
        idx as usize
    }

    /// `erase(key)` (`__erase_unique`, `remove`): the node of `key`
    /// unlinked, the buckets of it and of the node after it fixed up.
    fn erase(&mut self, key: GridPoint) {
        let cn = self.find(key);
        if cn == NIL {
            return;
        }
        let bc = self.buckets.len();
        let chash = constrain_hash(self.nodes[cn as usize].hash, bc);
        let mut pn = self.buckets[chash];
        while self.next_of(pn) != cn {
            pn = self.next_of(pn);
        }
        let cn_next = self.nodes[cn as usize].next;
        if (pn == BB || constrain_hash(self.nodes[pn as usize].hash, bc) != chash)
            && (cn_next == NIL || constrain_hash(self.nodes[cn_next as usize].hash, bc) != chash)
        {
            self.buckets[chash] = NIL;
        }
        if cn_next != NIL {
            let nhash = constrain_hash(self.nodes[cn_next as usize].hash, bc);
            if nhash != chash {
                self.buckets[nhash] = pn;
            }
        }
        self.set_next(pn, cn_next);
        self.nodes[cn as usize].next = NIL;
        self.size -= 1;
    }

    /// `__rehash` as `operator[]` reaches it, to more buckets.
    fn rehash(&mut self, mut n: usize) {
        if n == 1 {
            n = 2;
        } else if n & (n - 1) != 0 {
            n = next_prime(n);
        }
        if n > self.buckets.len() {
            self.do_rehash(n);
        }
    }

    /// `__do_rehash<true>`: the list regrouped so that each bucket's nodes
    /// follow one another, a run moved after the first run of its bucket.
    fn do_rehash(&mut self, nbc: usize) {
        self.buckets.clear();
        self.buckets.resize(nbc, NIL);
        let mut pp = BB;
        let mut cp = self.first;
        if cp == NIL {
            return;
        }
        let mut chash = constrain_hash(self.nodes[cp as usize].hash, nbc);
        self.buckets[chash] = pp;
        let mut phash = chash;
        pp = cp;
        cp = self.nodes[cp as usize].next;
        while cp != NIL {
            chash = constrain_hash(self.nodes[cp as usize].hash, nbc);
            if chash == phash {
                pp = cp;
            } else if self.buckets[chash] == NIL {
                self.buckets[chash] = pp;
                pp = cp;
                phash = chash;
            } else {
                let after = self.nodes[cp as usize].next;
                self.set_next(pp, after);
                let head = self.buckets[chash];
                let head_next = self.next_of(head);
                self.nodes[cp as usize].next = head_next;
                self.set_next(head, cp);
            }
            cp = self.next_of(pp);
        }
    }
}

const INTERIOR: &str = "cannot merge line segment at interior of existing line segment";

/// grids of at least this many points classify their levels in parallel
const PAR_CELLS: usize = 16384;

/// A segment between two edge intersections, as `line_start` and
/// `line_add` set it up for `line_merge`.
type Segment = (GridPoint, GridPoint);

/// `calculate_contour`'s cells at `vlo`, over the row-major `nrow` by
/// `ncol` matrix `z`: each cell's corners binarized (`z >= vlo`) into a
/// marching-squares index (0 where a corner is not finite), a saddle
/// resolved by the mean of its corners (`central_value`), and the cells'
/// segments in the order `calculate_contour` merges them, row by row.
fn contour_segments(nrow: usize, ncol: usize, z: &[f64], vlo: f64) -> Vec<Segment> {
    let mut segs = Vec::new();
    if nrow < 2 || ncol < 2 {
        return segs;
    }
    let b = |v: f64| usize::from(v >= vlo);
    for r in 0..nrow - 1 {
        let top = &z[r * ncol..(r + 1) * ncol];
        let bottom = &z[(r + 1) * ncol..(r + 2) * ncol];
        for c in 0..ncol - 1 {
            let (tl, tr, bl, br) = (top[c], top[c + 1], bottom[c], bottom[c + 1]);
            let mut index =
                if !tl.is_finite() || !tr.is_finite() || !bl.is_finite() || !br.is_finite() {
                    0
                } else {
                    8 * b(tl) + 4 * b(tr) + 2 * b(br) + b(bl)
                };
            if (index == 5 || index == 10) && (tl + tr + bl + br) / 4.0 < vlo {
                index = 15 - index;
            }
            match index {
                1 | 14 => segs.push((gp(r, c, VINTERSECT_LO), gp(r + 1, c, HINTERSECT_LO))),
                2 | 13 => segs.push((gp(r, c + 1, VINTERSECT_LO), gp(r + 1, c, HINTERSECT_LO))),
                3 | 12 => segs.push((gp(r, c, VINTERSECT_LO), gp(r, c + 1, VINTERSECT_LO))),
                4 | 11 => segs.push((gp(r, c, HINTERSECT_LO), gp(r, c + 1, VINTERSECT_LO))),
                5 => {
                    segs.push((gp(r, c + 1, VINTERSECT_LO), gp(r + 1, c, HINTERSECT_LO)));
                    segs.push((gp(r, c, HINTERSECT_LO), gp(r, c, VINTERSECT_LO)));
                }
                6 | 9 => segs.push((gp(r, c, HINTERSECT_LO), gp(r + 1, c, HINTERSECT_LO))),
                7 | 8 => segs.push((gp(r, c, HINTERSECT_LO), gp(r, c, VINTERSECT_LO))),
                10 => {
                    segs.push((gp(r, c, VINTERSECT_LO), gp(r + 1, c, HINTERSECT_LO)));
                    segs.push((gp(r, c, HINTERSECT_LO), gp(r, c + 1, VINTERSECT_LO)));
                }
                _ => {}
            }
        }
    }
    segs
}

/// The grid `x` (columns), `y` (rows) and the row-major `len(y)` by
/// `len(x)` matrix `z` that the points refer to.
struct Grid<'a> {
    ncol: usize,
    x: &'a [f64],
    y: &'a [f64],
    z: &'a [f64],
}

impl Grid<'_> {
    /// `interpolate`: `x0 + d * (x1 - x0)`, contracted as R's arm64 build
    /// compiles it.
    fn interpolate(x0: f64, x1: f64, z0: f64, z1: f64, value: f64) -> f64 {
        let d = (value - z0) / (z1 - z0);
        rfma(d, x1 - x0, x0)
    }

    /// `calc_point_coords`: a grid point, or the interpolation to the low
    /// or high level along a horizontal or vertical edge.
    fn coords(&self, p: GridPoint, vlo: f64, vhi: f64) -> (f64, f64) {
        let (r, c, ncol) = (p.r as usize, p.c as usize, self.ncol);
        let (x, y, z) = (self.x, self.y, self.z);
        let h = |v: f64| Self::interpolate(x[c], x[c + 1], z[r * ncol + c], z[r * ncol + c + 1], v);
        let v =
            |v: f64| Self::interpolate(y[r], y[r + 1], z[r * ncol + c], z[(r + 1) * ncol + c], v);
        match p.t {
            GRID => (x[c], y[r]),
            HINTERSECT_LO => (h(vlo), y[r]),
            HINTERSECT_HI => (h(vhi), y[r]),
            VINTERSECT_LO => (x[c], v(vlo)),
            VINTERSECT_HI => (x[c], v(vhi)),
            _ => (0.0, 0.0),
        }
    }
}

/// isoband's `isoliner` over a grid, one map reused across levels.
struct Isoliner<'a> {
    grid_xyz: Grid<'a>,
    vlo: f64,
    grid: LibcxxMap,
}

impl<'a> Isoliner<'a> {
    /// `line_merge`: the segment `p0`–`p1` joined to the lines either end
    /// already belongs to, reversing a line where both ends meet head to
    /// head or tail to tail.
    fn line_merge(&mut self, p0: GridPoint, p1: GridPoint) -> Result<(), &'static str> {
        let g = &mut self.grid;
        let score = 2 * usize::from(g.contains(p1)) + usize::from(g.contains(p0));
        match score {
            0 => {
                let i0 = g.get(p0);
                g.nodes[i0].val.next = p1;
                let i1 = g.get(p1);
                g.nodes[i1].val.prev = p0;
            }
            1 => {
                let i0 = g.get(p0);
                if g.nodes[i0].val.next == NONE {
                    g.nodes[i0].val.next = p1;
                    let i1 = g.get(p1);
                    g.nodes[i1].val.prev = p0;
                } else if g.nodes[i0].val.prev == NONE {
                    g.nodes[i0].val.prev = p1;
                    let i1 = g.get(p1);
                    g.nodes[i1].val.next = p0;
                } else {
                    return Err(INTERIOR);
                }
            }
            2 => {
                let i1 = g.get(p1);
                if g.nodes[i1].val.next == NONE {
                    g.nodes[i1].val.next = p0;
                    let i0 = g.get(p0);
                    g.nodes[i0].val.prev = p1;
                } else if g.nodes[i1].val.prev == NONE {
                    g.nodes[i1].val.prev = p0;
                    let i0 = g.get(p0);
                    g.nodes[i0].val.next = p1;
                } else {
                    return Err(INTERIOR);
                }
            }
            _ => {
                let i0 = g.get(p0);
                let i1 = g.get(p1);
                let v0 = g.nodes[i0].val;
                let v1 = g.nodes[i1].val;
                let score2 = 8 * usize::from(v0.next == NONE)
                    + 4 * usize::from(v0.prev == NONE)
                    + 2 * usize::from(v1.next == NONE)
                    + usize::from(v1.prev == NONE);
                match score2 {
                    9 => {
                        g.nodes[i0].val.next = p1;
                        g.nodes[i1].val.prev = p0;
                    }
                    6 => {
                        g.nodes[i0].val.prev = p1;
                        g.nodes[i1].val.next = p0;
                    }
                    10 => {
                        g.nodes[i0].val.next = p1;
                        g.nodes[i1].val.next = p0;
                        let mut cur = p1;
                        loop {
                            let i = g.get(cur);
                            let v = &mut g.nodes[i].val;
                            std::mem::swap(&mut v.prev, &mut v.next);
                            cur = v.next;
                            if cur == NONE {
                                break;
                            }
                        }
                    }
                    5 => {
                        g.nodes[i0].val.prev = p1;
                        g.nodes[i1].val.prev = p0;
                        let mut cur = p0;
                        loop {
                            let i = g.get(cur);
                            let v = &mut g.nodes[i].val;
                            std::mem::swap(&mut v.next, &mut v.prev);
                            cur = v.prev;
                            if cur == NONE {
                                break;
                            }
                        }
                    }
                    _ => return Err(INTERIOR),
                }
            }
        }
        Ok(())
    }

    /// `calculate_contour` at `vlo`: the map cleared, then the level's
    /// segments merged in order.
    fn calculate_contour(&mut self, segs: &[Segment]) -> Result<(), &'static str> {
        self.grid.clear();
        for &(p0, p1) in segs {
            self.line_merge(p0, p1)?;
        }
        Ok(())
    }

    /// `collect`: in the map's iteration order, each point not yet
    /// collected starts a new line: back along `prev` to its start (or once
    /// round a loop), then forward along `next`, a closed line ending on its
    /// first point again.
    fn collect(&mut self, xs: &mut Vec<f64>, ys: &mut Vec<f64>, ids: &mut Vec<i32>) {
        let mut cur_id = 0;
        let mut it = self.grid.first;
        while it != NIL {
            let node = &self.grid.nodes[it as usize];
            let next_it = node.next;
            if node.val.collected {
                it = next_it;
                continue;
            }
            cur_id += 1;
            let mut start = node.key;
            let mut cur = start;
            if self.grid.value(cur).prev != NONE {
                loop {
                    cur = self.grid.value(cur).prev;
                    if cur == start || self.grid.value(cur).prev == NONE {
                        break;
                    }
                }
            }
            start = cur;
            loop {
                let (px, py) = self.grid_xyz.coords(cur, self.vlo, self.vlo);
                xs.push(px);
                ys.push(py);
                ids.push(cur_id);
                let i = self.grid.get(cur);
                self.grid.nodes[i].val.collected = true;
                cur = self.grid.nodes[i].val.next;
                if cur == start || cur == NONE {
                    break;
                }
            }
            if cur == start {
                let (px, py) = self.grid_xyz.coords(cur, self.vlo, self.vlo);
                xs.push(px);
                ys.push(py);
                ids.push(cur_id);
            }
            it = next_it;
        }
    }
}

/// A polygon vertex relative to its cell: row offset, column offset and
/// point type.
type Vertex = (u8, u8, u8);
type Polygons = &'static [&'static [Vertex]];

/// A cell's elementary polygons in the isobander's `calculate_contour`,
/// all drawn clockwise: the same for every cell of its ternary index, or,
/// for a saddle, chosen by the cell's central value (under the low level,
/// at or over the high level, or otherwise).
enum Band {
    All(Polygons),
    Lo(Polygons, Polygons),
    Hi(Polygons, Polygons),
    LoHi(Polygons, Polygons, Polygons),
}

/// `calculate_contour`'s cases, by the ternary index of a cell's corners,
/// `27*tl + 9*tr + 3*br + bl`, each 0 under the low level, 1 in the band
/// and 2 at or over the high level.
static BANDS: [Band; 81] = [
    Band::All(&[]),
    Band::All(&[&[(0, 0, VINTERSECT_LO), (1, 0, HINTERSECT_LO), (1, 0, GRID)]]),
    Band::All(&[&[
        (0, 0, VINTERSECT_LO),
        (1, 0, HINTERSECT_LO),
        (1, 0, HINTERSECT_HI),
        (0, 0, VINTERSECT_HI),
    ]]),
    Band::All(&[&[(0, 1, VINTERSECT_LO), (1, 1, GRID), (1, 0, HINTERSECT_LO)]]),
    Band::All(&[&[
        (0, 0, VINTERSECT_LO),
        (0, 1, VINTERSECT_LO),
        (1, 1, GRID),
        (1, 0, GRID),
    ]]),
    Band::All(&[&[
        (0, 0, VINTERSECT_LO),
        (0, 1, VINTERSECT_LO),
        (1, 1, GRID),
        (1, 0, HINTERSECT_HI),
        (0, 0, VINTERSECT_HI),
    ]]),
    Band::All(&[&[
        (1, 0, HINTERSECT_LO),
        (0, 1, VINTERSECT_LO),
        (0, 1, VINTERSECT_HI),
        (1, 0, HINTERSECT_HI),
    ]]),
    Band::All(&[&[
        (1, 0, GRID),
        (0, 0, VINTERSECT_LO),
        (0, 1, VINTERSECT_LO),
        (0, 1, VINTERSECT_HI),
        (1, 0, HINTERSECT_HI),
    ]]),
    Band::All(&[&[
        (0, 0, VINTERSECT_LO),
        (0, 1, VINTERSECT_LO),
        (0, 1, VINTERSECT_HI),
        (0, 0, VINTERSECT_HI),
    ]]),
    Band::All(&[&[(0, 0, HINTERSECT_LO), (0, 1, GRID), (0, 1, VINTERSECT_LO)]]),
    Band::Lo(
        &[
            &[(1, 0, GRID), (0, 0, VINTERSECT_LO), (1, 0, HINTERSECT_LO)],
            &[(0, 1, GRID), (0, 1, VINTERSECT_LO), (0, 0, HINTERSECT_LO)],
        ],
        &[&[
            (1, 0, GRID),
            (0, 0, VINTERSECT_LO),
            (0, 0, HINTERSECT_LO),
            (0, 1, GRID),
            (0, 1, VINTERSECT_LO),
            (1, 0, HINTERSECT_LO),
        ]],
    ),
    Band::Lo(
        &[
            &[(0, 1, GRID), (0, 1, VINTERSECT_LO), (0, 0, HINTERSECT_LO)],
            &[
                (0, 0, VINTERSECT_LO),
                (1, 0, HINTERSECT_LO),
                (1, 0, HINTERSECT_HI),
                (0, 0, VINTERSECT_HI),
            ],
        ],
        &[&[
            (0, 1, GRID),
            (0, 1, VINTERSECT_LO),
            (1, 0, HINTERSECT_LO),
            (1, 0, HINTERSECT_HI),
            (0, 0, VINTERSECT_HI),
            (0, 0, VINTERSECT_LO),
            (0, 0, HINTERSECT_LO),
        ]],
    ),
    Band::All(&[&[
        (0, 0, HINTERSECT_LO),
        (0, 1, GRID),
        (1, 1, GRID),
        (1, 0, HINTERSECT_LO),
    ]]),
    Band::All(&[&[
        (1, 0, GRID),
        (0, 0, VINTERSECT_LO),
        (0, 0, HINTERSECT_LO),
        (0, 1, GRID),
        (1, 1, GRID),
    ]]),
    Band::All(&[&[
        (0, 1, GRID),
        (1, 1, GRID),
        (1, 0, HINTERSECT_HI),
        (0, 0, VINTERSECT_HI),
        (0, 0, VINTERSECT_LO),
        (0, 0, HINTERSECT_LO),
    ]]),
    Band::All(&[&[
        (0, 1, GRID),
        (0, 1, VINTERSECT_HI),
        (1, 0, HINTERSECT_HI),
        (1, 0, HINTERSECT_LO),
        (0, 0, HINTERSECT_LO),
    ]]),
    Band::All(&[&[
        (0, 1, GRID),
        (0, 1, VINTERSECT_HI),
        (1, 0, HINTERSECT_HI),
        (1, 0, GRID),
        (0, 0, VINTERSECT_LO),
        (0, 0, HINTERSECT_LO),
    ]]),
    Band::All(&[&[
        (0, 1, GRID),
        (0, 1, VINTERSECT_HI),
        (0, 0, VINTERSECT_HI),
        (0, 0, VINTERSECT_LO),
        (0, 0, HINTERSECT_LO),
    ]]),
    Band::All(&[&[
        (0, 1, VINTERSECT_LO),
        (0, 0, HINTERSECT_LO),
        (0, 0, HINTERSECT_HI),
        (0, 1, VINTERSECT_HI),
    ]]),
    Band::Lo(
        &[
            &[(1, 0, GRID), (0, 0, VINTERSECT_LO), (1, 0, HINTERSECT_LO)],
            &[
                (0, 1, VINTERSECT_LO),
                (0, 0, HINTERSECT_LO),
                (0, 0, HINTERSECT_HI),
                (0, 1, VINTERSECT_HI),
            ],
        ],
        &[&[
            (1, 0, GRID),
            (0, 0, VINTERSECT_LO),
            (0, 0, HINTERSECT_LO),
            (0, 0, HINTERSECT_HI),
            (0, 1, VINTERSECT_HI),
            (0, 1, VINTERSECT_LO),
            (1, 0, HINTERSECT_LO),
        ]],
    ),
    Band::LoHi(
        &[
            &[
                (0, 0, VINTERSECT_LO),
                (1, 0, HINTERSECT_LO),
                (1, 0, HINTERSECT_HI),
                (0, 0, VINTERSECT_HI),
            ],
            &[
                (0, 1, VINTERSECT_LO),
                (0, 0, HINTERSECT_LO),
                (0, 0, HINTERSECT_HI),
                (0, 1, VINTERSECT_HI),
            ],
        ],
        &[
            &[
                (0, 0, VINTERSECT_LO),
                (0, 0, HINTERSECT_LO),
                (0, 0, HINTERSECT_HI),
                (0, 0, VINTERSECT_HI),
            ],
            &[
                (0, 1, VINTERSECT_LO),
                (1, 0, HINTERSECT_LO),
                (1, 0, HINTERSECT_HI),
                (0, 1, VINTERSECT_HI),
            ],
        ],
        &[&[
            (0, 0, VINTERSECT_LO),
            (0, 0, HINTERSECT_LO),
            (0, 0, HINTERSECT_HI),
            (0, 1, VINTERSECT_HI),
            (0, 1, VINTERSECT_LO),
            (1, 0, HINTERSECT_LO),
            (1, 0, HINTERSECT_HI),
            (0, 0, VINTERSECT_HI),
        ]],
    ),
    Band::All(&[&[
        (1, 1, GRID),
        (1, 0, HINTERSECT_LO),
        (0, 0, HINTERSECT_LO),
        (0, 0, HINTERSECT_HI),
        (0, 1, VINTERSECT_HI),
    ]]),
    Band::All(&[&[
        (1, 0, GRID),
        (0, 0, VINTERSECT_LO),
        (0, 0, HINTERSECT_LO),
        (0, 0, HINTERSECT_HI),
        (0, 1, VINTERSECT_HI),
        (1, 1, GRID),
    ]]),
    Band::Hi(
        &[
            &[(1, 1, GRID), (1, 0, HINTERSECT_HI), (0, 1, VINTERSECT_HI)],
            &[
                (0, 0, HINTERSECT_HI),
                (0, 0, VINTERSECT_HI),
                (0, 0, VINTERSECT_LO),
                (0, 0, HINTERSECT_LO),
            ],
        ],
        &[&[
            (1, 1, GRID),
            (1, 0, HINTERSECT_HI),
            (0, 0, VINTERSECT_HI),
            (0, 0, VINTERSECT_LO),
            (0, 0, HINTERSECT_LO),
            (0, 0, HINTERSECT_HI),
            (0, 1, VINTERSECT_HI),
        ]],
    ),
    Band::All(&[&[
        (0, 0, HINTERSECT_LO),
        (0, 0, HINTERSECT_HI),
        (1, 0, HINTERSECT_HI),
        (1, 0, HINTERSECT_LO),
    ]]),
    Band::All(&[&[
        (1, 0, GRID),
        (0, 0, VINTERSECT_LO),
        (0, 0, HINTERSECT_LO),
        (0, 0, HINTERSECT_HI),
        (1, 0, HINTERSECT_HI),
    ]]),
    Band::All(&[&[
        (0, 0, HINTERSECT_HI),
        (0, 0, VINTERSECT_HI),
        (0, 0, VINTERSECT_LO),
        (0, 0, HINTERSECT_LO),
    ]]),
    Band::All(&[&[(0, 0, VINTERSECT_LO), (0, 0, GRID), (0, 0, HINTERSECT_LO)]]),
    Band::All(&[&[
        (0, 0, HINTERSECT_LO),
        (1, 0, HINTERSECT_LO),
        (1, 0, GRID),
        (0, 0, GRID),
    ]]),
    Band::All(&[&[
        (0, 0, GRID),
        (0, 0, HINTERSECT_LO),
        (1, 0, HINTERSECT_LO),
        (1, 0, HINTERSECT_HI),
        (0, 0, VINTERSECT_HI),
    ]]),
    Band::Lo(
        &[
            &[(0, 0, GRID), (0, 0, HINTERSECT_LO), (0, 0, VINTERSECT_LO)],
            &[(1, 1, GRID), (1, 0, HINTERSECT_LO), (0, 1, VINTERSECT_LO)],
        ],
        &[&[
            (0, 0, GRID),
            (0, 0, HINTERSECT_LO),
            (0, 1, VINTERSECT_LO),
            (1, 1, GRID),
            (1, 0, HINTERSECT_LO),
            (0, 0, VINTERSECT_LO),
        ]],
    ),
    Band::All(&[&[
        (0, 0, GRID),
        (0, 0, HINTERSECT_LO),
        (0, 1, VINTERSECT_LO),
        (1, 1, GRID),
        (1, 0, GRID),
    ]]),
    Band::All(&[&[
        (0, 0, GRID),
        (0, 0, HINTERSECT_LO),
        (0, 1, VINTERSECT_LO),
        (1, 1, GRID),
        (1, 0, HINTERSECT_HI),
        (0, 0, VINTERSECT_HI),
    ]]),
    Band::Lo(
        &[
            &[(0, 0, GRID), (0, 0, HINTERSECT_LO), (0, 0, VINTERSECT_LO)],
            &[
                (1, 0, HINTERSECT_LO),
                (0, 1, VINTERSECT_LO),
                (0, 1, VINTERSECT_HI),
                (1, 0, HINTERSECT_HI),
            ],
        ],
        &[&[
            (0, 0, GRID),
            (0, 0, HINTERSECT_LO),
            (0, 1, VINTERSECT_LO),
            (0, 1, VINTERSECT_HI),
            (1, 0, HINTERSECT_HI),
            (1, 0, HINTERSECT_LO),
            (0, 0, VINTERSECT_LO),
        ]],
    ),
    Band::All(&[&[
        (0, 0, GRID),
        (0, 0, HINTERSECT_LO),
        (0, 1, VINTERSECT_LO),
        (0, 1, VINTERSECT_HI),
        (1, 0, HINTERSECT_HI),
        (1, 0, GRID),
    ]]),
    Band::All(&[&[
        (0, 0, GRID),
        (0, 0, HINTERSECT_LO),
        (0, 1, VINTERSECT_LO),
        (0, 1, VINTERSECT_HI),
        (0, 0, VINTERSECT_HI),
    ]]),
    Band::All(&[&[
        (0, 0, GRID),
        (0, 1, GRID),
        (0, 1, VINTERSECT_LO),
        (0, 0, VINTERSECT_LO),
    ]]),
    Band::All(&[&[
        (0, 0, GRID),
        (0, 1, GRID),
        (0, 1, VINTERSECT_LO),
        (1, 0, HINTERSECT_LO),
        (1, 0, GRID),
    ]]),
    Band::All(&[&[
        (0, 0, GRID),
        (0, 1, GRID),
        (0, 1, VINTERSECT_LO),
        (1, 0, HINTERSECT_LO),
        (1, 0, HINTERSECT_HI),
        (0, 0, VINTERSECT_HI),
    ]]),
    Band::All(&[&[
        (0, 0, GRID),
        (0, 1, GRID),
        (1, 1, GRID),
        (1, 0, HINTERSECT_LO),
        (0, 0, VINTERSECT_LO),
    ]]),
    Band::All(&[&[(0, 0, GRID), (0, 1, GRID), (1, 1, GRID), (1, 0, GRID)]]),
    Band::All(&[&[
        (0, 0, GRID),
        (0, 1, GRID),
        (1, 1, GRID),
        (1, 0, HINTERSECT_HI),
        (0, 0, VINTERSECT_HI),
    ]]),
    Band::All(&[&[
        (0, 0, GRID),
        (0, 1, GRID),
        (0, 1, VINTERSECT_HI),
        (1, 0, HINTERSECT_HI),
        (1, 0, HINTERSECT_LO),
        (0, 0, VINTERSECT_LO),
    ]]),
    Band::All(&[&[
        (0, 0, GRID),
        (0, 1, GRID),
        (0, 1, VINTERSECT_HI),
        (1, 0, HINTERSECT_HI),
        (1, 0, GRID),
    ]]),
    Band::All(&[&[
        (0, 0, GRID),
        (0, 1, GRID),
        (0, 1, VINTERSECT_HI),
        (0, 0, VINTERSECT_HI),
    ]]),
    Band::All(&[&[
        (0, 0, GRID),
        (0, 0, HINTERSECT_HI),
        (0, 1, VINTERSECT_HI),
        (0, 1, VINTERSECT_LO),
        (0, 0, VINTERSECT_LO),
    ]]),
    Band::All(&[&[
        (0, 0, GRID),
        (0, 0, HINTERSECT_HI),
        (0, 1, VINTERSECT_HI),
        (0, 1, VINTERSECT_LO),
        (1, 0, HINTERSECT_LO),
        (1, 0, GRID),
    ]]),
    Band::Hi(
        &[
            &[(0, 0, GRID), (0, 0, HINTERSECT_HI), (0, 0, VINTERSECT_HI)],
            &[
                (1, 0, HINTERSECT_HI),
                (0, 1, VINTERSECT_HI),
                (0, 1, VINTERSECT_LO),
                (1, 0, HINTERSECT_LO),
            ],
        ],
        &[&[
            (0, 0, GRID),
            (0, 0, HINTERSECT_HI),
            (0, 1, VINTERSECT_HI),
            (0, 1, VINTERSECT_LO),
            (1, 0, HINTERSECT_LO),
            (1, 0, HINTERSECT_HI),
            (0, 0, VINTERSECT_HI),
        ]],
    ),
    Band::All(&[&[
        (0, 0, GRID),
        (0, 0, HINTERSECT_HI),
        (0, 1, VINTERSECT_HI),
        (1, 1, GRID),
        (1, 0, HINTERSECT_LO),
        (0, 0, VINTERSECT_LO),
    ]]),
    Band::All(&[&[
        (0, 0, GRID),
        (0, 0, HINTERSECT_HI),
        (0, 1, VINTERSECT_HI),
        (1, 1, GRID),
        (1, 0, GRID),
    ]]),
    Band::Hi(
        &[
            &[(0, 0, GRID), (0, 0, HINTERSECT_HI), (0, 0, VINTERSECT_HI)],
            &[(1, 1, GRID), (1, 0, HINTERSECT_HI), (0, 1, VINTERSECT_HI)],
        ],
        &[&[
            (0, 0, GRID),
            (0, 0, HINTERSECT_HI),
            (0, 1, VINTERSECT_HI),
            (1, 1, GRID),
            (1, 0, HINTERSECT_HI),
            (0, 0, VINTERSECT_HI),
        ]],
    ),
    Band::All(&[&[
        (0, 0, GRID),
        (0, 0, HINTERSECT_HI),
        (1, 0, HINTERSECT_HI),
        (1, 0, HINTERSECT_LO),
        (0, 0, VINTERSECT_LO),
    ]]),
    Band::All(&[&[
        (0, 0, HINTERSECT_HI),
        (1, 0, HINTERSECT_HI),
        (1, 0, GRID),
        (0, 0, GRID),
    ]]),
    Band::All(&[&[(0, 0, VINTERSECT_HI), (0, 0, GRID), (0, 0, HINTERSECT_HI)]]),
    Band::All(&[&[
        (0, 0, HINTERSECT_LO),
        (0, 0, VINTERSECT_LO),
        (0, 0, VINTERSECT_HI),
        (0, 0, HINTERSECT_HI),
    ]]),
    Band::All(&[&[
        (1, 0, GRID),
        (0, 0, VINTERSECT_HI),
        (0, 0, HINTERSECT_HI),
        (0, 0, HINTERSECT_LO),
        (1, 0, HINTERSECT_LO),
    ]]),
    Band::All(&[&[
        (0, 0, HINTERSECT_HI),
        (0, 0, HINTERSECT_LO),
        (1, 0, HINTERSECT_LO),
        (1, 0, HINTERSECT_HI),
    ]]),
    Band::Lo(
        &[
            &[(1, 1, GRID), (1, 0, HINTERSECT_LO), (0, 1, VINTERSECT_LO)],
            &[
                (0, 0, HINTERSECT_LO),
                (0, 0, VINTERSECT_LO),
                (0, 0, VINTERSECT_HI),
                (0, 0, HINTERSECT_HI),
            ],
        ],
        &[&[
            (1, 1, GRID),
            (1, 0, HINTERSECT_LO),
            (0, 0, VINTERSECT_LO),
            (0, 0, VINTERSECT_HI),
            (0, 0, HINTERSECT_HI),
            (0, 0, HINTERSECT_LO),
            (0, 1, VINTERSECT_LO),
        ]],
    ),
    Band::All(&[&[
        (1, 0, GRID),
        (0, 0, VINTERSECT_HI),
        (0, 0, HINTERSECT_HI),
        (0, 0, HINTERSECT_LO),
        (0, 1, VINTERSECT_LO),
        (1, 1, GRID),
    ]]),
    Band::All(&[&[
        (1, 1, GRID),
        (1, 0, HINTERSECT_HI),
        (0, 0, HINTERSECT_HI),
        (0, 0, HINTERSECT_LO),
        (0, 1, VINTERSECT_LO),
    ]]),
    Band::LoHi(
        &[
            &[
                (0, 0, VINTERSECT_HI),
                (0, 0, HINTERSECT_HI),
                (0, 0, HINTERSECT_LO),
                (0, 0, VINTERSECT_LO),
            ],
            &[
                (0, 1, VINTERSECT_HI),
                (1, 0, HINTERSECT_HI),
                (1, 0, HINTERSECT_LO),
                (0, 1, VINTERSECT_LO),
            ],
        ],
        &[
            &[
                (0, 0, VINTERSECT_HI),
                (1, 0, HINTERSECT_HI),
                (1, 0, HINTERSECT_LO),
                (0, 0, VINTERSECT_LO),
            ],
            &[
                (0, 1, VINTERSECT_HI),
                (0, 0, HINTERSECT_HI),
                (0, 0, HINTERSECT_LO),
                (0, 1, VINTERSECT_LO),
            ],
        ],
        &[&[
            (0, 0, VINTERSECT_HI),
            (0, 0, HINTERSECT_HI),
            (0, 0, HINTERSECT_LO),
            (0, 1, VINTERSECT_LO),
            (0, 1, VINTERSECT_HI),
            (1, 0, HINTERSECT_HI),
            (1, 0, HINTERSECT_LO),
            (0, 0, VINTERSECT_LO),
        ]],
    ),
    Band::Hi(
        &[
            &[(1, 0, GRID), (0, 0, VINTERSECT_HI), (1, 0, HINTERSECT_HI)],
            &[
                (0, 1, VINTERSECT_HI),
                (0, 0, HINTERSECT_HI),
                (0, 0, HINTERSECT_LO),
                (0, 1, VINTERSECT_LO),
            ],
        ],
        &[&[
            (1, 0, GRID),
            (0, 0, VINTERSECT_HI),
            (0, 0, HINTERSECT_HI),
            (0, 0, HINTERSECT_LO),
            (0, 1, VINTERSECT_LO),
            (0, 1, VINTERSECT_HI),
            (1, 0, HINTERSECT_HI),
        ]],
    ),
    Band::All(&[&[
        (0, 1, VINTERSECT_HI),
        (0, 0, HINTERSECT_HI),
        (0, 0, HINTERSECT_LO),
        (0, 1, VINTERSECT_LO),
    ]]),
    Band::All(&[&[
        (0, 1, GRID),
        (0, 1, VINTERSECT_LO),
        (0, 0, VINTERSECT_LO),
        (0, 0, VINTERSECT_HI),
        (0, 0, HINTERSECT_HI),
    ]]),
    Band::All(&[&[
        (1, 0, GRID),
        (0, 0, VINTERSECT_HI),
        (0, 0, HINTERSECT_HI),
        (0, 1, GRID),
        (0, 1, VINTERSECT_LO),
        (1, 0, HINTERSECT_LO),
    ]]),
    Band::All(&[&[
        (0, 1, GRID),
        (0, 1, VINTERSECT_LO),
        (1, 0, HINTERSECT_LO),
        (1, 0, HINTERSECT_HI),
        (0, 0, HINTERSECT_HI),
    ]]),
    Band::All(&[&[
        (0, 1, GRID),
        (1, 1, GRID),
        (1, 0, HINTERSECT_LO),
        (0, 0, VINTERSECT_LO),
        (0, 0, VINTERSECT_HI),
        (0, 0, HINTERSECT_HI),
    ]]),
    Band::All(&[&[
        (1, 0, GRID),
        (0, 0, VINTERSECT_HI),
        (0, 0, HINTERSECT_HI),
        (0, 1, GRID),
        (1, 1, GRID),
    ]]),
    Band::All(&[&[
        (0, 0, HINTERSECT_HI),
        (0, 1, GRID),
        (1, 1, GRID),
        (1, 0, HINTERSECT_HI),
    ]]),
    Band::Hi(
        &[
            &[(0, 1, GRID), (0, 1, VINTERSECT_HI), (0, 0, HINTERSECT_HI)],
            &[
                (0, 0, VINTERSECT_HI),
                (1, 0, HINTERSECT_HI),
                (1, 0, HINTERSECT_LO),
                (0, 0, VINTERSECT_LO),
            ],
        ],
        &[&[
            (0, 1, GRID),
            (0, 1, VINTERSECT_HI),
            (1, 0, HINTERSECT_HI),
            (1, 0, HINTERSECT_LO),
            (0, 0, VINTERSECT_LO),
            (0, 0, VINTERSECT_HI),
            (0, 0, HINTERSECT_HI),
        ]],
    ),
    Band::Hi(
        &[
            &[(1, 0, GRID), (0, 0, VINTERSECT_HI), (1, 0, HINTERSECT_HI)],
            &[(0, 1, GRID), (0, 1, VINTERSECT_HI), (0, 0, HINTERSECT_HI)],
        ],
        &[&[
            (1, 0, GRID),
            (0, 0, VINTERSECT_HI),
            (0, 0, HINTERSECT_HI),
            (0, 1, GRID),
            (0, 1, VINTERSECT_HI),
            (1, 0, HINTERSECT_HI),
        ]],
    ),
    Band::All(&[&[(0, 0, HINTERSECT_HI), (0, 1, GRID), (0, 1, VINTERSECT_HI)]]),
    Band::All(&[&[
        (0, 0, VINTERSECT_HI),
        (0, 1, VINTERSECT_HI),
        (0, 1, VINTERSECT_LO),
        (0, 0, VINTERSECT_LO),
    ]]),
    Band::All(&[&[
        (1, 0, GRID),
        (0, 0, VINTERSECT_HI),
        (0, 1, VINTERSECT_HI),
        (0, 1, VINTERSECT_LO),
        (1, 0, HINTERSECT_LO),
    ]]),
    Band::All(&[&[
        (1, 0, HINTERSECT_HI),
        (0, 1, VINTERSECT_HI),
        (0, 1, VINTERSECT_LO),
        (1, 0, HINTERSECT_LO),
    ]]),
    Band::All(&[&[
        (0, 0, VINTERSECT_HI),
        (0, 1, VINTERSECT_HI),
        (1, 1, GRID),
        (1, 0, HINTERSECT_LO),
        (0, 0, VINTERSECT_LO),
    ]]),
    Band::All(&[&[
        (0, 0, VINTERSECT_HI),
        (0, 1, VINTERSECT_HI),
        (1, 1, GRID),
        (1, 0, GRID),
    ]]),
    Band::All(&[&[(0, 1, VINTERSECT_HI), (1, 1, GRID), (1, 0, HINTERSECT_HI)]]),
    Band::All(&[&[
        (0, 0, VINTERSECT_HI),
        (1, 0, HINTERSECT_HI),
        (1, 0, HINTERSECT_LO),
        (0, 0, VINTERSECT_LO),
    ]]),
    Band::All(&[&[(0, 0, VINTERSECT_HI), (1, 0, HINTERSECT_HI), (1, 0, GRID)]]),
    Band::All(&[]),
];

/// The isobander's `calculate_contour` cells between `vlo` and `vhi`, over
/// the row-major `nrow` by `ncol` matrix `z`: each cell's corners
/// ternarized into an index (0 where a corner is not finite) and its
/// elementary polygons, row by row as they are merged.
fn band_polygons(
    nrow: usize,
    ncol: usize,
    z: &[f64],
    vlo: f64,
    vhi: f64,
) -> Vec<(usize, usize, Polygons)> {
    let mut cells = Vec::new();
    if nrow < 2 || ncol < 2 {
        return cells;
    }
    let t = |v: f64| usize::from(v >= vlo && v < vhi) + 2 * usize::from(v >= vhi);
    for r in 0..nrow - 1 {
        let top = &z[r * ncol..(r + 1) * ncol];
        let bottom = &z[(r + 1) * ncol..(r + 2) * ncol];
        for c in 0..ncol - 1 {
            let (tl, tr, bl, br) = (top[c], top[c + 1], bottom[c], bottom[c + 1]);
            let index = if !tl.is_finite() || !tr.is_finite() || !bl.is_finite() || !br.is_finite()
            {
                0
            } else {
                27 * t(tl) + 9 * t(tr) + 3 * t(br) + t(bl)
            };
            let central = || (tl + tr + bl + br) / 4.0;
            let polys = match BANDS[index] {
                Band::All(p) => p,
                Band::Lo(lo, other) => {
                    if central() < vlo {
                        lo
                    } else {
                        other
                    }
                }
                Band::Hi(hi, other) => {
                    if central() >= vhi {
                        hi
                    } else {
                        other
                    }
                }
                Band::LoHi(lo, hi, other) => {
                    let vc = central();
                    if vc < vlo {
                        lo
                    } else if vc >= vhi {
                        hi
                    } else {
                        other
                    }
                }
            };
            if !polys.is_empty() {
                cells.push((r, c, polys));
            }
        }
    }
    cells
}

/// isoband's `isobander` over a grid, one map reused across bands.
struct Isobander<'a> {
    grid_xyz: Grid<'a>,
    vlo: f64,
    vhi: f64,
    grid: LibcxxMap,
    tmp_poly: [GridPoint; 8],
    tmp_point_connect: [PointConnect; 8],
    tmp_poly_size: usize,
}

impl Isobander<'_> {
    /// `reset_grid`: the map cleared and the scratch connections reset.
    fn reset_grid(&mut self) {
        self.grid.clear();
        self.tmp_point_connect = [NEW_CONNECT; 8];
    }

    /// `poly_merge`: the elementary polygon in `tmp_poly` joined to the
    /// polygons already in the map. A point whose two neighbours both
    /// cancel is removed; one that continues an existing ring in one
    /// direction takes that ring's neighbour; and two rings meeting at one
    /// point without merging keep both pairs of neighbours (`altpoint`).
    fn poly_merge(&mut self) -> Result<(), String> {
        let n = self.tmp_poly_size;
        let mut to_delete = [false; 8];
        for i in 0..n {
            let next = self.tmp_poly[if i + 1 < n { i + 1 } else { 0 }];
            let prev = self.tmp_poly[if i >= 1 { i - 1 } else { n - 1 }];
            let tc = &mut self.tmp_point_connect[i];
            tc.altpoint = false;
            tc.next = next;
            tc.prev = prev;
            let p = self.tmp_poly[i];
            let nd = self.grid.find(p);
            if nd == NIL {
                continue;
            }
            let g = self.grid.nodes[nd as usize].val;
            if !g.altpoint {
                let score = 2 * usize::from(tc.next == g.prev) + usize::from(tc.prev == g.next);
                match score {
                    3 => to_delete[i] = true,
                    2 => tc.next = g.next,
                    1 => tc.prev = g.prev,
                    _ => {
                        tc.prev2 = g.prev;
                        tc.next2 = g.next;
                        tc.altpoint = true;
                    }
                }
            } else {
                let score = 8 * usize::from(tc.next == g.prev2)
                    + 4 * usize::from(tc.prev == g.next2)
                    + 2 * usize::from(tc.next == g.prev)
                    + usize::from(tc.prev == g.next);
                match score {
                    9 => {
                        tc.next = g.next2;
                        tc.prev = g.prev;
                    }
                    6 => {
                        tc.next = g.next;
                        tc.prev = g.prev2;
                    }
                    8 => {
                        tc.next2 = g.next2;
                        tc.prev2 = tc.prev;
                        tc.prev = g.prev;
                        tc.next = g.next;
                        tc.altpoint = true;
                    }
                    4 => {
                        tc.prev2 = g.prev2;
                        tc.next2 = tc.next;
                        tc.prev = g.prev;
                        tc.next = g.next;
                        tc.altpoint = true;
                    }
                    2 => {
                        tc.next = g.next;
                        tc.prev2 = g.prev2;
                        tc.next2 = g.next2;
                        tc.altpoint = true;
                    }
                    1 => {
                        tc.prev = g.prev;
                        tc.prev2 = g.prev2;
                        tc.next2 = g.next2;
                        tc.altpoint = true;
                    }
                    _ => return Err(format!("undefined merging configuration: {score}\n")),
                }
            }
        }
        for i in 0..n {
            let p = self.tmp_poly[i];
            if to_delete[i] {
                self.grid.erase(p);
            } else {
                let idx = self.grid.get(p);
                self.grid.nodes[idx].val = self.tmp_point_connect[i];
            }
        }
        Ok(())
    }

    /// `calculate_contour` between `vlo` and `vhi`: the map reset, then each
    /// cell's elementary polygons (`poly_start`, `poly_add`) merged in
    /// order.
    fn calculate_contour(&mut self, cells: &[(usize, usize, Polygons)]) -> Result<(), String> {
        self.reset_grid();
        for &(r, c, polys) in cells {
            for poly in polys {
                for (i, &(dr, dc, t)) in poly.iter().enumerate() {
                    self.tmp_poly[i] = gp(r + dr as usize, c + dc as usize, t);
                }
                self.tmp_poly_size = poly.len();
                self.poly_merge()?;
            }
        }
        Ok(())
    }

    /// `collect`: in the map's iteration order, each point with a pair of
    /// neighbours not yet collected starts a ring (from its second pair
    /// when that is the one left), followed by `next` (`next2` where the
    /// point's second pair is the one entered from) back to its start.
    fn collect(&mut self, xs: &mut Vec<f64>, ys: &mut Vec<f64>, ids: &mut Vec<i32>) {
        let mut cur_id = 0;
        let mut it = self.grid.first;
        while it != NIL {
            let node = &self.grid.nodes[it as usize];
            let (key, v, next_it) = (node.key, node.val, node.next);
            if (v.collected && !v.altpoint) || (v.collected && v.collected2 && v.altpoint) {
                it = next_it;
                continue;
            }
            cur_id += 1;
            let start = key;
            let mut cur = start;
            let mut prev = if v.altpoint && !v.collected2 {
                v.prev2
            } else {
                v.prev
            };
            loop {
                let (px, py) = self.grid_xyz.coords(cur, self.vlo, self.vhi);
                xs.push(px);
                ys.push(py);
                ids.push(cur_id);
                let i = self.grid.get(cur);
                let g = &mut self.grid.nodes[i].val;
                let newcur = if g.altpoint && g.prev2 == prev {
                    g.collected2 = true;
                    g.next2
                } else {
                    g.collected = true;
                    g.next
                };
                prev = cur;
                cur = newcur;
                if cur == start {
                    break;
                }
            }
            it = next_it;
        }
    }
}

type Lines<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i64>>,
);

/// `isolines_impl`: for each level, the lines where `z` (`len(y)` rows by
/// `len(x)` columns) crosses it; the points of all levels one after the
/// other as `x`, `y` and line `id`, and each level's number of points.
#[pyfunction]
fn isolines_impl<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    z: PyReadonlyArray2<'py, f64>,
    value: PyReadonlyArray1<'py, f64>,
) -> PyResult<Lines<'py>> {
    let xv: Vec<f64> = x.as_array().iter().copied().collect();
    let yv: Vec<f64> = y.as_array().iter().copied().collect();
    let za = z.as_array();
    let (nrow, ncol) = za.dim();
    if xv.len() != ncol {
        return Err(PyValueError::new_err(
            "Number of x coordinates must match number of columns in density matrix.",
        ));
    }
    if yv.len() != nrow {
        return Err(PyValueError::new_err(
            "Number of y coordinates must match number of rows in density matrix.",
        ));
    }
    let zv: Vec<f64> = za.iter().copied().collect();
    let values: Vec<f64> = value.as_array().iter().copied().collect();
    let out = py.allow_threads(|| {
        // a level's cells depend on nothing else, so large grids classify
        // the levels in parallel; the merges share one map, in level order
        let segments: Vec<Vec<Segment>> = if nrow * ncol >= PAR_CELLS && values.len() > 1 {
            use rayon::prelude::*;
            values
                .par_iter()
                .map(|&v| contour_segments(nrow, ncol, &zv, v))
                .collect()
        } else {
            values
                .iter()
                .map(|&v| contour_segments(nrow, ncol, &zv, v))
                .collect()
        };
        let mut il = Isoliner {
            grid_xyz: Grid {
                ncol,
                x: &xv,
                y: &yv,
                z: &zv,
            },
            vlo: 0.0,
            grid: LibcxxMap::new(),
        };
        let (mut xs, mut ys, mut ids) = (Vec::new(), Vec::new(), Vec::new());
        let mut counts = Vec::with_capacity(values.len());
        for (&v, segs) in values.iter().zip(&segments) {
            il.vlo = v;
            il.calculate_contour(segs)?;
            let before = xs.len();
            il.collect(&mut xs, &mut ys, &mut ids);
            counts.push((xs.len() - before) as i64);
        }
        Ok::<_, &'static str>((xs, ys, ids, counts))
    });
    let (xs, ys, ids, counts) = out.map_err(PyValueError::new_err)?;
    Ok((
        xs.into_pyarray(py),
        ys.into_pyarray(py),
        ids.into_pyarray(py),
        counts.into_pyarray(py),
    ))
}

/// `isobands_impl`: for each band between `value_low[i]` and
/// `value_high[i]`, the polygons of `z` (`len(y)` rows by `len(x)`
/// columns) within it, after the one contour between 0 and 0 that the
/// isobander's construction leaves its map sized by; the points of all
/// bands one after the other as `x`, `y` and ring `id`, and each band's
/// number of points.
#[pyfunction]
fn isobands_impl<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    z: PyReadonlyArray2<'py, f64>,
    value_low: PyReadonlyArray1<'py, f64>,
    value_high: PyReadonlyArray1<'py, f64>,
) -> PyResult<Lines<'py>> {
    let xv: Vec<f64> = x.as_array().iter().copied().collect();
    let yv: Vec<f64> = y.as_array().iter().copied().collect();
    let za = z.as_array();
    let (nrow, ncol) = za.dim();
    if xv.len() != ncol {
        return Err(PyValueError::new_err(
            "Number of x coordinates must match number of columns in density matrix.",
        ));
    }
    if yv.len() != nrow {
        return Err(PyValueError::new_err(
            "Number of y coordinates must match number of rows in density matrix.",
        ));
    }
    let lows: Vec<f64> = value_low.as_array().iter().copied().collect();
    let highs: Vec<f64> = value_high.as_array().iter().copied().collect();
    if lows.len() != highs.len() {
        return Err(PyValueError::new_err(
            "Vectors of low and high values must have the same number of elements.",
        ));
    }
    let zv: Vec<f64> = za.iter().copied().collect();
    let out = py.allow_threads(|| {
        let mut bands: Vec<(f64, f64)> = vec![(0.0, 0.0)];
        bands.extend(lows.iter().copied().zip(highs.iter().copied()));
        // a band's cells depend on nothing else, so large grids classify
        // the bands in parallel; the merges share one map, in band order
        let cells: Vec<Vec<(usize, usize, Polygons)>> =
            if nrow * ncol >= PAR_CELLS && bands.len() > 2 {
                use rayon::prelude::*;
                bands
                    .par_iter()
                    .map(|&(lo, hi)| band_polygons(nrow, ncol, &zv, lo, hi))
                    .collect()
            } else {
                bands
                    .iter()
                    .map(|&(lo, hi)| band_polygons(nrow, ncol, &zv, lo, hi))
                    .collect()
            };
        let mut ib = Isobander {
            grid_xyz: Grid {
                ncol,
                x: &xv,
                y: &yv,
                z: &zv,
            },
            vlo: 0.0,
            vhi: 0.0,
            grid: LibcxxMap::new(),
            tmp_poly: [NONE; 8],
            tmp_point_connect: [NEW_CONNECT; 8],
            tmp_poly_size: 0,
        };
        ib.calculate_contour(&cells[0])?;
        let (mut xs, mut ys, mut ids) = (Vec::new(), Vec::new(), Vec::new());
        let mut counts = Vec::with_capacity(lows.len());
        for (&(lo, hi), band) in bands[1..].iter().zip(&cells[1..]) {
            ib.vlo = lo;
            ib.vhi = hi;
            ib.calculate_contour(band)?;
            let before = xs.len();
            ib.collect(&mut xs, &mut ys, &mut ids);
            counts.push((xs.len() - before) as i64);
        }
        Ok::<_, String>((xs, ys, ids, counts))
    });
    let (xs, ys, ids, counts) = out.map_err(PyValueError::new_err)?;
    Ok((
        xs.into_pyarray(py),
        ys.into_pyarray(py),
        ids.into_pyarray(py),
        counts.into_pyarray(py),
    ))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(isolines_impl, m)?)?;
    m.add_function(wrap_pyfunction!(isobands_impl, m)?)?;
    Ok(())
}
