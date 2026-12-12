//! vroom's double parser, `bsd_strtod` (vroom_dbl.cc), which readr reads
//! every double column with, over a column's fields laid end to end.
//!
//! At most 18 mantissa digits count, leading zeros included; their value is
//! `fma(frac1, 1e9, frac2)` as R's arm64 build fuses it; the decimal
//! exponent wraps at 32 bits as the compiled `int` does, its magnitude is
//! clamped to 307 by an unsigned comparison, and it is applied as one
//! product or quotient of the powers `10^(2^i)`.

use crate::nmath::util::rfma;
use crate::par::PAR_THRESHOLD;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;

const POW10: [f64; 9] = [1e1, 1e2, 1e4, 1e8, 1e16, 1e32, 1e64, 1e128, 1e256];

#[inline]
fn digit(c: u8) -> bool {
    c.is_ascii_digit()
}

/// The double `b` spells, or `None` where vroom gives `NA_REAL`.
pub fn bsd_strtod(b: &[u8], decimal_mark: u8) -> Option<f64> {
    let n = b.len();
    if n == 0 {
        return None;
    }
    let mut sign = false;
    let mut p = 0usize;
    if b[0] == b'-' {
        sign = true;
        p = 1;
    } else if b[0] == b'+' {
        p = 1;
    }
    if n - p == 3 {
        let t = [
            b[p].to_ascii_lowercase(),
            b[p + 1].to_ascii_lowercase(),
            b[p + 2].to_ascii_lowercase(),
        ];
        if &t == b"nan" {
            return Some(f64::NAN);
        }
        if &t == b"inf" {
            return Some(if sign {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            });
        }
    }
    if p == n || !(digit(b[p]) || b[p] == decimal_mark) {
        return None;
    }
    let mut dec_pt: i32 = -1;
    let mut mant: i32 = 0;
    while p < n {
        let c = b[p];
        if !digit(c) {
            if c != decimal_mark || dec_pt >= 0 {
                break;
            }
            dec_pt = mant;
        }
        mant += 1;
        p += 1;
    }
    let p_exp = p;
    p -= mant as usize;
    if dec_pt < 0 {
        dec_pt = mant;
    } else {
        mant -= 1;
    }
    if mant > 18 {
        mant = 18;
    }
    let frac_exp = dec_pt - mant;
    if mant == 0 {
        return None;
    }
    let mut frac1: i32 = 0;
    while mant > 9 && p < n {
        let mut c = b[p];
        p += 1;
        if c == decimal_mark {
            c = b[p];
            p += 1;
        }
        frac1 = frac1 * 10 + (c as i32 - b'0' as i32);
        mant -= 1;
    }
    let mut frac2: i32 = 0;
    while mant > 0 && p < n {
        let mut c = b[p];
        p += 1;
        if c == decimal_mark {
            c = b[p];
            p += 1;
        }
        frac2 = frac2 * 10 + (c as i32 - b'0' as i32);
        mant -= 1;
    }
    let mut fraction = rfma(frac1 as f64, 1e9, frac2 as f64);
    p = p_exp;
    let mut exp: i32 = 0;
    let mut exp_neg = false;
    if p < n && b"EeSsFfDdLl".contains(&b[p]) {
        p += 1;
        if p < n && b[p] == b'-' {
            exp_neg = true;
            p += 1;
        } else if p < n && b[p] == b'+' {
            p += 1;
        }
        while p < n && digit(b[p]) {
            exp = exp.wrapping_mul(10).wrapping_add(b[p] as i32 - b'0' as i32);
            p += 1;
        }
    }
    let exp = if exp_neg {
        frac_exp.wrapping_sub(exp)
    } else {
        frac_exp.wrapping_add(exp)
    };
    let mut mag = exp.wrapping_abs() as u32;
    if mag > 307 {
        mag = 307;
    }
    let mut dbl = 1.0f64;
    let mut i = 0usize;
    while mag != 0 {
        if mag & 1 != 0 {
            dbl *= POW10[i];
        }
        mag >>= 1;
        i += 1;
    }
    fraction = if exp < 0 {
        fraction / dbl
    } else {
        fraction * dbl
    };
    if p != n {
        return None;
    }
    Some(if sign { -fraction } else { fraction })
}

/// `bsd_strtod` over fields `0..vals.len()`, `field(k)` the bytes of field
/// `k` or `None` where it is missing: each value and whether it read as a
/// number go in `vals` and `ok`, and the count of present fields that did
/// not read is returned.
fn fill<'a, F>(field: F, mark: u8, vals: &mut [f64], ok: &mut [bool]) -> usize
where
    F: Fn(usize) -> Option<&'a [u8]> + Sync,
{
    const CHUNK: usize = 4096;
    let run = |base: usize, v: &mut [f64], o: &mut [bool]| -> usize {
        let mut bad = 0usize;
        for (k, (vk, ok_k)) in v.iter_mut().zip(o.iter_mut()).enumerate() {
            if let Some(b) = field(base + k) {
                match bsd_strtod(b, mark) {
                    Some(x) => {
                        *vk = x;
                        *ok_k = true;
                    }
                    None => bad += 1,
                }
            }
        }
        bad
    };
    if vals.len() >= PAR_THRESHOLD {
        vals.par_chunks_mut(CHUNK)
            .zip(ok.par_chunks_mut(CHUNK))
            .enumerate()
            .map(|(c, (v, o))| run(c * CHUNK, v, o))
            .sum()
    } else {
        run(0, vals, ok)
    }
}

/// `bsd_strtod` over the fields laid end to end in `buf`, field `k` the next
/// `lens[k]` bytes, or missing where `lens[k] < 0`: the values, and whether
/// each field read as a number.
#[pyfunction]
fn vroom_strtod<'py>(
    py: Python<'py>,
    buf: &Bound<'py, PyBytes>,
    lens: PyReadonlyArray1<'py, i64>,
    decimal_mark: u8,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<bool>>)> {
    let bytes = buf.as_bytes();
    let lens = lens.as_slice()?;
    let m = lens.len();
    let mut start = Vec::with_capacity(m);
    let mut at = 0usize;
    for &ln in lens {
        start.push(at);
        if ln > 0 {
            at += ln as usize;
        }
    }
    if at > bytes.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "field lengths run past the buffer",
        ));
    }
    let mut vals = vec![0.0f64; m];
    let mut ok = vec![false; m];
    py.allow_threads(|| {
        fill(
            |k| {
                let ln = lens[k];
                (ln >= 0).then(|| &bytes[start[k]..start[k] + ln as usize])
            },
            decimal_mark,
            &mut vals,
            &mut ok,
        )
    });
    Ok((vals.into_pyarray(py), ok.into_pyarray(py)))
}

/// The Arrow C data interface's structs (arrow.apache.org, "The Arrow C data
/// interface" and "The Arrow C stream interface"), each released on drop.
mod ffi {
    use std::ffi::{c_char, c_int, c_void};

    #[repr(C)]
    pub struct Schema {
        pub format: *const c_char,
        pub name: *const c_char,
        pub metadata: *const c_char,
        pub flags: i64,
        pub n_children: i64,
        pub children: *mut *mut Schema,
        pub dictionary: *mut Schema,
        pub release: Option<unsafe extern "C" fn(*mut Schema)>,
        pub private_data: *mut c_void,
    }

    #[repr(C)]
    pub struct Array {
        pub length: i64,
        pub null_count: i64,
        pub offset: i64,
        pub n_buffers: i64,
        pub n_children: i64,
        pub buffers: *mut *const c_void,
        pub children: *mut *mut Array,
        pub dictionary: *mut Array,
        pub release: Option<unsafe extern "C" fn(*mut Array)>,
        pub private_data: *mut c_void,
    }

    #[repr(C)]
    pub struct Stream {
        pub get_schema: Option<unsafe extern "C" fn(*mut Stream, *mut Schema) -> c_int>,
        pub get_next: Option<unsafe extern "C" fn(*mut Stream, *mut Array) -> c_int>,
        pub get_last_error: Option<unsafe extern "C" fn(*mut Stream) -> *const c_char>,
        pub release: Option<unsafe extern "C" fn(*mut Stream)>,
        pub private_data: *mut c_void,
    }

    macro_rules! released_on_drop {
        ($t:ty) => {
            impl Drop for $t {
                fn drop(&mut self) {
                    if let Some(release) = self.release {
                        // SAFETY: the producer's own release callback, called
                        // once, on the struct it filled.
                        unsafe { release(self) };
                    }
                }
            }
        };
    }
    released_on_drop!(Schema);
    released_on_drop!(Array);
    released_on_drop!(Stream);

    macro_rules! empty {
        ($t:ty) => {
            impl $t {
                /// The struct a consumer hands a producer to fill.
                pub fn empty() -> Self {
                    // SAFETY: every field is a raw pointer, an integer or an
                    // `Option` of a function pointer, for which all zeros is
                    // null, 0 or `None`.
                    unsafe { std::mem::zeroed() }
                }
            }
        };
    }
    empty!(Schema);
    empty!(Array);
}

/// How a string column's chunks lay out their fields.
#[derive(Clone, Copy)]
enum Layout {
    /// `vu`/`vz`: 16-byte views, inline up to 12 bytes, else a buffer index
    /// and an offset into the variadic data buffers.
    View,
    /// `u`/`z`: 32-bit offsets into one data buffer.
    Offsets32,
    /// `U`/`Z`: 64-bit offsets into one data buffer.
    Offsets64,
}

/// A byte slice over `len` bytes at `ptr`, empty when `len` is 0 (where a
/// producer may leave the pointer null).
///
/// # Safety
/// `ptr` must address `len` readable bytes that outlive `'a`.
unsafe fn bytes<'a>(ptr: *const std::ffi::c_void, len: usize) -> &'a [u8] {
    if len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(ptr as *const u8, len)
    }
}

/// One chunk of a string column: its validity bits, if any, the index of
/// its first field in them (the array's `offset`), and where its fields lie.
struct Chunk<'a> {
    valid: Option<&'a [u8]>,
    off: usize,
    fields: Fields<'a>,
}

enum Fields<'a> {
    View {
        views: &'a [u8],
        data: Vec<&'a [u8]>,
    },
    Offsets32 {
        offs: &'a [i32],
        data: &'a [u8],
    },
    Offsets64 {
        offs: &'a [i64],
        data: &'a [u8],
    },
}

impl<'a> Chunk<'a> {
    /// The chunk `a` of `layout` as slices over its buffers.
    ///
    /// # Safety
    /// `a` must be a live array of `layout`, as the Arrow C data interface
    /// lays it out, and outlive `'a`.
    unsafe fn new(a: &'a ffi::Array, layout: Layout) -> PyResult<Self> {
        let n = a.length as usize;
        let off = a.offset as usize;
        let nb = a.n_buffers as usize;
        if nb < 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "an Arrow string array with too few buffers",
            ));
        }
        let buf = std::slice::from_raw_parts(a.buffers, nb);
        let valid = (!buf[0].is_null()).then(|| bytes(buf[0], (off + n).div_ceil(8)));
        let fields = match layout {
            Layout::View => {
                let nvar = nb - 3;
                let lens: &[i64] = if nvar == 0 {
                    &[]
                } else {
                    std::slice::from_raw_parts(buf[nb - 1] as *const i64, nvar)
                };
                Fields::View {
                    views: bytes(buf[1], 16 * (off + n)),
                    data: (0..nvar)
                        .map(|k| bytes(buf[2 + k], lens[k] as usize))
                        .collect(),
                }
            }
            Layout::Offsets32 => {
                let offs = std::slice::from_raw_parts(buf[1] as *const i32, off + n + 1);
                Fields::Offsets32 {
                    offs,
                    data: bytes(buf[2], offs[off + n] as usize),
                }
            }
            Layout::Offsets64 => {
                let offs = std::slice::from_raw_parts(buf[1] as *const i64, off + n + 1);
                Fields::Offsets64 {
                    offs,
                    data: bytes(buf[2], offs[off + n] as usize),
                }
            }
        };
        Ok(Chunk { valid, off, fields })
    }

    /// `bsd_strtod` over the chunk's fields into `vals` and `ok`, as [`fill`].
    fn fill(&self, mark: u8, vals: &mut [f64], ok: &mut [bool]) -> usize {
        let present = |j: usize| self.valid.is_none_or(|v| v[j >> 3] >> (j & 7) & 1 == 1);
        let off = self.off;
        match &self.fields {
            Fields::View { views, data } => fill(
                |i| {
                    let j = off + i;
                    if !present(j) {
                        return None;
                    }
                    let v = &views[16 * j..16 * j + 16];
                    let len = i32::from_ne_bytes([v[0], v[1], v[2], v[3]]) as usize;
                    Some(if len <= 12 {
                        &v[4..4 + len]
                    } else {
                        let k = i32::from_ne_bytes([v[8], v[9], v[10], v[11]]) as usize;
                        let o = i32::from_ne_bytes([v[12], v[13], v[14], v[15]]) as usize;
                        &data[k][o..o + len]
                    })
                },
                mark,
                vals,
                ok,
            ),
            Fields::Offsets32 { offs, data } => fill(
                |i| {
                    let j = off + i;
                    present(j).then(|| &data[offs[j] as usize..offs[j + 1] as usize])
                },
                mark,
                vals,
                ok,
            ),
            Fields::Offsets64 { offs, data } => fill(
                |i| {
                    let j = off + i;
                    present(j).then(|| &data[offs[j] as usize..offs[j + 1] as usize])
                },
                mark,
                vals,
                ok,
            ),
        }
    }
}

/// `bsd_strtod` over a string column read through its Arrow C stream
/// (`__arrow_c_stream__`, as polars exports a `Series`), its fields taken
/// where they lie: the values, whether each field read as a number, and how
/// many present fields did not.
#[pyfunction]
fn vroom_strtod_arrow<'py>(
    py: Python<'py>,
    col: &Bound<'py, PyAny>,
    decimal_mark: u8,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<bool>>, usize)> {
    use pyo3::exceptions::{PyTypeError, PyValueError};
    use pyo3::types::{PyCapsule, PyCapsuleMethods};

    let cap = col.call_method0("__arrow_c_stream__")?;
    let cap = cap.downcast::<PyCapsule>()?;
    if cap.name()? != Some(c"arrow_array_stream") {
        return Err(PyTypeError::new_err("not an Arrow C stream capsule"));
    }
    let raw = cap.pointer() as *mut ffi::Stream;
    // SAFETY: the capsule holds a stream the producer filled; moving it out
    // and clearing the capsule's release callback hands its ownership here,
    // as the PyCapsule interface prescribes.
    let mut stream = unsafe {
        let s = std::ptr::read(raw);
        (*raw).release = None;
        s
    };
    let error = |stream: &mut ffi::Stream, what: &str| -> PyErr {
        let msg = stream
            .get_last_error
            // SAFETY: the producer's callback on its own live stream.
            .map(|f| unsafe { f(stream) })
            .filter(|p| !p.is_null())
            // SAFETY: a NUL-terminated string the producer keeps alive.
            .map(|p| {
                unsafe { std::ffi::CStr::from_ptr(p) }
                    .to_string_lossy()
                    .into_owned()
            })
            .unwrap_or_default();
        PyValueError::new_err(format!("Arrow stream {what} failed: {msg}"))
    };
    let (Some(get_schema), Some(get_next)) = (stream.get_schema, stream.get_next) else {
        return Err(PyValueError::new_err("a released Arrow stream"));
    };
    let mut schema = ffi::Schema::empty();
    // SAFETY: the producer's callbacks on its own live stream.
    if unsafe { get_schema(&mut stream, &mut schema) } != 0 {
        return Err(error(&mut stream, "get_schema"));
    }
    // SAFETY: a filled schema's format is a NUL-terminated string.
    let layout = match unsafe { std::ffi::CStr::from_ptr(schema.format) }.to_bytes() {
        b"vu" | b"vz" => Layout::View,
        b"u" | b"z" => Layout::Offsets32,
        b"U" | b"Z" => Layout::Offsets64,
        f => {
            return Err(PyTypeError::new_err(format!(
                "not a string column (Arrow format {:?})",
                String::from_utf8_lossy(f)
            )))
        }
    };
    let mut arrays: Vec<ffi::Array> = Vec::new();
    loop {
        let mut a = ffi::Array::empty();
        // SAFETY: as above.
        if unsafe { get_next(&mut stream, &mut a) } != 0 {
            return Err(error(&mut stream, "get_next"));
        }
        if a.release.is_none() {
            break;
        }
        arrays.push(a);
    }
    let chunks = arrays
        .iter()
        // SAFETY: each is a live chunk of the format the schema names, kept
        // alive by `arrays` past the parse.
        .map(|a| unsafe { Chunk::new(a, layout) })
        .collect::<PyResult<Vec<_>>>()?;
    let total: usize = arrays.iter().map(|a| a.length as usize).sum();
    let mut vals = vec![0.0f64; total];
    let mut ok = vec![false; total];
    let mut parts = Vec::with_capacity(chunks.len());
    let (mut v_rest, mut o_rest) = (&mut vals[..], &mut ok[..]);
    for (c, a) in chunks.iter().zip(&arrays) {
        let (v, vr) = v_rest.split_at_mut(a.length as usize);
        let (o, or) = o_rest.split_at_mut(a.length as usize);
        parts.push((c, v, o));
        (v_rest, o_rest) = (vr, or);
    }
    let bad = py.allow_threads(|| {
        parts
            .into_par_iter()
            .map(|(c, v, o)| c.fill(decimal_mark, v, o))
            .sum::<usize>()
    });
    Ok((vals.into_pyarray(py), ok.into_pyarray(py), bad))
}

/// Whether some pair of adjacent bytes of `b` is one where vroom's field
/// rules can read the text differently from polars: whitespace next to a
/// delimiter, line end or quote (`trim`), a line end before a blank or
/// whitespace-led line (`skip_empty`), a carriage return not ending a line,
/// or the first byte of `comment`. A `false` means the pass would change
/// nothing; a `true` may still not.
fn needs_fields_pass(
    b: &[u8],
    delim: u8,
    quote: u8,
    comment: Option<u8>,
    trim: bool,
    skip_empty: bool,
) -> bool {
    let n = b.len();
    if n == 0 {
        return false;
    }
    let ws = |x: u8| (x == b' ') | (x == b'\t') | (x == 0);
    let (first, last) = (b[0], b[n - 1]);
    if (trim && ws(first))
        || (skip_empty && matches!(first, b'\n' | b'\r' | b' ' | b'\t'))
        || (trim && ws(last))
        || last == b'\r'
        || comment == Some(last)
    {
        return true;
    }
    let (cm, has_cm) = (comment.unwrap_or(0), comment.is_some());
    let block = |lo: usize, hi: usize| -> bool {
        let mut acc = false;
        for (&x, &y) in b[lo..hi].iter().zip(&b[lo + 1..hi + 1]) {
            let dx = (x == delim) | (x == b'\n') | (x == b'\r') | (x == quote);
            let dy = (y == delim) | (y == b'\n') | (y == b'\r') | (y == quote);
            let blank = (x == b'\n') & ((y == b'\n') | (y == b'\r') | (y == b' ') | (y == b'\t'));
            acc |= (has_cm & (x == cm))
                | ((x == b'\r') & (y != b'\n'))
                | (trim & ((ws(x) & dy) | (dx & ws(y))))
                | (skip_empty & blank);
        }
        acc
    };
    const CHUNK: usize = 1 << 18;
    let m = n - 1;
    if m >= 4 * CHUNK {
        (0..m.div_ceil(CHUNK))
            .into_par_iter()
            .any(|k| block(k * CHUNK, ((k + 1) * CHUNK).min(m)))
    } else {
        block(0, m)
    }
}

/// vroom 1.7.1's reading of a delimited text, field by field
/// (delimited_index.h `index_region`, delimited_index.cc `get_trimmed_val`
/// and `get_escaped_string`, utils.h `find_first_line`), written back out as
/// plain CSV for polars: one record per line, a field quoted where it was or
/// where its value holds a quote or carriage return, quotes doubled.
struct FieldsPass<'a> {
    b: &'a [u8],
    delim: u8,
    quote: u8,
    comment: &'a [u8],
    trim: bool,
    skip_empty: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum CsvState {
    RecordStart,
    FieldStart,
    Unquoted,
    Quoted,
    QuotedEnd,
}

impl FieldsPass<'_> {
    /// `skip_rest_of_line`: the index of the next `\n` from `pos`, or the
    /// length.
    fn rest_of_line(&self, pos: usize) -> usize {
        self.b[pos.min(self.b.len())..]
            .iter()
            .position(|&c| c == b'\n')
            .map_or(self.b.len(), |k| pos + k)
    }

    /// `is_empty_line`: spaces, tabs and carriage returns up to a `\n`.
    fn is_empty_line(&self, pos: usize) -> bool {
        let b = self.b;
        if !self.skip_empty {
            return false;
        }
        let mut p = pos;
        while p < b.len() && matches!(b[p], b' ' | b'\t' | b'\r') {
            p += 1;
        }
        p < b.len() && b[p] == b'\n'
    }

    /// `is_comment`: `comment` starts at `pos`.
    fn is_comment(&self, pos: usize) -> bool {
        !self.comment.is_empty() && self.b[pos..].starts_with(self.comment)
    }

    /// `is_blank_or_comment_line`: (skip the line, the line is a comment).
    fn blank_or_comment(&self, pos: usize) -> (bool, bool) {
        let b = self.b;
        if !self.skip_empty && self.comment.is_empty() {
            return (false, false);
        }
        let at = |p: usize| b.get(p).copied();
        if self.skip_empty && matches!(at(pos), Some(b'\n' | b'\r')) {
            return (true, false);
        }
        let mut p = pos;
        while matches!(at(p), Some(b' ' | b'\t')) {
            p += 1;
        }
        if self.skip_empty && matches!(at(p), Some(b'\n' | b'\r')) {
            return (true, false);
        }
        if p < b.len() && self.is_comment(p) {
            return (true, true);
        }
        (false, false)
    }

    /// `find_next_non_quoted_newline`: the index of the line end after
    /// `start`, a `\n` in a CRLF pair, outside `quote` (none when 0).
    fn next_newline(&self, start: usize, quote: u8) -> usize {
        let b = self.b;
        let end = b.len() - 1;
        if start > end {
            return end;
        }
        let mut pos = start;
        let mut in_quote = false;
        while pos < end {
            match b[pos..]
                .iter()
                .position(|&c| c == b'\r' || c == b'\n' || (quote != 0 && c == quote))
            {
                None => return end,
                Some(k) => pos += k,
            }
            let c = b[pos];
            if c == b'\n' || c == b'\r' {
                if in_quote {
                    pos += 1;
                    continue;
                }
                if c == b'\n' {
                    return pos;
                }
                if pos < end && b[pos + 1] == b'\n' {
                    return pos + 1;
                }
                return pos;
            }
            in_quote = !in_quote;
            pos += 1;
        }
        pos.min(end)
    }

    /// `find_first_line`: past a UTF-8 byte-order mark, `skip` lines, then
    /// blank and comment lines.
    fn first_line(&self, mut skip: usize) -> usize {
        let b = self.b;
        let mut begin = if b.starts_with(b"\xEF\xBB\xBF") { 3 } else { 0 };
        let (mut should_skip, mut is_comment) = self.blank_or_comment(begin);
        while begin + 1 < b.len() && (should_skip || skip > 0) {
            begin = self.next_newline(begin, if is_comment { 0 } else { self.quote }) + 1;
            skip = skip.saturating_sub(1);
            (should_skip, is_comment) = self.blank_or_comment(begin);
        }
        begin
    }

    /// `get_trimmed_val` and `get_escaped_string` over the raw field
    /// `b[lo..hi]`, appended to `out` as a CSV field.
    fn field(&self, out: &mut Vec<u8>, lo: usize, hi: usize, is_last: bool) {
        let (b, q) = (self.b, self.quote);
        let (mut lo, mut hi) = (lo, hi);
        if is_last && lo < hi && b[hi - 1] == b'\r' {
            hi -= 1;
        }
        let space = |c: u8| matches!(c, b' ' | b'\t' | 0 | b'\r');
        let trim = |lo: &mut usize, hi: &mut usize| {
            while *lo != *hi && space(b[*lo]) {
                *lo += 1;
            }
            while *hi != *lo && space(b[*hi - 1]) {
                *hi -= 1;
            }
        };
        if self.trim {
            trim(&mut lo, &mut hi);
        }
        let mut has_quote = false;
        if q != 0 && lo < hi {
            has_quote = b[lo] == q;
            if has_quote {
                lo += 1;
                if hi != lo && b[hi - 1] == q {
                    hi -= 1;
                }
            }
            if self.trim {
                trim(&mut lo, &mut hi);
            }
        }
        let mut value: Vec<u8>;
        let v: &[u8] = if hi <= lo {
            &[]
        } else if has_quote {
            value = Vec::with_capacity(hi - lo);
            let (mut cur, mut prev) = (lo, lo);
            while cur < hi {
                if b[cur] == q {
                    value.extend_from_slice(&b[prev..cur]);
                    cur += 1;
                    prev = cur;
                }
                cur += 1;
            }
            value.extend_from_slice(&b[prev..cur.min(b.len())]);
            &value
        } else {
            &b[lo..hi]
        };
        if q != 0 && (has_quote || v.iter().any(|&c| c == q || c == b'\r' || c == b'\n')) {
            out.push(q);
            for &c in v {
                out.push(c);
                if c == q {
                    out.push(q);
                }
            }
            out.push(q);
        } else {
            out.extend_from_slice(v);
        }
    }

    /// `index_region` over `start..end` from a record start: each record's
    /// fields, delimiter-joined, one line each, and whether the region ended
    /// at a record start; at the end of the text (`last`), a record left open
    /// is written too.
    fn run(&self, start: usize, end: usize, last: bool) -> (Vec<u8>, bool) {
        use CsvState::*;
        let (b, n, q) = (self.b, end, self.quote);
        let mut out = Vec::with_capacity(n - start.min(n) + 16);
        let mut fields: Vec<(usize, usize)> = Vec::new();
        let emit = |out: &mut Vec<u8>, fields: &mut Vec<(usize, usize)>| {
            let k = fields.len();
            for (i, &(lo, hi)) in fields.iter().enumerate() {
                if i > 0 {
                    out.push(self.delim);
                }
                self.field(out, lo, hi, i + 1 == k);
            }
            out.push(b'\n');
            fields.clear();
        };
        let mut state = RecordStart;
        let mut lo = start;
        let mut pos = start;
        while pos < n {
            let c = b[pos];
            if state != Quoted && self.is_comment(pos) {
                if state != RecordStart {
                    fields.push((lo, pos));
                    emit(&mut out, &mut fields);
                }
                pos = self.rest_of_line(pos) + 1;
                state = RecordStart;
                continue;
            }
            if state == RecordStart {
                if self.is_empty_line(pos) {
                    pos = self.rest_of_line(pos) + 1;
                    continue;
                }
                lo = pos;
            }
            if state != Quoted && c == self.delim {
                state = FieldStart;
                fields.push((lo, pos));
                lo = pos + 1;
            } else if c == b'\n' {
                if state == Quoted {
                    pos += 1;
                    continue;
                }
                state = RecordStart;
                fields.push((lo, pos));
                emit(&mut out, &mut fields);
            } else if q != 0 && c == q {
                state = match state {
                    RecordStart | FieldStart | QuotedEnd => Quoted,
                    Unquoted => Unquoted,
                    Quoted => QuotedEnd,
                };
            } else {
                state = match state {
                    RecordStart | FieldStart | Unquoted => Unquoted,
                    Quoted => Quoted,
                    QuotedEnd => QuotedEnd,
                };
            }
            pos += 1;
        }
        if last && state != RecordStart {
            fields.push((lo, n));
            emit(&mut out, &mut fields);
        }
        (out, state == RecordStart)
    }

    /// [`run`](Self::run) from `start` to the end of the text, the text cut
    /// at line ends outside quotes, by the parity of the quotes before them,
    /// and the pieces read in parallel. The pieces are kept only if each but
    /// the last ended at a record start, so each began at one; otherwise, as
    /// where a quote stands inside an unquoted field, it is read in one run.
    fn run_all(&self, start: usize) -> Vec<u8> {
        const CHUNK: usize = 1 << 20;
        let (b, n, q) = (self.b, self.b.len(), self.quote);
        if n <= start + 2 * CHUNK {
            return self.run(start, n, true).0;
        }
        let nch = (n - start).div_ceil(CHUNK);
        let odd: Vec<bool> = (0..nch)
            .into_par_iter()
            .map(|k| {
                let lo = start + k * CHUNK;
                let hi = (lo + CHUNK).min(n);
                q != 0 && b[lo..hi].iter().filter(|&&c| c == q).count() % 2 == 1
            })
            .collect();
        let mut cuts = vec![start];
        let mut inq = false;
        for k in 1..nch {
            inq ^= odd[k - 1];
            let lo = start + k * CHUNK;
            if lo < *cuts.last().unwrap() {
                continue;
            }
            let mut local = inq;
            for (i, &c) in b[lo..].iter().enumerate() {
                if q != 0 && c == q {
                    local = !local;
                } else if c == b'\n' && !local {
                    let at = lo + i + 1;
                    if at < n {
                        cuts.push(at);
                    }
                    break;
                }
            }
        }
        cuts.push(n);
        let m = cuts.len() - 1;
        let pieces: Vec<(Vec<u8>, bool)> = (0..m)
            .into_par_iter()
            .map(|i| self.run(cuts[i], cuts[i + 1], i + 1 == m))
            .collect();
        if pieces[..m - 1].iter().all(|p| p.1) {
            let mut out = Vec::with_capacity(pieces.iter().map(|p| p.0.len()).sum());
            for p in &pieces {
                out.extend_from_slice(&p.0);
            }
            out
        } else {
            self.run(start, n, true).0
        }
    }
}

/// vroom's field rules over the delimited text `buf` (`trim_ws`,
/// `skip_empty_rows`, `comment`, `skip` lines after `skip_lines` raw ones),
/// as plain CSV for polars to read without skipping or comments; `None`
/// where they would read it as polars does, or where the first line ends in
/// a lone carriage return, which vroom takes for the line end and polars
/// does not.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn vroom_fields<'py>(
    py: Python<'py>,
    buf: pyo3::buffer::PyBuffer<u8>,
    delim: u8,
    quote: u8,
    comment: &[u8],
    skip_lines: usize,
    skip: usize,
    trim_ws: bool,
    skip_empty_rows: bool,
) -> PyResult<Option<Bound<'py, PyBytes>>> {
    if !buf.is_c_contiguous() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "the text must be a contiguous buffer",
        ));
    }
    let len = buf.len_bytes();
    // SAFETY: a C-contiguous buffer of `len` bytes, held by `buf` for the
    // call; only read.
    let all: &[u8] = if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(buf.buf_ptr() as *const u8, len) }
    };
    let out = py.allow_threads(|| {
        if !needs_fields_pass(
            all,
            delim,
            quote,
            comment.first().copied(),
            trim_ws,
            skip_empty_rows,
        ) && skip_lines == 0
        {
            return None;
        }
        let mut at = 0usize;
        for _ in 0..skip_lines {
            match all[at..].iter().position(|&c| c == b'\n') {
                Some(k) => at += k + 1,
                None => at = all.len(),
            }
        }
        let b = &all[at..];
        if let Some(k) = b.iter().position(|&c| c == b'\n' || c == b'\r') {
            if b[k] == b'\r' && b.get(k + 1) != Some(&b'\n') {
                return None;
            }
        }
        if b.is_empty() {
            return Some(Vec::new());
        }
        let pass = FieldsPass {
            b,
            delim,
            quote,
            comment,
            trim: trim_ws,
            skip_empty: skip_empty_rows,
        };
        Some(pass.run_all(pass.first_line(skip)))
    });
    Ok(out.map(|v| PyBytes::new(py, &v)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(vroom_strtod, m)?)?;
    m.add_function(wrap_pyfunction!(vroom_strtod_arrow, m)?)?;
    m.add_function(wrap_pyfunction!(vroom_fields, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::bsd_strtod;

    #[test]
    fn grammar_and_clamp() {
        assert_eq!(bsd_strtod(b"1.5e3", b'.'), Some(1500.0));
        assert_eq!(bsd_strtod(b"-.5", b'.'), Some(-0.5));
        assert_eq!(bsd_strtod(b"1.5d2", b'.'), Some(150.0));
        assert_eq!(bsd_strtod(b"1,5", b','), Some(1.5));
        assert_eq!(bsd_strtod(b"1.5e400", b'.'), Some(1.5e308));
        assert_eq!(bsd_strtod(b"-inf", b'.'), Some(f64::NEG_INFINITY));
        assert!(bsd_strtod(b"NaN", b'.').unwrap().is_nan());
        for bad in [&b""[..], b".", b"-", b"1.5x", b"Infinity", b"1.2.3"] {
            assert_eq!(bsd_strtod(bad, b'.'), None);
        }
    }
}
