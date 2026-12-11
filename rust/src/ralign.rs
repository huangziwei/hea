//! Double buffers laid out where R puts the data of a double vector of the
//! same length: 8 bytes past a 16-byte boundary for lengths 2 to 16 (R's
//! small-vector pools); for longer vectors 48 bytes, R's vector header, past
//! the start of a malloc block, which macOS malloc puts on a 512-byte
//! boundary once the block exceeds 1008 bytes. The vendor BLAS rounds by its
//! operands' addresses (`ddot` by its second operand's mod 16, and on vectors
//! of a thousand elements by their addresses mod 256), so ports that hand R
//! vectors to the BLAS place their copies the same way.

/// Where the data of a double vector of more than 16 elements starts,
/// relative to a boundary of [`R_LONG_MOD`] bytes.
const R_LONG_OFF: usize = 48;
const R_LONG_MOD: usize = 512;

#[derive(Default)]
pub(crate) struct RVec {
    buf: Vec<f64>,
    off: usize,
    len: usize,
}

impl RVec {
    /// `len` zeros at R's alignment for that length.
    pub(crate) fn zeros(len: usize) -> Self {
        match len {
            2..=16 => Self::at_mod(len, 8, 16),
            0 | 1 => Self::at_mod(len, 0, 16),
            _ => Self::at_mod(len, R_LONG_OFF, R_LONG_MOD),
        }
    }

    /// `len` zeros on a 16-byte boundary, where C's `calloc` puts them.
    #[cfg(vendor_blas)]
    pub(crate) fn zeros_aligned(len: usize) -> Self {
        Self::at_mod(len, 0, 16)
    }

    /// `len` zeros `want` (0 or 8) bytes past a 16-byte boundary.
    pub(crate) fn at(len: usize, want: usize) -> Self {
        Self::at_mod(len, want, 16)
    }

    /// `len` zeros `want` bytes past a `modulus`-byte boundary (`want` a
    /// multiple of 8 below `modulus`).
    fn at_mod(len: usize, want: usize, modulus: usize) -> Self {
        let buf = vec![0.0f64; len + modulus / 8];
        let addr = buf.as_ptr() as usize;
        let off = ((want + modulus - addr % modulus) % modulus) / 8;
        RVec { buf, off, len }
    }

    /// A copy of `s` at R's alignment for its length.
    pub(crate) fn from_slice(s: &[f64]) -> Self {
        let mut v = Self::zeros(s.len());
        v.as_mut_slice().copy_from_slice(s);
        v
    }

    pub(crate) fn as_slice(&self) -> &[f64] {
        &self.buf[self.off..self.off + self.len]
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.buf[self.off..self.off + self.len]
    }
}

/// A copy at the same address mod 512 as the original, standing in for the
/// R memory the original stands for.
impl Clone for RVec {
    fn clone(&self) -> Self {
        let want = (self.as_slice().as_ptr() as usize) % R_LONG_MOD;
        let mut v = RVec::at_mod(self.len, want, R_LONG_MOD);
        v.as_mut_slice().copy_from_slice(self.as_slice());
        v
    }
}

impl std::ops::Deref for RVec {
    type Target = [f64];
    fn deref(&self) -> &[f64] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for RVec {
    fn deref_mut(&mut self) -> &mut [f64] {
        self.as_mut_slice()
    }
}
