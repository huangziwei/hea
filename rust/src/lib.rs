#![allow(unused_assignments)]
#![allow(
    clippy::int_plus_one,
    clippy::nonminimal_bool,
    clippy::excessive_precision,
    clippy::approx_constant,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::needless_range_loop,
    clippy::manual_memcpy,
    clippy::assign_op_pattern,
    clippy::needless_late_init,
    clippy::manual_range_contains,
    clippy::mut_range_bound,
    clippy::if_same_then_else,
    clippy::needless_return,
    clippy::redundant_closure,
    clippy::type_complexity,
    clippy::too_many_arguments
)]

use pyo3::prelude::*;

mod cluster;
mod csparse;
mod davies;
mod density;
mod discrete;
mod family;
mod farver;
mod fexact;
mod fft;
#[cfg(vendor_blas)]
mod gdi;
mod glmer;
mod isoband;
mod kdtree;
#[cfg(vendor_blas)]
mod lapack;
#[cfg(vendor_blas)]
mod lapack_py;
mod linalg;
mod lmer;
#[cfg(vendor_blas)]
mod loess;
mod lowess;
#[cfg(vendor_blas)]
mod magic;
#[cfg(vendor_blas)]
mod mgcv_c;
mod nmath;
mod optimize;
mod par;
mod permdist;
mod ralign;
mod rformat;
mod rng;
mod rqbr;
#[cfg(vendor_blas)]
mod rqfnb;
mod rsort;
mod sos;
mod sparse;
mod splines;
mod tprs;
mod vroom;
mod xspline;
#[cfg(vendor_blas)]
mod xwxd;

#[pymodule]
fn _rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    nmath::register(m)?;
    rng::register(m)?;
    linalg::register(m)?;
    lmer::register(m)?;
    csparse::register(m)?;
    glmer::register(m)?;
    #[cfg(vendor_blas)]
    loess::register(m)?;
    lowess::register(m)?;
    cluster::register(m)?;
    davies::register(m)?;
    tprs::register(m)?;
    sos::register(m)?;
    kdtree::register(m)?;
    family::register(m)?;
    farver::register(m)?;
    discrete::register(m)?;
    optimize::register(m)?;
    fexact::register(m)?;
    permdist::register(m)?;
    sparse::register(m)?;
    splines::register(m)?;
    fft::register(m)?;
    isoband::register(m)?;
    rqbr::register(m)?;
    #[cfg(vendor_blas)]
    rqfnb::register(m)?;
    rformat::register(m)?;
    density::register(m)?;
    xspline::register(m)?;
    vroom::register(m)?;
    #[cfg(vendor_blas)]
    lapack_py::register(m)?;
    #[cfg(vendor_blas)]
    gdi::register(m)?;
    #[cfg(vendor_blas)]
    magic::register(m)?;
    #[cfg(vendor_blas)]
    xwxd::register(m)?;
    Ok(())
}
