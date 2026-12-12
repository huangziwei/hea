use pyo3::prelude::*;

pub mod cox;
/* mgcv's BLAS calls go to the vendor library; without one, `hea.family`
 * runs its Python twin. */
#[cfg(vendor_blas)]
pub mod mvn;
pub mod tweedie;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    cox::register(m)?;
    #[cfg(vendor_blas)]
    mvn::register(m)?;
    tweedie::register(m)?;
    Ok(())
}
