use pyo3::prelude::*;

pub mod cox;
pub mod mvn;
pub mod tweedie;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    cox::register(m)?;
    mvn::register(m)?;
    tweedie::register(m)?;
    Ok(())
}
