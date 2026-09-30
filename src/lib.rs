use pyo3::prelude::*;

mod popfit;

/// A Python module implemented in Rust.
#[pymodule]
mod stellars {
    use pyo3::prelude::*;

    /// Formats the sum of two numbers as string.
    #[pyfunction]
    fn sum_as_string(a: usize, b: usize) -> PyResult<String> {
        Ok((a + b).to_string())
    }

    #[pymodule_export]
    use crate::popfit::kernel::pop_terms;
}
