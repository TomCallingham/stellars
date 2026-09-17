use pyo3::prelude::*;

mod kernel;
mod play;
mod population;

/// A Python module implemented in Rust.
#[pymodule]
mod stellars {
    use pyo3::prelude::*;

    // play.rs: the BaSTI isochrone grid (loading, interpolation, templates, caching) and a Nelder-Mead point fit,
    // under development on the isochrone-grid branch (2026-09-16)
    #[pymodule_export]
    use crate::play::IsochroneGrid;
    #[pymodule_export]
    use crate::play::nelder_mead_fit;
    #[pymodule_export]
    use crate::play::draw_marginals;
    #[pymodule_export]
    use crate::play::profile_field;
    // kernel.rs: the CMD likelihood of a population for a fixed star set, reduced to per-star marginals (2026-09-17)
    #[pymodule_export]
    use crate::kernel::CmdKernel;
    #[pymodule_export]
    use crate::kernel::extinction_table;
    // population.rs: population fits, scores, cross-fits and the A / B / A∪B test on a fixed star set (2026-09-17)
    #[pymodule_export]
    use crate::population::PopulationModel;
    #[pymodule_export]
    use crate::population::round_like_python;
    #[pymodule_export]
    use crate::population::fit_mixture_weights_columns;

    /// Formats the sum of two numbers as string.
    #[pyfunction]
    fn sum_as_string(a: usize, b: usize) -> PyResult<String> {
        Ok((a + b).to_string())
    }
}
