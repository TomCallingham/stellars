//! The CMD likelihood of a population for a fixed set of stars, reduced to what a point fit needs (2026-09-17).
//!
//! ClusteringDR4's `cmd_columns` returns log A and log T for every (star, draw, node); a point fit then appends the
//! field column, adds the draw weights and log-sum-exps over draws in numpy, and rebuilds the per-atom extinction
//! tables in numpy for every trial isochrone. Together those were most of a population fit. `CmdKernel` holds
//! everything that does not change between trial points (selection function, sky pixels, E(B-V), distances, the
//! compared photometry, covariances, draw weights, field densities) and `marginals` returns, per star, the
//! draw-marginalised (population, field) log A and log T in one call. `extinction_table` evaluates the dustapprox
//! polynomial tables in Rust.
//!
//! The per-(star, draw) arithmetic is ClusteringDR4's `cmd_columns` (single node, no segment integration, tabulated
//! extinction), line for line; the draw marginal is `cmdem.Columns.collapse` after `_assemble_columns`.

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

/// A term more than this many nats below the running maximum changes the log-sum by < n_atom e^-50 (< 1e-18).
const SKIP_BELOW_MAX: f64 = 50.0;

/// log-sum-exp accumulated incrementally (ClusteringDR4's `LogSum`).
struct LogSum {
    max: f64,
    sum: f64,
}

impl LogSum {
    #[inline(always)]
    fn new() -> Self {
        LogSum { max: f64::NEG_INFINITY, sum: 0.0 }
    }
    #[inline(always)]
    fn push(&mut self, v: f64) {
        if v == f64::NEG_INFINITY {
            return;
        }
        if v > self.max {
            self.sum = self.sum * (self.max - v).exp() + 1.0;
            self.max = v;
        } else {
            self.sum += (v - self.max).exp();
        }
    }
    #[inline(always)]
    fn value(&self) -> f64 {
        if self.sum == 0.0 {
            f64::NEG_INFINITY
        } else {
            self.max + self.sum.ln()
        }
    }
}

/// A dustapprox polynomial Σ_j c_j A0^p_j0 R0^p_j1 t^p_j2 with non-negative integer powers.
#[derive(Clone)]
pub(crate) struct Polynomial {
    terms: Vec<([usize; 3], f64)>,
    max_power: usize,
}

impl Polynomial {
    /// `powers` flattened (n_term × 3), `coeffs` (n_term).
    pub(crate) fn new(powers: &[i64], coeffs: &[f64]) -> Result<Self, String> {
        if powers.len() != 3 * coeffs.len() {
            return Err("powers must be (n_term, 3) and coeffs (n_term,)".into());
        }
        let mut terms = Vec::with_capacity(coeffs.len());
        for (j, &c) in coeffs.iter().enumerate() {
            let pw = &powers[3 * j..3 * j + 3];
            if pw.iter().any(|&q| q < 0) {
                return Err("polynomial powers must be non-negative".into());
            }
            terms.push(([pw[0] as usize, pw[1] as usize, pw[2] as usize], c));
        }
        let max_power = terms.iter().flat_map(|(pw, _)| pw.iter().copied()).max().unwrap_or(0);
        Ok(Polynomial { terms, max_power })
    }

    fn powers_of(&self, x: f64) -> Vec<f64> {
        (0..=self.max_power).map(|q| x.powf(q as f64)).collect()
    }

    /// k (n_atom × n_grid) for normalised temperatures `t` on the A0 `grid` (A0 below 0.01 evaluated at 0.01).
    ///
    /// 2026-09-17 (profile: 2 ms a call, 3 powf per term per atom and grid point): each power is taken once, with the
    /// same powf, and the product keeps its order, so the table is bit-identical to the direct sum.
    pub(crate) fn table(&self, t: &[f64], grid: &[f64], r0: f64) -> Vec<f64> {
        let a_pow: Vec<Vec<f64>> = grid.iter().map(|&a0| self.powers_of(a0.max(0.01))).collect();
        let r_pow = self.powers_of(r0);
        let mut out = vec![0.0; t.len() * grid.len()];
        out.par_chunks_mut(grid.len()).zip(t.par_iter()).for_each(|(row, &tn)| {
            let t_pow = self.powers_of(tn);
            for (gi, ap) in a_pow.iter().enumerate() {
                let mut total = 0.0;
                for (pw, coef) in &self.terms {
                    total += coef * ap[pw[0]] * r_pow[pw[1]] * t_pow[pw[2]];
                }
                row[gi] = total;
            }
        });
        out
    }
}

/// Per-atom extinction coefficient k = A / A0 on an A0 grid from a dustapprox polynomial in (A0, R0, T_eff / 5040):
/// Σ_j c_j A0^p_j0 R0^p_j1 t^p_j2, summed in order as `population._polynomial` does. Returns (n_atom × n_grid).
#[pyfunction]
pub fn extinction_table<'py>(
    py: Python<'py>,
    powers: PyReadonlyArray2<'py, i64>,
    coeffs: PyReadonlyArray1<'py, f64>,
    teff_norm: PyReadonlyArray1<'py, f64>,
    grid: PyReadonlyArray1<'py, f64>,
    r0: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let p = powers.as_array();
    let c = coeffs.as_slice()?;
    let t = teff_norm.as_slice()?;
    let g = grid.as_slice()?;
    if p.ncols() != 3 || p.nrows() != c.len() {
        return Err(PyValueError::new_err("powers must be (n_term, 3) and coeffs (n_term,)"));
    }
    let poly = Polynomial::new(p.as_standard_layout().as_slice().unwrap_or(&[]), c).map_err(PyValueError::new_err)?;
    let out = poly.table(t, g, r0);
    Ok(PyArray1::from_vec(py, out))
}

/// The fixed part of a population likelihood for a set of stars; `marginals` evaluates one template on it.
#[pyclass(unsendable, module = "stellars")]
#[derive(Clone)]
pub struct CmdKernel {
    // the selection table restricted to the pixels the stars occupy (pix holds the compact row), with its logarithm
    #[allow(dead_code)]
    pub(crate) sf: Vec<f32>,
    #[allow(dead_code)]
    pub(crate) ln_sf: Vec<f64>,
    // (p, ln p) side by side for the star loop
    pub(crate) sf_pair: Vec<[f64; 2]>,
    // the same, as separate columns for the vectorised loop
    pub(crate) sf_p: Vec<f64>,
    pub(crate) sf_ln: Vec<f64>,
    // the vectorised star loop (AVX2; equal to the exact loop to rounding: sum order, round-half ties, and log A terms
    // bounded more than e^-50 below the maximum left out)
    pub(crate) fast: bool,
    // the parallax-error table is non-decreasing, so the SNR cut can be decided from G away from its boundary
    pub(crate) sig_monotone: bool,
    pub(crate) n_g: usize,
    pub(crate) n_c: usize,
    pub(crate) g0: f64,
    pub(crate) dg: f64,
    pub(crate) c0: f64,
    pub(crate) dc: f64,
    pub(crate) sig_g0: f64,
    pub(crate) sig_dg: f64,
    pub(crate) sig_tab: Vec<f64>,
    pub(crate) pix: Vec<i64>,
    pub(crate) ebv: Vec<f64>,
    pub(crate) dist: Vec<f64>,
    pub(crate) obs: Vec<f64>,
    pub(crate) cov: Option<Vec<f64>>,
    pub(crate) log_w: Vec<f64>,
    pub(crate) log_field: Vec<f64>,
    pub(crate) n_star: usize,
    pub(crate) n_draw: usize,
    pub(crate) sig_c: f64,
    pub(crate) sig_m: f64,
    pub(crate) snr_min: f64,
    pub(crate) apparent_gr: bool,
}

#[pymethods]
impl CmdKernel {
    /// Arguments as ClusteringDR4's `cmd_columns` takes them, plus the draw weights and field densities (n × K).
    #[new]
    #[pyo3(signature = (sf_p, n_g, n_c, g0, dg, c0, dc, sig_g0, sig_dg, sig_tab, ipix, ebv, dist, obs, log_w, log_field,
                        sig_c, sig_m, snr_min, covariance = None, apparent_gr = true))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        sf_p: PyReadonlyArray1<'_, f32>,
        n_g: usize,
        n_c: usize,
        g0: f64,
        dg: f64,
        c0: f64,
        dc: f64,
        sig_g0: f64,
        sig_dg: f64,
        sig_tab: PyReadonlyArray1<'_, f64>,
        ipix: PyReadonlyArray1<'_, i64>,
        ebv: PyReadonlyArray1<'_, f64>,
        dist: PyReadonlyArray1<'_, f64>,
        obs: PyReadonlyArray1<'_, f64>,
        log_w: PyReadonlyArray1<'_, f64>,
        log_field: PyReadonlyArray1<'_, f64>,
        sig_c: f64,
        sig_m: f64,
        snr_min: f64,
        covariance: Option<PyReadonlyArray1<'_, f64>>,
        apparent_gr: bool,
    ) -> PyResult<Self> {
        let pix = ipix.as_slice()?.to_vec();
        let n_star = pix.len();
        let ebv = ebv.as_slice()?.to_vec();
        let n_draw = if n_star > 0 { ebv.len() / n_star } else { 0 };
        let dist = dist.as_slice()?.to_vec();
        let obs = obs.as_slice()?.to_vec();
        let log_w = log_w.as_slice()?.to_vec();
        let log_field = log_field.as_slice()?.to_vec();
        let sf = sf_p.as_slice()?.to_vec();
        if n_draw == 0 || ebv.len() != n_star * n_draw || dist.len() != ebv.len() || log_w.len() != ebv.len()
            || log_field.len() != ebv.len() || obs.len() != 2 * ebv.len()
        {
            return Err(PyValueError::new_err("ebv, dist, log_w, log_field must be (n, K) and obs (n, K, 2)"));
        }
        if sf.len() != 12288 * n_g * n_c {
            return Err(PyValueError::new_err("selection table does not match (npix, n_g, n_c)"));
        }
        let cov = match covariance {
            Some(c) => {
                let v = c.as_slice()?.to_vec();
                if v.len() != 3 * n_star {
                    return Err(PyValueError::new_err("covariance must be (n, 3)"));
                }
                Some(v)
            }
            None => None,
        };
        if sig_c <= 0.0 || sig_m <= 0.0 {
            return Err(PyValueError::new_err("positive kernel widths required"));
        }
        let block = n_g * n_c;
        let mut used: Vec<i64> = pix.clone();
        used.sort_unstable();
        used.dedup();
        let row_of: std::collections::HashMap<i64, usize> = used.iter().enumerate().map(|(i, &p)| (p, i)).collect();
        let pix: Vec<i64> = pix.iter().map(|p| row_of[p] as i64).collect();
        let mut compact = Vec::with_capacity(used.len() * block);
        for &p in &used {
            let start = p as usize * block;
            compact.extend_from_slice(&sf[start..start + block]);
        }
        let sf = compact;
        let ln_sf: Vec<f64> = sf.iter().map(|&p| if p > 0.0 { (p as f64).ln() } else { f64::NEG_INFINITY }).collect();
        let sf_pair: Vec<[f64; 2]> = sf.iter().zip(&ln_sf).map(|(&p, &l)| [p as f64, l]).collect();
        let sf_p: Vec<f64> = sf.iter().map(|&p| p as f64).collect();
        let sf_ln = ln_sf.clone();
        let sig_tab: Vec<f64> = sig_tab.as_slice()?.to_vec();
        let sig_monotone = sig_tab.windows(2).all(|w| w[1] >= w[0]) && sig_tab.iter().all(|v| v.is_finite() && *v > 0.0);
        Ok(CmdKernel {
            sf,
            ln_sf,
            sf_pair,
            sig_monotone,
            sf_p,
            sf_ln,
            fast: false,
            n_g,
            n_c,
            g0,
            dg,
            c0,
            dc,
            sig_g0,
            sig_dg,
            sig_tab,
            pix,
            ebv,
            dist,
            obs,
            cov,
            log_w,
            log_field,
            n_star,
            n_draw,
            sig_c,
            sig_m,
            snr_min,
            apparent_gr,
        })
    }

    /// Use the vectorised star loop (needs AVX2; results equal the exact loop to rounding).
    fn set_fast(&mut self, on: bool) -> PyResult<()> {
        if on && !fast_available() {
            return Err(PyValueError::new_err("the fast star loop needs AVX2"));
        }
        self.fast = on;
        Ok(())
    }

    #[getter]
    fn fast(&self) -> bool {
        self.fast
    }

    #[getter]
    fn n_star(&self) -> usize {
        self.n_star
    }

    /// Per star: [population, field] draw-marginalised log A and log T for one template (atoms (m, 3) in G, BP, RP;
    /// weights (m,)) with per-atom k_G, k_RP tables (m × n_grid) on `ext_a0`. `rows` restricts the stars.
    #[pyo3(signature = (atoms, weights, ext_a0, ext_kg, ext_krp, rows = None))]
    #[allow(clippy::type_complexity)]
    fn marginals<'py>(
        &self,
        py: Python<'py>,
        atoms: PyReadonlyArray2<'py, f64>,
        weights: PyReadonlyArray1<'py, f64>,
        ext_a0: PyReadonlyArray1<'py, f64>,
        ext_kg: PyReadonlyArray1<'py, f64>,
        ext_krp: PyReadonlyArray1<'py, f64>,
        rows: Option<PyReadonlyArray1<'py, i64>>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
        let at = atoms.as_array();
        if at.ncols() != 3 {
            return Err(PyValueError::new_err("atoms must be (m, 3)"));
        }
        let n_atom = at.nrows();
        let at: Vec<[f64; 3]> = (0..n_atom).map(|a| [at[[a, 0]], at[[a, 1]], at[[a, 2]]]).collect();
        let wt = weights.as_slice()?;
        let grid = ext_a0.as_slice()?;
        let kg = ext_kg.as_slice()?;
        let kr = ext_krp.as_slice()?;
        let n_grid = grid.len();
        if wt.len() != n_atom || kg.len() != n_atom * n_grid || kr.len() != n_atom * n_grid || n_grid < 2 {
            return Err(PyValueError::new_err("weights (m,) and extinction tables (m × n_grid) required"));
        }
        let stars: Vec<usize> = match rows {
            Some(r) => r.as_slice()?.iter().map(|&s| s as usize).collect(),
            None => (0..self.n_star).collect(),
        };
        if stars.iter().any(|&s| s >= self.n_star) {
            return Err(PyValueError::new_err("row out of range"));
        }
        let atoms = Atoms::new(&at, wt, kg, kr, n_grid, self.apparent_gr);
        let out = py.detach(|| self.marginal_rows(&atoms, grid, &stars));
        let mut a = Vec::with_capacity(stars.len() * 2);
        let mut t = Vec::with_capacity(stars.len() * 2);
        for chunk in &out {
            a.push(chunk[0]);
            a.push(chunk[1]);
            t.push(chunk[2]);
            t.push(chunk[3]);
        }
        let n = stars.len();
        Ok((PyArray1::from_vec(py, a).reshape([n, 2])?, PyArray1::from_vec(py, t).reshape([n, 2])?))
    }
}

/// The template's atoms with positive weight, as columns, with the per-atom constants of the star loop and their
/// extinction-table rows gathered contiguously (2026-09-17: the star loop is ~90% of a large candidate's analysis).
pub(crate) struct Atoms {
    // every column is padded to a multiple of four with inert atoms (zero weight, far outside the selection table), so
    // the vectorised loop reads them directly and no star copies anything
    n: usize,
    n_pad: usize,
    ag: Vec<f64>,
    colour: Vec<f64>,
    colour_model: Vec<f64>,
    wt: Vec<f64>,
    ln_wt: Vec<f64>,
    // extinction coefficients column-major (n_grid × n_atom): one draw reads two contiguous columns
    kg: Vec<f64>,
    kr: Vec<f64>,
}

impl Atoms {
    pub(crate) fn new(at: &[[f64; 3]], wt: &[f64], kg: &[f64], kr: &[f64], n_grid: usize, apparent_gr: bool) -> Self {
        let used: Vec<usize> = (0..at.len()).filter(|&a| wt[a] > 0.0).collect();
        let n_pad = used.len().div_ceil(4) * 4;
        let mut atoms = Atoms {
            n: used.len(),
            n_pad,
            ag: Vec::with_capacity(used.len()),
            colour: Vec::with_capacity(used.len()),
            colour_model: Vec::with_capacity(used.len()),
            wt: Vec::with_capacity(used.len()),
            ln_wt: Vec::with_capacity(used.len()),
            kg: Vec::with_capacity(used.len() * n_grid),
            kr: Vec::with_capacity(used.len() * n_grid),
        };
        for g in 0..n_grid {
            atoms.kg.extend(used.iter().map(|&a| kg[a * n_grid + g]));
            atoms.kg.resize(atoms.kg.len() + n_pad - used.len(), 0.0);
            atoms.kr.extend(used.iter().map(|&a| kr[a * n_grid + g]));
            atoms.kr.resize(atoms.kr.len() + n_pad - used.len(), 0.0);
        }
        for &a in &used {
            let [ag, abp, arp] = at[a];
            atoms.ag.push(ag);
            atoms.colour.push(ag - arp);
            atoms.colour_model.push(if apparent_gr { ag - arp } else { abp - arp });
            atoms.wt.push(wt[a]);
            atoms.ln_wt.push(wt[a].ln());
        }
        // the padding: no weight, and an absolute magnitude that never lands in the selection table
        atoms.ag.resize(n_pad, 1e9);
        atoms.colour.resize(n_pad, 0.0);
        atoms.colour_model.resize(n_pad, 0.0);
        atoms.wt.resize(n_pad, 0.0);
        atoms.ln_wt.resize(n_pad, f64::NEG_INFINITY);
        atoms
    }

    fn len(&self) -> usize {
        self.n
    }
}

impl CmdKernel {
    /// Per star (rows): [LSE_k(logA_pop + w), LSE_k(logA_field + w), LSE_k(logT + w), LSE_k(logT + w)].
    pub(crate) fn marginal_rows(&self, atoms: &Atoms, grid: &[f64], rows: &[usize]) -> Vec<[f64; 4]> {
        rows.par_iter().map(|&s| self.star(s, atoms, grid)).collect()
    }

    /// Per star (rows) and draw: (log A, log T) as ClusteringDR4's `cmd_columns` returns them (A not floored).
    pub(crate) fn draw_rows(&self, atoms: &Atoms, grid: &[f64], rows: &[usize]) -> Vec<Vec<(f64, f64)>> {
        rows.par_iter()
            .map(|&s| {
                let mut out = vec![(0.0, 0.0); self.n_draw];
                self.star_draws(s, atoms, grid, |k, log_a, log_t| out[k] = (log_a, log_t));
                out
            })
            .collect()
    }

    /// Apparent G below which an atom certainly passes the SNR cut σ(G) < σ_max and above which it certainly fails
    /// (2026-09-17). Between them, and always when the table is not monotone, the interpolated σ decides, so the cut is
    /// the same as evaluating σ for every atom: a table segment whose ends are both below σ_max (with a relative margin
    /// for rounding) cannot interpolate to σ_max, and G is kept 1e-9 mag clear of each decisive segment.
    #[inline]
    fn snr_thresholds(&self, sigma_max: f64) -> (f64, f64) {
        if !self.sig_monotone {
            return (f64::NEG_INFINITY, f64::INFINITY);
        }
        let tab = &self.sig_tab;
        let n = tab.len();
        let margin = 4.0 * f64::EPSILON;
        // first segment i whose upper end may reach σ_max; segments below it certainly pass
        let first_uncertain = tab[1..].partition_point(|&v| v * (1.0 + margin) < sigma_max);
        // first segment i whose lower end is certainly at or above σ_max; it and those above certainly fail
        let first_fail = tab[..n - 1].partition_point(|&v| v * (1.0 - margin) < sigma_max);
        let g_pass = if first_uncertain == 0 { f64::NEG_INFINITY } else { self.sig_g0 + first_uncertain as f64 * self.sig_dg - 1e-9 };
        let g_fail = if first_fail >= n - 1 { f64::INFINITY } else { self.sig_g0 + first_fail as f64 * self.sig_dg + 1e-9 };
        // G is clamped to [3, 21] before the lookup: outside that range the decision is the clamped one
        let g_pass = if g_pass > 21.0 { f64::INFINITY } else { g_pass };
        let g_fail = if g_fail < 3.0 { f64::NEG_INFINITY } else { g_fail };
        (g_pass, g_fail.max(g_pass))
    }

    /// One star: [LSE_k(logA_pop + w), LSE_k(logA_field + w), LSE_k(logT + w), LSE_k(logT + w)].
    #[inline]
    fn star(&self, s: usize, atoms: &Atoms, grid: &[f64]) -> [f64; 4] {
        let (mut a_pop, mut a_fld, mut t_all) = (LogSum::new(), LogSum::new(), LogSum::new());
        self.star_draws(s, atoms, grid, |k, log_a, log_t| {
            let i = s * self.n_draw + k;
            let log_a = log_a.max(-1e6);
            let log_field = (self.log_field[i] + log_t).max(-1e6);
            let w = self.log_w[i];
            a_pop.push(log_a + w);
            a_fld.push(log_field + w);
            t_all.push(log_t + w);
        });
        let t = t_all.value();
        [a_pop.value(), a_fld.value(), t, t]
    }

    /// The per-draw (log A, log T) of one star, handed to `emit(draw, log_a, log_t)` in draw order.
    #[inline(always)]
    fn star_draws<F: FnMut(usize, f64, f64)>(&self, s: usize, atoms: &Atoms, grid: &[f64], mut emit: F) {
        #[cfg(target_arch = "x86_64")]
        if self.fast {
            // SAFETY: `fast` is only set when AVX2 is available (set_fast / PopulationModel check it)
            unsafe { self.star_draws_fast(s, atoms, grid, emit) };
            return;
        }
        let n_atom = atoms.len();
        let n_grid = grid.len();
        let (sig_c, sig_m) = (self.sig_c, self.sig_m);
        let (vc, cm, vm) = match &self.cov {
            Some(c) => (c[3 * s] + sig_c * sig_c, c[3 * s + 1], c[3 * s + 2] + sig_m * sig_m),
            None => (sig_c * sig_c, 0.0, sig_m * sig_m),
        };
        let det = vc * vm - cm * cm;
        // reciprocals replace the per-atom divisions (2026-09-17; results change at the 1e-16 level)
        let inv_det = 1.0 / det;
        let (inv_dg, inv_dc, inv_sig_dg) = (1.0 / self.dg, 1.0 / self.dc, 1.0 / self.sig_dg);
        let ln_norm = if self.cov.is_some() {
            (2.0 * std::f64::consts::PI).ln() + 0.5 * det.ln()
        } else {
            (2.0 * std::f64::consts::PI * sig_c * sig_m).ln()
        };
        let base = self.pix[s] as usize * self.n_g * self.n_c;
        let n_sig = self.sig_tab.len();
        // per-draw work buffers: extinction and apparent (G, G − RP) of every atom
        let mut ext_g = vec![0.0f64; n_atom];
        let mut ext_rp = vec![0.0f64; n_atom];
        let mut app_g = vec![0.0f64; n_atom];
        let mut app_c = vec![0.0f64; n_atom];
        for k in 0..self.n_draw {
            let i = s * self.n_draw + k;
            let d = self.dist[i].max(1e-6);
            let mu = 5.0 * (d * 100.0).log10();
            let a0 = 3.1 * self.ebv[i];
            let x = a0.clamp(grid[0], grid[n_grid - 1]);
            let gi = grid.partition_point(|&v| v <= x).saturating_sub(1).min(n_grid - 2);
            let gf = (x - grid[gi]) / (grid[gi + 1] - grid[gi]);
            let plx_uas = 1e6 / (d * 1e3);
            // plx / σ(G) > snr_min, as σ(G) < plx / snr_min
            let sigma_max = plx_uas / self.snr_min;
            let (g_pass, g_fail) = self.snr_thresholds(sigma_max);
            let col_s = self.obs[2 * i];
            let mag_s = self.obs[2 * i + 1];
            let mut acc = LogSum::new();
            let mut tot = 0.0f64;
            let p = atoms.n_pad;
            let (kg0, kg1) = (&atoms.kg[gi * p..(gi + 1) * p], &atoms.kg[(gi + 1) * p..(gi + 2) * p]);
            let (kr0, kr1) = (&atoms.kr[gi * p..(gi + 1) * p], &atoms.kr[(gi + 1) * p..(gi + 2) * p]);
            let w0 = 1.0 - gf;
            for a in 0..n_atom {
                let a_g = (kg0[a] * w0 + kg1[a] * gf) * a0;
                let a_rp = (kr0[a] * w0 + kr1[a] * gf) * a0;
                ext_g[a] = a_g;
                ext_rp[a] = a_rp;
                app_g[a] = atoms.ag[a] + mu + a_g;
                app_c[a] = atoms.colour[a] + (a_g - a_rp);
            }
            for a in 0..n_atom {
                let (ag, a_g, a_rp, g_app, c_app) = (atoms.ag[a], ext_g[a], ext_rp[a], app_g[a], app_c[a]);
                if g_app >= g_pass {
                    if g_app > g_fail {
                        continue;
                    }
                    let tpos = ((g_app.clamp(3.0, 21.0) - self.sig_g0) * inv_sig_dg).clamp(0.0, (n_sig - 1) as f64 - 1e-9);
                    let i0 = tpos as usize;
                    let fr = tpos - i0 as f64;
                    let sigma = self.sig_tab[i0] * (1.0 - fr) + self.sig_tab[i0 + 1] * fr;
                    if sigma >= sigma_max {
                        continue;
                    }
                }
                let ig = ((g_app - self.g0) * inv_dg).round();
                let ic = ((c_app - self.c0) * inv_dc).round();
                if ig < 0.0 || ig >= self.n_g as f64 || ic < 0.0 || ic >= self.n_c as f64 {
                    continue;
                }
                let cell = base + (ig as usize) * self.n_c + (ic as usize);
                let [p, ln_p] = self.sf_pair[cell];
                if p <= 0.0 {
                    continue;
                }
                let w = p * atoms.wt[a];
                if w <= 0.0 {
                    continue;
                }
                tot += w;
                // ln w = ln p + ln wt, from tables
                let ln_w = ln_p + atoms.ln_wt[a];
                let (c1, m1) = if self.apparent_gr {
                    (atoms.colour_model[a] + a_g - a_rp, ag + a_g)
                } else {
                    (atoms.colour_model[a], ag)
                };
                let dcol = col_s - c1;
                let dmag = mag_s - m1;
                let q = (vm * dcol * dcol - cm * (dcol * dmag + dmag * dcol) + vc * dmag * dmag) * inv_det;
                let term = ln_w - 0.5 * q;
                // a term more than e^-50 below the running maximum is not added
                if term > acc.max - SKIP_BELOW_MAX {
                    acc.push(term);
                }
            }
            let log_t = if tot > 0.0 { tot.ln() } else { -700.0 };
            emit(k, acc.value() - ln_norm, log_t);
        }
    }
}

/// Whether this CPU runs the vectorised star loop.
pub(crate) fn fast_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

impl CmdKernel {
    /// `star_draws` written branch-free for AVX2 (2026-09-17, Tom: "1e-4 per star is fine"). Pass 2 computes every atom's
    /// selection cell, detection weight and an upper bound on its log A term without branches; atoms that the parallax
    /// cut may reject are settled afterwards by the exact test; log A then sums, in atom order, only the atoms whose bound
    /// is within e^-50 of a term already known (a floor under the maximum).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_op_in_unsafe_fn)]
    unsafe fn star_draws_fast<'a, F: FnMut(usize, f64, f64)>(&self, s: usize, atoms: &'a Atoms, grid: &[f64], mut emit: F) {
        use std::arch::x86_64::*;
        let _ = atoms.len();
        let n_grid = grid.len();
        let (sig_c, sig_m) = (self.sig_c, self.sig_m);
        let (vc, cm, vm) = match &self.cov {
            Some(c) => (c[3 * s] + sig_c * sig_c, c[3 * s + 1], c[3 * s + 2] + sig_m * sig_m),
            None => (sig_c * sig_c, 0.0, sig_m * sig_m),
        };
        let det = vc * vm - cm * cm;
        let inv_det = 1.0 / det;
        let (inv_dg, inv_dc, inv_sig_dg) = (1.0 / self.dg, 1.0 / self.dc, 1.0 / self.sig_dg);
        let ln_norm = if self.cov.is_some() {
            (2.0 * std::f64::consts::PI).ln() + 0.5 * det.ln()
        } else {
            (2.0 * std::f64::consts::PI * sig_c * sig_m).ln()
        };
        let base = self.pix[s] as usize * self.n_g * self.n_c;
        let n_sig = self.sig_tab.len();
        let (ng, nc) = (self.n_g as f64, self.n_c as f64);
        let n_c = self.n_c;
        let apparent = self.apparent_gr;
        let sfp: &[f64] = &self.sf_p;
        let sfl: &[f64] = &self.sf_ln;
        let n4 = atoms.n_pad;
        let (ag_all, colour, colour_model) = (&atoms.ag[..], &atoms.colour[..], &atoms.colour_model[..]);
        let (wt, ln_wt) = (&atoms.wt[..], &atoms.ln_wt[..]);
        let column = |table: &'a [f64], g: usize| -> &'a [f64] { &table[g * n4..(g + 1) * n4] };
        let mut ext_g = vec![0.0f64; n4];
        let mut ext_rp = vec![0.0f64; n4];
        let mut app_g = vec![0.0f64; n4];
        let mut weight = vec![0.0f64; n4];
        let mut term = vec![0.0f64; n4];
        let mut uncertain = vec![0u8; n4 / 4];

        // SAFETY (whole block): AVX2 is enabled; every load/store is at a multiple of four below n4 = len of the padded
        // buffers; gather indices are base (masked) or base + xg·n_c + xc inside the compact table
        let g0v = _mm256_set1_pd(self.g0);
        let c0v = _mm256_set1_pd(self.c0);
        let inv_dg_v = _mm256_set1_pd(inv_dg);
        let inv_dc_v = _mm256_set1_pd(inv_dc);
        let ng_v = _mm256_set1_pd(ng);
        let nc_v = _mm256_set1_pd(nc);
        let zero = _mm256_setzero_pd();
        let base_v = _mm256_set1_epi64x(base as i64);
        let n_c_v = _mm256_set1_epi64x(n_c as i64);
        let neg_inf_v = _mm256_set1_pd(f64::NEG_INFINITY);
        let half_v = _mm256_set1_pd(0.5);
        let vm_v = _mm256_set1_pd(vm);
        let vc_v = _mm256_set1_pd(vc);
        let cm_v = _mm256_set1_pd(cm);
        let inv_det_v = _mm256_set1_pd(inv_det);
        for k in 0..self.n_draw {
            let i = s * self.n_draw + k;
            let d = self.dist[i].max(1e-6);
            let mu = 5.0 * (d * 100.0).log10();
            let a0 = 3.1 * self.ebv[i];
            let x = a0.clamp(grid[0], grid[n_grid - 1]);
            let gi = grid.partition_point(|&v| v <= x).saturating_sub(1).min(n_grid - 2);
            let gf = (x - grid[gi]) / (grid[gi + 1] - grid[gi]);
            let plx_uas = 1e6 / (d * 1e3);
            let sigma_max = plx_uas / self.snr_min;
            let (g_pass, g_fail) = self.snr_thresholds(sigma_max);
            let col_s = self.obs[2 * i];
            let mag_s = self.obs[2 * i + 1];
            let (kg0, kg1) = (column(&atoms.kg, gi), column(&atoms.kg, gi + 1));
            let (kr0, kr1) = (column(&atoms.kr, gi), column(&atoms.kr, gi + 1));
            let w0_v = _mm256_set1_pd(1.0 - gf);
            let gf_v = _mm256_set1_pd(gf);
            let a0_v = _mm256_set1_pd(a0);
            let mu_v = _mm256_set1_pd(mu);
            let g_pass_v = _mm256_set1_pd(g_pass);
            let g_fail_v = _mm256_set1_pd(g_fail);
            let col_v = _mm256_set1_pd(col_s);
            let mag_v = _mm256_set1_pd(mag_s);
            let mut max_v = neg_inf_v;
            let mut tot_v = zero;
            let mut a = 0;
            while a < n4 {
                let load = |v: &[f64]| _mm256_loadu_pd(v.as_ptr().add(a));
                // extinction and apparent (G, G − RP)
                let a_g = _mm256_mul_pd(_mm256_add_pd(_mm256_mul_pd(load(kg0), w0_v), _mm256_mul_pd(load(kg1), gf_v)), a0_v);
                let a_rp = _mm256_mul_pd(_mm256_add_pd(_mm256_mul_pd(load(kr0), w0_v), _mm256_mul_pd(load(kr1), gf_v)), a0_v);
                let ag = load(&ag_all);
                let g = _mm256_add_pd(_mm256_add_pd(ag, mu_v), a_g);
                let c = _mm256_add_pd(load(&colour), _mm256_sub_pd(a_g, a_rp));
                // selection cell
                let xg = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_pd(_mm256_sub_pd(g, g0v), inv_dg_v));
                let xc = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_pd(_mm256_sub_pd(c, c0v), inv_dc_v));
                let inside = _mm256_and_pd(
                    _mm256_and_pd(_mm256_cmp_pd::<_CMP_GE_OQ>(xg, zero), _mm256_cmp_pd::<_CMP_LT_OQ>(xg, ng_v)),
                    _mm256_and_pd(_mm256_cmp_pd::<_CMP_GE_OQ>(xc, zero), _mm256_cmp_pd::<_CMP_LT_OQ>(xc, nc_v)),
                );
                let sure = _mm256_and_pd(inside, _mm256_cmp_pd::<_CMP_LT_OQ>(g, g_pass_v));
                let unsure = _mm256_and_pd(
                    inside,
                    _mm256_and_pd(_mm256_cmp_pd::<_CMP_GE_OQ>(g, g_pass_v), _mm256_cmp_pd::<_CMP_LE_OQ>(g, g_fail_v)),
                );
                let xg_i = _mm256_cvtepi32_epi64(_mm256_cvttpd_epi32(_mm256_and_pd(xg, sure)));
                let xc_i = _mm256_cvtepi32_epi64(_mm256_cvttpd_epi32(_mm256_and_pd(xc, sure)));
                let cell = _mm256_add_epi64(_mm256_add_epi64(base_v, _mm256_mul_epu32(xg_i, n_c_v)), xc_i);
                let p = _mm256_i64gather_pd::<8>(sfp.as_ptr(), cell);
                let lp = _mm256_i64gather_pd::<8>(sfl.as_ptr(), cell);
                let ok = _mm256_and_pd(sure, _mm256_cmp_pd::<_CMP_GT_OQ>(p, zero));
                // log A term: ln p + ln wt − ½ q
                let (c1, m1) = if apparent {
                    (_mm256_sub_pd(_mm256_add_pd(load(&colour_model), a_g), a_rp), _mm256_add_pd(ag, a_g))
                } else {
                    (load(&colour_model), ag)
                };
                let dcol = _mm256_sub_pd(col_v, c1);
                let dmag = _mm256_sub_pd(mag_v, m1);
                let cross = _mm256_add_pd(_mm256_mul_pd(dcol, dmag), _mm256_mul_pd(dmag, dcol));
                let q = _mm256_mul_pd(
                    _mm256_add_pd(
                        _mm256_sub_pd(_mm256_mul_pd(_mm256_mul_pd(vm_v, dcol), dcol), _mm256_mul_pd(cm_v, cross)),
                        _mm256_mul_pd(_mm256_mul_pd(vc_v, dmag), dmag),
                    ),
                    inv_det_v,
                );
                let t = _mm256_blendv_pd(neg_inf_v, _mm256_sub_pd(_mm256_add_pd(lp, load(&ln_wt)), _mm256_mul_pd(half_v, q)), ok);
                let w = _mm256_and_pd(ok, _mm256_mul_pd(p, load(&wt)));
                max_v = _mm256_max_pd(max_v, t);
                tot_v = _mm256_add_pd(tot_v, w);
                _mm256_storeu_pd(term.as_mut_ptr().add(a), t);
                _mm256_storeu_pd(weight.as_mut_ptr().add(a), w);
                _mm256_storeu_pd(ext_g.as_mut_ptr().add(a), a_g);
                _mm256_storeu_pd(ext_rp.as_mut_ptr().add(a), a_rp);
                _mm256_storeu_pd(app_g.as_mut_ptr().add(a), g);
                *uncertain.get_unchecked_mut(a / 4) = _mm256_movemask_pd(unsure) as u8;
                a += 4;
            }
            let mut lanes = [0.0f64; 4];
            _mm256_storeu_pd(lanes.as_mut_ptr(), tot_v);
            let mut tot = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
            let mut maxes = [0.0f64; 4];
            _mm256_storeu_pd(maxes.as_mut_ptr(), max_v);
            let mut best = maxes.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            // the atoms the parallax cut may reject, decided exactly
            for (chunk, &bits) in uncertain.iter().enumerate() {
                if bits == 0 {
                    continue;
                }
                for j in 0..4 {
                    if bits & (1 << j) == 0 {
                        continue;
                    }
                    let a = 4 * chunk + j;
                    let g = app_g[a];
                    let tpos = ((g.clamp(3.0, 21.0) - self.sig_g0) * inv_sig_dg).clamp(0.0, (n_sig - 1) as f64 - 1e-9);
                    let i0 = tpos as usize;
                    let fr = tpos - i0 as f64;
                    let sigma = self.sig_tab[i0] * (1.0 - fr) + self.sig_tab[i0 + 1] * fr;
                    if sigma >= sigma_max {
                        continue;
                    }
                    let (a_g, a_rp) = (ext_g[a], ext_rp[a]);
                    let c_app = colour[a] + (a_g - a_rp);
                    let xg = ((g - self.g0) * inv_dg).round();
                    let xc = ((c_app - self.c0) * inv_dc).round();
                    let cell = base + (xg as usize) * n_c + (xc as usize);
                    let (p, lp) = (sfp[cell], sfl[cell]);
                    if p <= 0.0 {
                        continue;
                    }
                    let (c1, m1) = if apparent { (colour_model[a] + a_g - a_rp, ag_all[a] + a_g) } else { (colour_model[a], ag_all[a]) };
                    let dcol = col_s - c1;
                    let dmag = mag_s - m1;
                    let q = (vm * dcol * dcol - cm * (dcol * dmag + dmag * dcol) + vc * dmag * dmag) * inv_det;
                    let t = (lp + ln_wt[a]) - 0.5 * q;
                    term[a] = t;
                    weight[a] = p * wt[a];
                    tot += p * wt[a];
                    if t > best {
                        best = t;
                    }
                }
            }
            // log A = best + ln Σ exp(term − best) over the terms within e^-50 of the maximum
            let log_a = if best > f64::NEG_INFINITY {
                let floor_v = _mm256_set1_pd(best - SKIP_BELOW_MAX);
                let mut sum = 0.0f64;
                let mut a = 0;
                while a < n4 {
                    let bits = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(_mm256_loadu_pd(term.as_ptr().add(a)), floor_v));
                    if bits != 0 {
                        for j in 0..4 {
                            if bits & (1 << j) != 0 {
                                sum += (term[a + j] - best).exp();
                            }
                        }
                    }
                    a += 4;
                }
                best + sum.ln()
            } else {
                f64::NEG_INFINITY
            };
            let log_t = if tot > 0.0 { tot.ln() } else { -700.0 };
            emit(k, log_a - ln_norm, log_t);
        }
    }
}
