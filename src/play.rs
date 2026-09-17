//! Play: a BaSTI Gaia DR3 isochrone grid with caching, and a Nelder-Mead point fit (isochrone-grid branch).
//!
//! `IsochroneGrid` loads native BaSTI (Pietrinferni+21) isochrones on demand from parquet, interpolates them to any
//! ([Fe/H], age) on the arc-length coordinate, and builds population templates (single stars, unresolved binaries,
//! a blue horizontal-branch locus). Everything is cached, keyed on the native grid wherever a result depends only on
//! it, so a fit that evaluates hundreds of trial isochrones reads each native file once.
//!
//! The physics is a line-by-line port of ClusteringDR4's `population.load_basti`, `interp_isochrone`,
//! `zahb_metallicity_slope`, `bhb_locus` and `cmdem.build_bundle` (2026-09-16), including numpy's `interp`,
//! `linspace`, `digitize` and round-half-to-even semantics, so a template here matches one there to rounding.
//! `nelder_mead_fit` ports scipy's (non-adaptive) Nelder-Mead with the scan-and-multistart seeding and curvature
//! errors of `cmdem.fit_point`; the objective is a Python callable.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};

use arrow_array::{Array, Float64Array, LargeStringArray, StringArray};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ProjectionMask;
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

const LOGL_TIP: f64 = 3.0;
const HB_LOGL_MAX: f64 = 2.0;
const BHB_COLOUR_MAX: f64 = 0.45;
const BHB_REFERENCE_AGE: f64 = 12.0;
const BHB_BLUEST_REQUIRED: f64 = 0.15;
const BHB_SOURCE_AGE_MAX: f64 = 14.0;
const BHB_SOURCE_METALLICITIES: [f64; 3] = [-2.898, -2.199, -1.898];
const ZAHB_METALLICITIES: [f64; 5] = [-2.898, -2.199, -1.898, -1.597, -1.398];
const ISO_COLUMNS: [&str; 8] = ["M/Mo(ini)", "M/Mo(fin)", "G", "G_BP", "G_RP", "G_RVS", "logTe", "log(L/Lo)"];

// ------------------------------------------------------------------------------------------------------------------
// numpy-equivalent helpers
// ------------------------------------------------------------------------------------------------------------------

/// numpy.linspace(start, stop, num): y_i = i * step + start, last point set to stop.
pub(crate) fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    if num == 0 {
        return vec![];
    }
    if num == 1 {
        return vec![start];
    }
    let step = (stop - start) / (num - 1) as f64;
    let mut y: Vec<f64> = (0..num).map(|i| i as f64 * step + start).collect();
    y[num - 1] = stop;
    y
}

/// numpy.interp(x, xp, fp) for increasing xp: clamped outside, linear inside, exact at the right end.
pub(crate) fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    if x.is_nan() {
        return f64::NAN;
    }
    if x < xp[0] {
        return fp[0];
    }
    if x > xp[n - 1] {
        return fp[n - 1];
    }
    if x == xp[n - 1] {
        return fp[n - 1];
    }
    // j such that xp[j] <= x < xp[j + 1]
    let j = match xp.partition_point(|&v| v <= x) {
        0 => 0,
        k => k - 1,
    };
    if j >= n - 1 {
        return fp[n - 1];
    }
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    let r = slope * (x - xp[j]) + fp[j];
    if r.is_nan() {
        // numpy's fallback when the slope is not finite
        let r2 = slope * (x - xp[j + 1]) + fp[j + 1];
        if r2.is_nan() && fp[j] == fp[j + 1] {
            return fp[j];
        }
        return r2;
    }
    r
}

/// Indices that sort `v` ascending, stable (numpy kind="stable"; also what numpy's introsort does for these sizes
/// when there are no ties, which holds for BaSTI masses).
fn argsort_stable(v: &[f64]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap_or(std::cmp::Ordering::Equal));
    idx
}

/// numpy.argmin / argmax: first extreme index.
fn argmin(v: &[f64]) -> usize {
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] < v[best] {
            best = i;
        }
    }
    best
}

fn argmax(v: &[f64]) -> usize {
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}

/// numpy.round (round half to even).
fn round_even(x: f64) -> f64 {
    x.round_ties_even()
}

/// Chabrier (2003) individual-star IMF, dN/dm.
fn chabrier_imf(m: f64) -> f64 {
    let xi = if m < 1.0 {
        0.158 * (-(m.log10() - 0.079f64.log10()).powi(2) / (2.0 * 0.69 * 0.69)).exp()
    } else {
        0.0443 * m.powf(-1.3)
    };
    xi / (m * 10f64.ln())
}

/// IMF weight per point: IMF(M) times the mass bin the point defines, normalised to one.
fn mass_bin_weights(m: &[f64]) -> Vec<f64> {
    let n = m.len();
    let mut edges = Vec::with_capacity(n + 1);
    edges.push(m[0] - 0.5 * (m[1] - m[0]));
    for i in 0..n - 1 {
        edges.push(0.5 * (m[i + 1] + m[i]));
    }
    edges.push(m[n - 1] + 0.5 * (m[n - 1] - m[n - 2]));
    let mut w: Vec<f64> = (0..n)
        .map(|i| {
            let d = edges[i + 1] - edges[i];
            chabrier_imf(m[i]) * d.abs()
        })
        .collect();
    let total: f64 = w.iter().sum();
    for x in w.iter_mut() {
        *x /= total;
    }
    w
}

/// Least-squares slope of y on x (numpy.polyfit(x, y, 1)[0]).
fn fit_slope(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    let xm = x.iter().sum::<f64>() / n;
    let ym = y.iter().sum::<f64>() / n;
    let mut sxy = 0.0;
    let mut sxx = 0.0;
    for (a, b) in x.iter().zip(y) {
        sxy += (a - xm) * (b - ym);
        sxx += (a - xm) * (a - xm);
    }
    sxy / sxx
}

fn key6(x: f64) -> i64 {
    (x * 1e6).round() as i64
}

// ------------------------------------------------------------------------------------------------------------------
// isochrones
// ------------------------------------------------------------------------------------------------------------------

/// An isochrone with IMF weights (arrays over its points) and its (feh, age).
#[derive(Clone)]
struct Iso {
    m_ini: Vec<f64>,
    m_now: Vec<f64>,
    g: Vec<f64>,
    bp: Vec<f64>,
    rp: Vec<f64>,
    grvs: Vec<f64>,
    log_te: Vec<f64>,
    log_l: Vec<f64>,
    w: Vec<f64>,
    feh: f64,
    age: f64,
}

impl Iso {
    fn band(&self, k: usize) -> &Vec<f64> {
        match k {
            0 => &self.m_ini,
            1 => &self.m_now,
            2 => &self.g,
            3 => &self.bp,
            4 => &self.rp,
            5 => &self.grvs,
            6 => &self.log_te,
            _ => &self.log_l,
        }
    }

    /// Core-helium-burning points: after the RGB tip (in mass order), below log L = 2. Indices in mass order.
    fn horizontal_branch(&self) -> Vec<usize> {
        let order = argsort_stable(&self.m_ini);
        let log_l: Vec<f64> = order.iter().map(|&i| self.log_l[i]).collect();
        let tip = argmax(&log_l);
        order
            .iter()
            .enumerate()
            .filter(|&(pos, &i)| pos > tip && self.log_l[i] < HB_LOGL_MAX)
            .map(|(_, &i)| i)
            .collect()
    }
}

/// An isochrone resampled on normalised arc length along its colour-magnitude track (tip cut at LOGL_TIP).
fn resample(p: &Iso, x_grid: &[f64]) -> [Vec<f64>; 8] {
    let o = argsort_stable(&p.m_ini);
    let mut keep: Vec<usize> = o.iter().copied().filter(|&i| p.log_l[i] <= LOGL_TIP).collect();
    if keep.len() < 4 {
        keep = o.clone();
    }
    let col: Vec<f64> = keep.iter().map(|&i| p.bp[i] - p.rp[i]).collect();
    let g: Vec<f64> = keep.iter().map(|&i| p.g[i]).collect();
    let mut arc = vec![0.0; keep.len()];
    for j in 1..keep.len() {
        arc[j] = arc[j - 1] + (col[j] - col[j - 1]).hypot(g[j] - g[j - 1]);
    }
    let last = arc[keep.len() - 1].max(1e-12);
    for a in arc.iter_mut() {
        *a /= last;
    }
    std::array::from_fn(|k| {
        let fp: Vec<f64> = keep.iter().map(|&i| p.band(k)[i]).collect();
        x_grid.iter().map(|&x| interp(x, &arc, &fp)).collect()
    })
}

/// One template: atoms (G, BP, RP) of singles, binaries (one block per q) and BHB atoms, with their weights.
#[derive(Clone)]
pub(crate) struct Template {
    pub(crate) feh: f64,
    pub(crate) age: f64,
    pub(crate) atoms: Vec<[f64; 3]>,
    pub(crate) single_w: Vec<f64>,
    pub(crate) binary_w: Vec<f64>,
    pub(crate) hb_mask: Vec<bool>,
    pub(crate) bhb_w: Option<Vec<f64>>,
}

type NativeKey = (i64, usize);

/// BaSTI Gaia DR3 isochrones for one family, cached at every level.
#[pyclass(unsendable, module = "stellars")]
pub struct IsochroneGrid {
    dir: PathBuf,
    mets: Vec<f64>,
    rows: HashMap<i64, (Vec<f64>, Vec<String>)>,
    ages: Vec<f64>,
    native: HashMap<NativeKey, Iso>,
    corners: HashMap<(NativeKey, usize), [Vec<f64>; 8]>,
    interpolated: HashMap<(i64, i64, usize), Iso>,
    zahb: HashMap<Vec<NativeKey>, f64>,
    bhb_source: HashMap<(Vec<NativeKey>, i64), (Vec<Vec<[f64; 3]>>, Vec<Vec<f64>>, Vec<f64>, bool)>,
    templates: HashMap<(i64, i64, usize, Vec<i64>, bool), Template>,
    max_cached: usize,
    native_reads: u64,
    template_builds: u64,
    template_hits: u64,
}

fn read_float_columns(path: &Path, names: &[&str]) -> Result<Vec<Vec<f64>>, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| e.to_string())?;
    let schema = builder.parquet_schema().clone();
    let arrow_schema = builder.schema().clone();
    let indices: Vec<usize> = names
        .iter()
        .map(|n| arrow_schema.index_of(n).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    let mask = ProjectionMask::roots(&schema, indices.iter().copied());
    let reader = builder.with_projection(mask).build().map_err(|e| e.to_string())?;
    let mut out: Vec<Vec<f64>> = vec![Vec::new(); names.len()];
    for batch in reader {
        let batch = batch.map_err(|e| e.to_string())?;
        for (k, name) in names.iter().enumerate() {
            let col = batch.column_by_name(name).ok_or_else(|| format!("missing column {name}"))?;
            let arr = col
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| format!("column {name} is not float64"))?;
            out[k].extend(arr.values().iter().copied());
        }
    }
    Ok(out)
}

fn read_family(path: &Path) -> Result<(Vec<f64>, Vec<f64>, Vec<String>), String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| e.to_string())?
        .build()
        .map_err(|e| e.to_string())?;
    let (mut mets, mut ages, mut files) = (Vec::new(), Vec::new(), Vec::new());
    for batch in reader {
        let batch = batch.map_err(|e| e.to_string())?;
        let m = batch.column_by_name("mets").ok_or("missing mets")?;
        let a = batch.column_by_name("ages").ok_or("missing ages")?;
        let f = batch.column_by_name("files").ok_or("missing files")?;
        mets.extend(m.as_any().downcast_ref::<Float64Array>().ok_or("mets not float64")?.values().iter());
        ages.extend(a.as_any().downcast_ref::<Float64Array>().ok_or("ages not float64")?.values().iter());
        if let Some(s) = f.as_any().downcast_ref::<LargeStringArray>() {
            files.extend((0..s.len()).map(|i| s.value(i).to_string()));
        } else if let Some(s) = f.as_any().downcast_ref::<StringArray>() {
            files.extend((0..s.len()).map(|i| s.value(i).to_string()));
        } else {
            return Err("files is not a string column".into());
        }
    }
    Ok((mets, ages, files))
}

impl IsochroneGrid {
    /// The grid of `<directory>/<family>_family.parquet` (the Python constructor; also used by `population`).
    pub(crate) fn open(directory: PathBuf, family: &str, max_cached: usize) -> Result<Self, String> {
        let (mets_all, ages_all, files_all) = read_family(&directory.join(format!("{family}_family.parquet")))?;
        let mut mets: Vec<f64> = mets_all.clone();
        mets.sort_by(|a, b| a.partial_cmp(b).unwrap());
        mets.dedup();
        let mut rows: HashMap<i64, (Vec<f64>, Vec<String>)> = HashMap::new();
        for ((m, a), f) in mets_all.iter().zip(&ages_all).zip(&files_all) {
            let e = rows.entry(key6(*m)).or_default();
            e.0.push(*a);
            e.1.push(f.clone());
        }
        let mut ages: Vec<f64> = rows[&key6(mets[0])].0.clone();
        ages.sort_by(|a, b| a.partial_cmp(b).unwrap());
        ages.dedup();
        Ok(IsochroneGrid {
            dir: directory,
            mets,
            rows,
            ages,
            native: HashMap::new(),
            corners: HashMap::new(),
            interpolated: HashMap::new(),
            zahb: HashMap::new(),
            bhb_source: HashMap::new(),
            templates: HashMap::new(),
            max_cached,
            native_reads: 0,
            template_builds: 0,
            template_hits: 0,
        })
    }

    fn native_index(&self, feh: f64, age: f64) -> NativeKey {
        let d: Vec<f64> = self.mets.iter().map(|m| (m - feh).abs()).collect();
        let met = self.mets[argmin(&d)];
        let (ages, _) = &self.rows[&key6(met)];
        let da: Vec<f64> = ages.iter().map(|a| (a - age).abs()).collect();
        (key6(met), argmin(&da))
    }

    fn remember<K: std::hash::Hash + Eq + Clone, V>(store: &mut HashMap<K, V>, key: K, value: V, max: usize) {
        if store.len() >= max {
            if let Some(k) = store.keys().next().cloned() {
                store.remove(&k);
            }
        }
        store.insert(key, value);
    }

    fn native_iso(&mut self, feh: f64, age: f64) -> Result<Iso, String> {
        let key = self.native_index(feh, age);
        if let Some(hit) = self.native.get(&key) {
            return Ok(hit.clone());
        }
        let (ages, files) = &self.rows[&key.0];
        let path = self.dir.join(&files[key.1]);
        let native_age = ages[key.1];
        let cols = read_float_columns(&path, &ISO_COLUMNS)?;
        let order = argsort_stable(&cols[0]);
        let pick = |k: usize| -> Vec<f64> { order.iter().map(|&i| cols[k][i]).collect() };
        let m = pick(0);
        let w = mass_bin_weights(&m);
        let met = key.0 as f64 / 1e6;
        let met = self.mets.iter().copied().find(|&v| key6(v) == key.0).unwrap_or(met);
        let iso = Iso {
            m_now: pick(1),
            g: pick(2),
            bp: pick(3),
            rp: pick(4),
            grvs: pick(5),
            log_te: pick(6),
            log_l: pick(7),
            m_ini: m,
            w,
            feh: met,
            age: native_age,
        };
        self.native.insert(key, iso.clone());
        self.native_reads += 1;
        Ok(iso)
    }

    fn bracket(v: f64, grid: &[f64]) -> (f64, f64, f64) {
        let s = grid.partition_point(|&g| g < v) as isize;
        let i = (s - 1).clamp(0, grid.len() as isize - 2) as usize;
        let (lo, hi) = (grid[i], grid[i + 1]);
        (lo, hi, if hi == lo { 0.0 } else { (v - lo) / (hi - lo) })
    }

    fn corner(&mut self, met: f64, age: f64, n: usize) -> Result<[Vec<f64>; 8], String> {
        let key = (self.native_index(met, age), n);
        if let Some(hit) = self.corners.get(&key) {
            return Ok(hit.clone());
        }
        let iso = self.native_iso(met, age)?;
        let r = resample(&iso, &linspace(0.0, 1.0, n));
        let max = self.max_cached;
        Self::remember(&mut self.corners, key, r.clone(), max);
        Ok(r)
    }

    fn interpolated_iso(&mut self, feh: f64, age: f64, n: usize) -> Result<Iso, String> {
        let key = (key6(feh), key6(age), n);
        if let Some(hit) = self.interpolated.get(&key) {
            return Ok(hit.clone());
        }
        let (f0, f1, tf) = Self::bracket(feh, &self.mets.clone());
        let (a0, a1, ta) = Self::bracket(age, &self.ages.clone());
        let c00 = self.corner(f0, a0, n)?;
        let c01 = self.corner(f0, a1, n)?;
        let c10 = self.corner(f1, a0, n)?;
        let c11 = self.corner(f1, a1, n)?;
        let blend: [Vec<f64>; 8] = std::array::from_fn(|k| {
            (0..n)
                .map(|j| {
                    let g0 = (1.0 - ta) * c00[k][j] + ta * c01[k][j];
                    let g1 = (1.0 - ta) * c10[k][j] + ta * c11[k][j];
                    (1.0 - tf) * g0 + tf * g1
                })
                .collect()
        });
        let w = mass_bin_weights(&blend[0]);
        let [m_ini, m_now, g, bp, rp, grvs, log_te, log_l] = blend;
        let iso = Iso { m_ini, m_now, g, bp, rp, grvs, log_te, log_l, w, feh, age };
        let max = self.max_cached;
        Self::remember(&mut self.interpolated, key, iso.clone(), max);
        Ok(iso)
    }

    fn zahb_slope_at(&mut self, age: f64) -> Result<f64, String> {
        let key: Vec<NativeKey> = ZAHB_METALLICITIES.iter().map(|&m| self.native_index(m, age)).collect();
        if let Some(&v) = self.zahb.get(&key) {
            return Ok(v);
        }
        let mut slopes = Vec::new();
        for colour in [0.25, 0.35, 0.45] {
            let (mut fehs, mut mags) = (Vec::new(), Vec::new());
            for &met in ZAHB_METALLICITIES.iter() {
                let p = self.native_iso(met, age)?;
                let hb = p.horizontal_branch();
                let near: Vec<usize> = hb.iter().copied().filter(|&i| ((p.bp[i] - p.rp[i]) - colour).abs() < 0.04).collect();
                if !near.is_empty() {
                    fehs.push(p.feh);
                    mags.push(near.iter().map(|&i| p.g[i]).fold(f64::NEG_INFINITY, f64::max));
                }
            }
            if fehs.len() >= 3 {
                slopes.push(fit_slope(&fehs, &mags));
            }
        }
        let value = if slopes.is_empty() {
            if age != BHB_REFERENCE_AGE {
                self.zahb_slope_at(BHB_REFERENCE_AGE)?
            } else {
                return Err(format!("no horizontal branch reaches the blue at {age} Gyr"));
            }
        } else {
            slopes.iter().sum::<f64>() / slopes.len() as f64
        };
        self.zahb.insert(key, value);
        Ok(value)
    }

    #[allow(clippy::type_complexity)]
    fn bhb_points(&mut self, age: f64, colour_max: f64) -> Result<(Vec<Vec<[f64; 3]>>, Vec<Vec<f64>>, Vec<f64>), String> {
        let mut source_age = age;
        loop {
            let natives: Vec<NativeKey> =
                BHB_SOURCE_METALLICITIES.iter().map(|&m| self.native_index(m, source_age)).collect();
            let key = (natives, key6(colour_max));
            if !self.bhb_source.contains_key(&key) {
                let (mut bands, mut weights, mut fehs) = (Vec::new(), Vec::new(), Vec::new());
                for &met in BHB_SOURCE_METALLICITIES.iter() {
                    let p = self.native_iso(met, source_age)?;
                    let hb = p.horizontal_branch();
                    let blue: Vec<usize> = hb.iter().copied().filter(|&i| p.bp[i] - p.rp[i] < colour_max).collect();
                    if blue.is_empty() {
                        continue;
                    }
                    bands.push(blue.iter().map(|&i| [p.g[i], p.bp[i], p.rp[i]]).collect::<Vec<_>>());
                    let w: Vec<f64> = blue.iter().map(|&i| p.w[i]).collect();
                    let s: f64 = w.iter().sum();
                    weights.push(w.iter().map(|x| x / s).collect::<Vec<_>>());
                    fehs.push(p.feh);
                }
                let reaches = !bands.is_empty()
                    && bands
                        .iter()
                        .map(|b: &Vec<[f64; 3]>| b.iter().map(|r| r[1] - r[2]).fold(f64::INFINITY, f64::min))
                        .fold(f64::INFINITY, f64::min)
                        < BHB_BLUEST_REQUIRED;
                self.bhb_source.insert(key.clone(), (bands, weights, fehs, reaches));
            }
            let (bands, weights, fehs, reaches) = self.bhb_source[&key].clone();
            if reaches || source_age >= BHB_SOURCE_AGE_MAX {
                return Ok((bands, weights, fehs));
            }
            source_age = (source_age + 1.0).min(BHB_SOURCE_AGE_MAX);
        }
    }

    #[allow(clippy::type_complexity)]
    fn bhb_locus_at(&mut self, feh: f64, age: f64) -> Result<(Vec<[f64; 3]>, Vec<f64>), String> {
        let (colour_max, n_bins, grid_mag) = (BHB_COLOUR_MAX, 12usize, 0.02);
        let slope = self.zahb_slope_at(age)?;
        let (src_bands, src_weights, src_fehs) = self.bhb_points(age, colour_max)?;
        if src_bands.is_empty() {
            return Err(format!("no blue horizontal branch in the source isochrones up to {BHB_SOURCE_AGE_MAX} Gyr"));
        }
        let mut bands: Vec<[f64; 3]> = Vec::new();
        for (b, f) in src_bands.iter().zip(&src_fehs) {
            let shift = slope * (feh - f);
            bands.extend(b.iter().map(|r| [r[0] + shift, r[1] + shift, r[2] + shift]));
        }
        let mut weights: Vec<f64> = src_weights.concat();
        let colour: Vec<f64> = bands.iter().map(|r| r[1] - r[2]).collect();
        let cmin = colour.iter().copied().fold(f64::INFINITY, f64::min);
        let edges = linspace(cmin, colour_max, n_bins + 1);
        let in_bin: Vec<usize> = colour
            .iter()
            .map(|&c| {
                let d = edges.partition_point(|&e| e <= c) as isize - 1;
                d.clamp(0, n_bins as isize - 1) as usize
            })
            .collect();
        let mut bin_sum = vec![0.0; n_bins];
        for (i, &b) in in_bin.iter().enumerate() {
            bin_sum[b] += weights[i];
        }
        for (i, &b) in in_bin.iter().enumerate() {
            weights[i] /= bin_sum[b];
        }
        // np.unique(cells, axis=0, return_inverse=True): groups ordered lexicographically by the rounded cell
        let cells: Vec<(i64, i64)> = bands
            .iter()
            .zip(&colour)
            .map(|(r, &c)| (round_even(c / grid_mag) as i64, round_even(r[0] / grid_mag) as i64))
            .collect();
        let mut ids: BTreeMap<(i64, i64), usize> = BTreeMap::new();
        for &c in &cells {
            ids.entry(c).or_insert(0);
        }
        for (k, v) in ids.values_mut().enumerate() {
            *v = k;
        }
        let n_group = ids.len();
        let mut total = vec![0.0; n_group];
        let mut acc = vec![[0.0; 3]; n_group];
        for (i, c) in cells.iter().enumerate() {
            let g = ids[c];
            total[g] += weights[i];
            for j in 0..3 {
                acc[g][j] += weights[i] * bands[i][j];
            }
        }
        let merged: Vec<[f64; 3]> = (0..n_group).map(|g| [acc[g][0] / total[g], acc[g][1] / total[g], acc[g][2] / total[g]]).collect();
        let sum_total: f64 = total.iter().sum();
        Ok((merged, total.iter().map(|t| t / sum_total).collect()))
    }

    pub(crate) fn template_at(&mut self, feh: f64, age: f64, n: usize, q_grid: &[f64], f_bhb: f64) -> Result<Template, String> {
        if !(0.0..=1.0).contains(&f_bhb) {
            return Err("f_bhb is a fraction of the horizontal branch and must lie in [0, 1]".into());
        }
        let with_bhb = f_bhb > 0.0;
        let key = (key6(feh), key6(age), n, q_grid.iter().map(|&q| key6(q)).collect::<Vec<_>>(), with_bhb);
        if let Some(hit) = self.templates.get(&key) {
            self.template_hits += 1;
            return Ok(hit.clone());
        }
        let p = self.interpolated_iso(feh, age, n)?;
        if !p.w.iter().all(|w| w.is_finite() && *w >= 0.0) {
            return Err(format!("isochrone ({feh}, {age}) has invalid IMF weights"));
        }
        // np.unique(M_ini, return_index=True): sorted unique masses and each one's first index
        let order = argsort_stable(&p.m_ini);
        let (mut mass, mut uniq) = (Vec::new(), Vec::new());
        for &i in &order {
            if mass.last().is_none_or(|&last| p.m_ini[i] != last) {
                mass.push(p.m_ini[i]);
                uniq.push(i);
            }
        }
        let qmin = q_grid.iter().copied().fold(f64::INFINITY, f64::min);
        let floor = mass[0] / qmin;
        let prim: Vec<usize> = (0..p.m_ini.len()).filter(|&i| p.m_ini[i] >= floor && p.w[i] > 0.0).collect();
        if prim.len() <= 10 {
            return Err(format!("isochrone ({feh}, {age}) has too little mass support for binaries"));
        }
        let single: Vec<[f64; 3]> = prim.iter().map(|&i| [p.g[i], p.bp[i], p.rp[i]]).collect();
        let wsum: f64 = prim.iter().map(|&i| p.w[i]).sum();
        let sw: Vec<f64> = prim.iter().map(|&i| p.w[i] / wsum).collect();
        let mut atoms = single.clone();
        let bands_u: [Vec<f64>; 3] = [
            uniq.iter().map(|&i| p.g[i]).collect(),
            uniq.iter().map(|&i| p.bp[i]).collect(),
            uniq.iter().map(|&i| p.rp[i]).collect(),
        ];
        let mut last_block = Vec::new();
        for &q in q_grid {
            let block: Vec<[f64; 3]> = prim
                .iter()
                .zip(&single)
                .map(|(&i, s)| {
                    std::array::from_fn(|b| {
                        let sec = interp(q * p.m_ini[i], &mass, &bands_u[b]);
                        -2.5 * (10f64.powf(-0.4 * s[b]) + 10f64.powf(-0.4 * sec)).log10()
                    })
                })
                .collect();
            atoms.extend(block.iter().copied());
            last_block = block;
        }
        let two = 2.5 * 2f64.log10();
        for (b, s) in last_block.iter().zip(&single) {
            for j in 0..3 {
                if (b[j] - (s[j] - two)).abs() > 1e-12 + 1e-7 * (s[j] - two).abs() {
                    return Err(format!("equal-mass binary check failed at ({feh}, {age})"));
                }
            }
        }
        let hb = p.horizontal_branch();
        let mut hb_phase = vec![false; p.m_ini.len()];
        for i in hb {
            hb_phase[i] = true;
        }
        let bhb_w = if with_bhb {
            let (bhb_atoms, w) = self.bhb_locus_at(feh, age)?;
            atoms.extend(bhb_atoms);
            Some(w)
        } else {
            None
        };
        let nq = q_grid.len() as f64;
        let mut binary_w = Vec::with_capacity(sw.len() * q_grid.len());
        for _ in q_grid {
            binary_w.extend(sw.iter().map(|w| w / nq));
        }
        let t = Template {
            feh,
            age,
            atoms,
            single_w: sw,
            binary_w,
            hb_mask: prim.iter().map(|&i| hb_phase[i]).collect(),
            bhb_w,
        };
        let max = self.max_cached;
        Self::remember(&mut self.templates, key, t.clone(), max);
        self.template_builds += 1;
        Ok(t)
    }
}

fn iso_dict<'py>(py: Python<'py>, iso: &Iso) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (name, v) in [
        ("M_ini", &iso.m_ini),
        ("M_now", &iso.m_now),
        ("G", &iso.g),
        ("BP", &iso.bp),
        ("RP", &iso.rp),
        ("GRVS", &iso.grvs),
        ("logTe", &iso.log_te),
        ("logL", &iso.log_l),
        ("w", &iso.w),
    ] {
        d.set_item(name, PyArray1::from_slice(py, v))?;
    }
    d.set_item("feh", iso.feh)?;
    d.set_item("age", iso.age)?;
    Ok(d)
}

fn io_err(e: String) -> PyErr {
    if e.contains("No such file") {
        PyIOError::new_err(e)
    } else {
        PyValueError::new_err(e)
    }
}

#[pymethods]
impl IsochroneGrid {
    /// IsochroneGrid(directory, family): `directory` holds `<family>_family.parquet` and the native files it lists.
    #[new]
    #[pyo3(signature = (directory, family, max_cached = 20000))]
    fn new(directory: PathBuf, family: String, max_cached: usize) -> PyResult<Self> {
        Self::open(directory, &family, max_cached).map_err(io_err)
    }

    /// The native metallicities and (for the first metallicity) the native ages.
    #[getter]
    fn mets<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.mets)
    }

    #[getter]
    fn ages<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.ages)
    }

    /// The native isochrone nearest to (feh, age), with Chabrier IMF weights, as a dict of arrays.
    fn native<'py>(&mut self, py: Python<'py>, feh: f64, age: f64) -> PyResult<Bound<'py, PyDict>> {
        let iso = self.native_iso(feh, age).map_err(io_err)?;
        iso_dict(py, &iso)
    }

    /// An isochrone at any (feh, age), bilinear between the four native neighbours on arc length.
    #[pyo3(signature = (feh, age, n = 400))]
    fn interpolated<'py>(&mut self, py: Python<'py>, feh: f64, age: f64, n: usize) -> PyResult<Bound<'py, PyDict>> {
        let iso = self.interpolated_iso(feh, age, n).map_err(io_err)?;
        iso_dict(py, &iso)
    }

    /// d M_G / d[Fe/H] of the zero-age horizontal branch at fixed colour, from native isochrones.
    #[pyo3(signature = (age = 12.0))]
    fn zahb_slope(&mut self, age: f64) -> PyResult<f64> {
        self.zahb_slope_at(age).map_err(io_err)
    }

    /// (G, BP, RP, weights) of blue horizontal-branch stars for this metallicity and age.
    #[allow(clippy::type_complexity)]
    fn bhb_locus<'py>(
        &mut self,
        py: Python<'py>,
        feh: f64,
        age: f64,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
        let (atoms, w) = self.bhb_locus_at(feh, age).map_err(io_err)?;
        let col = |j: usize| -> Vec<f64> { atoms.iter().map(|r| r[j]).collect() };
        Ok((
            PyArray1::from_vec(py, col(0)),
            PyArray1::from_vec(py, col(1)),
            PyArray1::from_vec(py, col(2)),
            PyArray1::from_vec(py, w),
        ))
    }

    /// One population template as a dict: key, atoms (m, 3), single_w, binary_w, hb_mask, bhb_w (or None).
    #[pyo3(signature = (feh, age, n = 140, q_grid = None, f_bhb = 0.0))]
    fn template<'py>(
        &mut self,
        py: Python<'py>,
        feh: f64,
        age: f64,
        n: usize,
        q_grid: Option<PyReadonlyArray1<'py, f64>>,
        f_bhb: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let q: Vec<f64> = match q_grid {
            Some(a) => a.as_slice()?.to_vec(),
            None => vec![0.5, 0.75, 1.0],
        };
        let t = self.template_at(feh, age, n, &q, f_bhb).map_err(io_err)?;
        let d = PyDict::new(py);
        d.set_item("key", (t.feh, t.age))?;
        let flat: Vec<f64> = t.atoms.iter().flat_map(|r| r.iter().copied()).collect();
        let atoms = PyArray1::from_vec(py, flat).reshape([t.atoms.len(), 3])?;
        d.set_item("atoms", atoms)?;
        d.set_item("single_w", PyArray1::from_vec(py, t.single_w))?;
        d.set_item("binary_w", PyArray1::from_vec(py, t.binary_w))?;
        d.set_item("hb_mask", PyArray1::from_vec(py, t.hb_mask))?;
        match t.bhb_w {
            Some(w) => d.set_item("bhb_w", PyArray1::from_vec(py, w))?,
            None => d.set_item("bhb_w", py.None())?,
        }
        Ok(d)
    }

    /// Cache counters: native reads, template builds and hits, and the size of each cache.
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("native_reads", self.native_reads)?;
        d.set_item("template_builds", self.template_builds)?;
        d.set_item("template_hits", self.template_hits)?;
        d.set_item("native", self.native.len())?;
        d.set_item("corners", self.corners.len())?;
        d.set_item("interpolated", self.interpolated.len())?;
        d.set_item("templates", self.templates.len())?;
        Ok(d)
    }
}

// ------------------------------------------------------------------------------------------------------------------
// the likelihood profile of one population against the field
// ------------------------------------------------------------------------------------------------------------------

/// log Σ_j exp(v_j) as scipy.special.logsumexp computes it: the (first) maximum term is taken out of the sum.
fn logsumexp_scipy(values: &[f64]) -> f64 {
    let mut i_max = 0;
    for (i, &v) in values.iter().enumerate() {
        if v > values[i_max] {
            i_max = i;
        }
    }
    let a_max = values[i_max];
    if !a_max.is_finite() {
        return a_max;
    }
    let mut s = 0.0;
    for (i, &v) in values.iter().enumerate() {
        if i != i_max {
            s += (v - a_max).exp();
        }
    }
    s.ln_1p() + a_max
}

/// Per star and node, log Σ_k w_k A_k over the draws, as `cmdem.Columns.collapse` (logA, logT (n, k, m); logw (n, k)).
#[pyfunction]
pub fn draw_marginals<'py>(
    py: Python<'py>,
    log_a: numpy::PyReadonlyArray3<'py, f64>,
    log_t: numpy::PyReadonlyArray3<'py, f64>,
    log_w: numpy::PyReadonlyArray2<'py, f64>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let la = log_a.as_array();
    let lt = log_t.as_array();
    let lw = log_w.as_array();
    let (n, k, m) = la.dim();
    if lt.dim() != (n, k, m) || lw.dim() != (n, k) {
        return Err(PyValueError::new_err("logA and logT must be (n, k, m) and logw (n, k)"));
    }
    let mut out_a = vec![0.0; n * m];
    let mut out_t = vec![0.0; n * m];
    let mut buffer = vec![0.0; k];
    for s in 0..n {
        for j in 0..m {
            for d in 0..k {
                buffer[d] = la[[s, d, j]] + lw[[s, d]];
            }
            out_a[s * m + j] = logsumexp_scipy(&buffer);
            for d in 0..k {
                buffer[d] = lt[[s, d, j]] + lw[[s, d]];
            }
            out_t[s * m + j] = logsumexp_scipy(&buffer);
        }
    }
    Ok((
        PyArray1::from_vec(py, out_a).reshape([n, m])?,
        PyArray1::from_vec(py, out_t).reshape([n, m])?,
    ))
}

pub(crate) fn expit(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

pub(crate) fn logaddexp(x: f64, y: f64) -> f64 {
    if x == y {
        return x + std::f64::consts::LN_2;
    }
    let (hi, lo) = if x > y { (x, y) } else { (y, x) };
    hi + (lo - hi).exp().ln_1p()
}

/// The negative log likelihood of `cmdem.fit_point`'s profile at logit field fraction z.
pub(crate) fn profile_value(a: &[[f64; 2]], t: &[[f64; 2]], z: f64) -> f64 {
    let f = expit(z);
    let lp = (-f).ln_1p();
    let lf = f.ln();
    let mut total = 0.0;
    for (ai, ti) in a.iter().zip(t) {
        total += logaddexp(ai[0] + lp, ai[1] + lf) - logaddexp(ti[0] + lp, ti[1] + lf);
    }
    -total
}

/// scipy.optimize.minimize_scalar(method="bounded"): Brent's method, ported line by line. Returns (fun, x, nfev).
pub(crate) fn brent_bounded<F: FnMut(f64) -> f64>(mut func: F, x1: f64, x2: f64, xatol: f64, maxiter: usize) -> (f64, f64, usize) {
    let sqrt_eps = 2.2e-16f64.sqrt();
    let golden_mean = 0.5 * (3.0 - 5.0f64.sqrt());
    let (mut a, mut b) = (x1, x2);
    let mut fulc = a + golden_mean * (b - a);
    let mut nfc = fulc;
    let mut xf = fulc;
    let (mut rat, mut e) = (0.0f64, 0.0f64);
    let mut fx = func(xf);
    let mut num = 1usize;
    let mut ffulc = fx;
    let mut fnfc = fx;
    let mut xm = 0.5 * (a + b);
    let mut tol1 = sqrt_eps * xf.abs() + xatol / 3.0;
    let mut tol2 = 2.0 * tol1;
    let sign = |v: f64| if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 };
    while (xf - xm).abs() > (tol2 - 0.5 * (b - a)) {
        let mut golden = true;
        if e.abs() > tol1 {
            golden = false;
            let mut r = (xf - nfc) * (fx - ffulc);
            let mut q = (xf - fulc) * (fx - fnfc);
            let mut p = (xf - fulc) * q - (xf - nfc) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            r = e;
            e = rat;
            if p.abs() < (0.5 * q * r).abs() && p > q * (a - xf) && p < q * (b - xf) {
                rat = (p + 0.0) / q;
                let x = xf + rat;
                if (x - a) < tol2 || (b - x) < tol2 {
                    let si = sign(xm - xf) + if xm - xf == 0.0 { 1.0 } else { 0.0 };
                    rat = tol1 * si;
                }
            } else {
                golden = true;
            }
        }
        if golden {
            e = if xf >= xm { a - xf } else { b - xf };
            rat = golden_mean * e;
        }
        let si = sign(rat) + if rat == 0.0 { 1.0 } else { 0.0 };
        let x = xf + si * rat.abs().max(tol1);
        let fu = func(x);
        num += 1;
        if fu <= fx {
            if x >= xf {
                a = xf;
            } else {
                b = xf;
            }
            fulc = nfc;
            ffulc = fnfc;
            nfc = xf;
            fnfc = fx;
            xf = x;
            fx = fu;
        } else {
            if x < xf {
                a = x;
            } else {
                b = x;
            }
            if fu <= fnfc || nfc == xf {
                fulc = nfc;
                ffulc = fnfc;
                nfc = x;
                fnfc = fu;
            } else if fu <= ffulc || fulc == xf || fulc == nfc {
                fulc = x;
                ffulc = fu;
            }
        }
        xm = 0.5 * (a + b);
        tol1 = sqrt_eps * xf.abs() + xatol / 3.0;
        tol2 = 2.0 * tol1;
        if num >= maxiter {
            break;
        }
    }
    (fx, xf, num)
}

/// `cmdem.fit_point`'s field-fraction profile: the minimum over z of the negative log likelihood of one population
/// plus the field, for per-star marginals a, t (n, 2; column 0 the population, 1 the field). Returns (nll, z).
#[pyfunction]
#[pyo3(signature = (a, t, lower = -12.0, upper = 6.0, xatol = 1e-4))]
pub fn profile_field(
    a: numpy::PyReadonlyArray2<'_, f64>,
    t: numpy::PyReadonlyArray2<'_, f64>,
    lower: f64,
    upper: f64,
    xatol: f64,
) -> PyResult<(f64, f64)> {
    let aa = a.as_array();
    let ta = t.as_array();
    if aa.ncols() != 2 || ta.dim() != aa.dim() {
        return Err(PyValueError::new_err("a and t must both be (n, 2)"));
    }
    let av: Vec<[f64; 2]> = aa.rows().into_iter().map(|r| [r[0], r[1]]).collect();
    let tv: Vec<[f64; 2]> = ta.rows().into_iter().map(|r| [r[0], r[1]]).collect();
    let (fun, x, _) = brent_bounded(|z| profile_value(&av, &tv, z), lower, upper, xatol, 500);
    Ok((fun, x))
}

// ------------------------------------------------------------------------------------------------------------------
// the point fit
// ------------------------------------------------------------------------------------------------------------------

/// scipy.optimize.minimize(method="Nelder-Mead", initial_simplex=..., xatol, fatol, maxiter), non-adaptive, no bounds.
pub(crate) fn nelder_mead<E, F: FnMut(&[f64; 2]) -> Result<f64, E>>(
    f: &mut F,
    initial: [[f64; 2]; 3],
    xatol: f64,
    fatol: f64,
    maxiter: usize,
) -> Result<([f64; 2], f64, bool), E> {
    let (rho, chi, psi, sigma) = (1.0, 2.0, 0.5, 0.5);
    let mut sim = initial;
    let mut fsim = [0.0; 3];
    for k in 0..3 {
        fsim[k] = f(&sim[k])?;
    }
    let sort = |sim: &mut [[f64; 2]; 3], fsim: &mut [f64; 3]| {
        let mut ind = [0usize, 1, 2];
        ind.sort_by(|&a, &b| fsim[a].partial_cmp(&fsim[b]).unwrap_or(std::cmp::Ordering::Equal));
        let (s0, f0) = (*sim, *fsim);
        for (k, &i) in ind.iter().enumerate() {
            sim[k] = s0[i];
            fsim[k] = f0[i];
        }
    };
    sort(&mut sim, &mut fsim);
    sort(&mut sim, &mut fsim);
    let mut iterations = 1usize;
    while iterations < maxiter {
        let xdiff = (0..2)
            .flat_map(|j| [(sim[1][j] - sim[0][j]).abs(), (sim[2][j] - sim[0][j]).abs()])
            .fold(0.0, f64::max);
        let fdiff = (fsim[0] - fsim[1]).abs().max((fsim[0] - fsim[2]).abs());
        if xdiff <= xatol && fdiff <= fatol {
            break;
        }
        let xbar: [f64; 2] = std::array::from_fn(|j| (sim[0][j] + sim[1][j]) / 2.0);
        let xr: [f64; 2] = std::array::from_fn(|j| (1.0 + rho) * xbar[j] - rho * sim[2][j]);
        let fxr = f(&xr)?;
        let mut doshrink = false;
        if fxr < fsim[0] {
            let xe: [f64; 2] = std::array::from_fn(|j| (1.0 + rho * chi) * xbar[j] - rho * chi * sim[2][j]);
            let fxe = f(&xe)?;
            if fxe < fxr {
                sim[2] = xe;
                fsim[2] = fxe;
            } else {
                sim[2] = xr;
                fsim[2] = fxr;
            }
        } else if fxr < fsim[1] {
            sim[2] = xr;
            fsim[2] = fxr;
        } else {
            if fxr < fsim[2] {
                let xc: [f64; 2] = std::array::from_fn(|j| (1.0 + psi * rho) * xbar[j] - psi * rho * sim[2][j]);
                let fxc = f(&xc)?;
                if fxc <= fxr {
                    sim[2] = xc;
                    fsim[2] = fxc;
                } else {
                    doshrink = true;
                }
            } else {
                let xcc: [f64; 2] = std::array::from_fn(|j| (1.0 - psi) * xbar[j] + psi * sim[2][j]);
                let fxcc = f(&xcc)?;
                if fxcc < fsim[2] {
                    sim[2] = xcc;
                    fsim[2] = fxcc;
                } else {
                    doshrink = true;
                }
            }
            if doshrink {
                for j in 1..3 {
                    let s0 = sim[0];
                    sim[j] = std::array::from_fn(|k| s0[k] + sigma * (sim[j][k] - s0[k]));
                    fsim[j] = f(&sim[j])?;
                }
            }
        }
        iterations += 1;
        sort(&mut sim, &mut fsim);
    }
    Ok((sim[0], fsim[0], iterations < maxiter))
}

/// A point fit's result: the optimum, its objective, whether Nelder-Mead converged, curvature errors and the number of
/// objective evaluations inside the box.
pub(crate) struct PointFit {
    pub(crate) x: [f64; 2],
    pub(crate) nll: f64,
    pub(crate) success: bool,
    pub(crate) err: [f64; 2],
    pub(crate) calls: usize,
}

/// `cmdem.fit_point`'s search on any objective: the scan (or `start`), Nelder-Mead from the best `n_starts` scan points,
/// and curvature errors. Outside the box the objective is 1e12 and not called.
#[allow(clippy::too_many_arguments)]
pub(crate) fn point_fit_core<E, G: FnMut(f64, f64) -> Result<f64, E>>(
    mut objective: G,
    feh_bounds: (f64, f64),
    age_bounds: (f64, f64),
    n_scan: (usize, usize),
    n_starts: usize,
    start: Option<(f64, f64)>,
    xatol: f64,
    fatol: f64,
    maxiter: usize,
    curvature_steps: (f64, f64),
) -> Result<PointFit, E> {
    let mut calls = 0usize;
    let mut f = |x: &[f64; 2]| -> Result<f64, E> {
        if !(feh_bounds.0 <= x[0] && x[0] <= feh_bounds.1 && age_bounds.0 <= x[1] && x[1] <= age_bounds.1) {
            return Ok(1e12);
        }
        calls += 1;
        objective(x[0], x[1])
    };
    let step = [
        (feh_bounds.1 - feh_bounds.0) / (n_scan.0 as f64 - 1.0),
        (age_bounds.1 - age_bounds.0) / (n_scan.1 as f64 - 1.0),
    ];
    let seeds: Vec<[f64; 2]> = match start {
        Some((a, b)) => vec![[a.clamp(feh_bounds.0, feh_bounds.1), b.clamp(age_bounds.0, age_bounds.1)]],
        None => {
            let mut scored = Vec::new();
            for a in linspace(feh_bounds.0, feh_bounds.1, n_scan.0) {
                for b in linspace(age_bounds.0, age_bounds.1, n_scan.1) {
                    let x = [a, b];
                    scored.push((f(&x)?, x));
                }
            }
            // Python's sorted() is stable
            scored.sort_by(|p, q| p.0.partial_cmp(&q.0).unwrap_or(std::cmp::Ordering::Equal));
            scored.into_iter().take(n_starts.max(1)).map(|(_, x)| x).collect()
        }
    };
    let mut best: Option<([f64; 2], f64, bool)> = None;
    for s0 in seeds {
        let simplex = [s0, [s0[0] + 0.5 * step[0], s0[1]], [s0[0], s0[1] + 0.5 * step[1]]];
        let r = nelder_mead(&mut f, simplex, xatol, fatol, maxiter)?;
        if best.as_ref().is_none_or(|b| r.1 < b.1) {
            best = Some(r);
        }
    }
    let (x, _, success) = best.unwrap();
    let nll = f(&x)?;
    let mut err = [f64::NAN; 2];
    for (i, h) in [curvature_steps.0, curvature_steps.1].into_iter().enumerate() {
        let (mut up, mut down) = (x, x);
        up[i] += h;
        down[i] -= h;
        let (fu, fd) = (f(&up)?, f(&down)?);
        let curvature = (fu - 2.0 * nll + fd) / (h * h);
        if curvature > 1e-9 && fu.max(fd) < 1e11 {
            err[i] = (1.0 / curvature).sqrt();
        }
    }
    Ok(PointFit { x, nll, success, err, calls })
}

/// Minimise `objective(feh, age)` over the box, as `cmdem.fit_point` does, with curvature errors.
///
/// A coarse `n_scan` grid seeds Nelder-Mead from its best `n_starts` points; `start` replaces the scan with one local
/// search. Outside the box the objective is 1e12 (not called). Returns dict(feh, age, nll, success, feh_err, age_err,
/// n_evaluations).
#[pyfunction]
#[pyo3(signature = (objective, feh_bounds, age_bounds, n_scan = (9, 5), n_starts = 3, start = None, xatol = 2e-3,
                    fatol = 1e-3, maxiter = 400, curvature_steps = (0.05, 0.5)))]
#[allow(clippy::too_many_arguments)]
pub fn nelder_mead_fit<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    feh_bounds: (f64, f64),
    age_bounds: (f64, f64),
    n_scan: (usize, usize),
    n_starts: usize,
    start: Option<(f64, f64)>,
    xatol: f64,
    fatol: f64,
    maxiter: usize,
    curvature_steps: (f64, f64),
) -> PyResult<Bound<'py, PyDict>> {
    let fit = point_fit_core(
        |a: f64, b: f64| -> PyResult<f64> { objective.call1((a, b))?.extract::<f64>() },
        feh_bounds, age_bounds, n_scan, n_starts, start, xatol, fatol, maxiter, curvature_steps,
    )?;
    let (x, nll, success, err, calls) = (fit.x, fit.nll, fit.success, fit.err, fit.calls);
    let d = PyDict::new(py);
    d.set_item("feh", x[0])?;
    d.set_item("age", x[1])?;
    d.set_item("nll", nll)?;
    d.set_item("success", success)?;
    d.set_item("feh_err", err[0])?;
    d.set_item("age_err", err[1])?;
    d.set_item("n_evaluations", calls)?;
    Ok(d)
}
