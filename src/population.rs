//! Population fits on a fixed star set (2026-09-17): one isochrone, an isochrone with a metallicity spread, free
//! weights over an isochrone bundle, per-draw scores of any of them, cross-fitted scores, and the A / B / A∪B
//! compatibility test of two populations.
//!
//! These are ClusteringDR4's `unions.point_fit` / `single_population` / `profile_interval` / `cross_fit`,
//! `cmdem.fit_point_spread`, `joint.fit_mixture_weights` / `fit_field_population` / `fit_population(model="bundle")`,
//! `joint.population_draw_loglik` and `groups.marginal_loglik` / `pair_statistic` / `union_statistic`, driven entirely
//! from Rust. Inputs are those of `CmdKernel` (the stars' error draws, draw weights, field densities, photometry and the
//! selection function) plus the isochrone grid and the extinction model.
//!
//! Equivalence: the arithmetic follows numpy and scipy (pairwise summation where numpy reduces a last axis, scipy 1.18's
//! `logsumexp`, scipy's Nelder-Mead and bounded Brent, Python's `round`). numpy's own SIMD `exp`/`log` differ from libm
//! in the last bit for a few per cent of arguments, so results agree to rounding, not bit for bit. The mixture weights
//! are optimised by L-BFGS with a strong-Wolfe line search, not scipy's L-BFGS-B, and agree at the optimum.
//!
//! Randomness stays in Python: cross-fit folds and star caps are passed in as explicit plans.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;

use crate::kernel::{Atoms, CmdKernel, Polynomial};
use crate::play::{brent_bounded, expit, interp, profile_value, IsochroneGrid, Template};

// ------------------------------------------------------------------------------------------------------------------
// numpy / scipy / Python arithmetic
// ------------------------------------------------------------------------------------------------------------------

/// numpy's pairwise summation (1-D arrays and reductions over a last, contiguous axis).
pub(crate) fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &x in a {
            res += x;
        }
        res
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        np_sum(&a[..n2]) + np_sum(&a[n2..])
    }
}

/// numpy's summation along a non-last axis: in order.
fn seq_sum(a: &[f64]) -> f64 {
    let mut res = 0.0;
    for &x in a {
        res += x;
    }
    res
}

/// scipy.special.logsumexp (1.18) of one lane: every maximal element is taken out, the rest summed (pairwise when
/// numpy reduces this lane pairwise) and divided by their count.
pub(crate) fn scipy_lse(v: &[f64], pairwise: bool, buffer: &mut Vec<f64>) -> f64 {
    let mut a_max = f64::NEG_INFINITY;
    for &x in v {
        if x.is_nan() {
            return f64::NAN;
        }
        if x > a_max {
            a_max = x;
        }
    }
    let mut m = 0usize;
    buffer.clear();
    for &x in v {
        if x == a_max {
            m += 1;
            buffer.push((f64::NEG_INFINITY - a_max).exp());
        } else {
            buffer.push((x - a_max).exp());
        }
    }
    let m = m as f64;
    let mut s = if pairwise { np_sum(buffer) } else { seq_sum(buffer) };
    if s != 0.0 {
        s /= m;
    }
    s.ln_1p() + m.ln() + a_max
}

fn lse(v: &[f64], pairwise: bool) -> f64 {
    let mut buffer = Vec::with_capacity(v.len());
    scipy_lse(v, pairwise, &mut buffer)
}

/// numpy std(ddof=1).
fn np_std_ddof1(d: &[f64]) -> f64 {
    let n = d.len() as f64;
    let mean = np_sum(d) / n;
    let squares: Vec<f64> = d
        .iter()
        .map(|&x| {
            let y = x - mean;
            y * y
        })
        .collect();
    (np_sum(&squares) / (n - 1.0)).sqrt()
}

/// Python's round(x, digits): the nearest decimal, ties to even, as a float.
pub(crate) fn py_round(x: f64, digits: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.digits$}").parse().unwrap_or(x)
}

/// numpy.round(x, digits): rint(x · 10^d) / 10^d.
fn np_round(x: f64, digits: i32) -> f64 {
    let f = 10f64.powi(digits);
    (x * f).round_ties_even() / f
}

/// Python's min / max of two floats (the first unless the second is strictly smaller / larger).
fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

// ------------------------------------------------------------------------------------------------------------------
// Nelder-Mead in any dimension (scipy.optimize._optimize._minimize_neldermead, no bounds, non-adaptive)
// ------------------------------------------------------------------------------------------------------------------

struct NmResult {
    x: Vec<f64>,
    fun: f64,
    success: bool,
}

enum Stop {
    MaxFun,
    Error(String),
}

fn argsort_nan_last(f: &[f64]) -> Vec<usize> {
    let mut ind: Vec<usize> = (0..f.len()).collect();
    ind.sort_by(|&a, &b| match (f[a].is_nan(), f[b].is_nan()) {
        (false, false) => f[a].partial_cmp(&f[b]).unwrap(),
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        (true, true) => std::cmp::Ordering::Equal,
    });
    ind
}

/// scipy's default simplex around x0 (nonzdelt 0.05, zdelt 0.00025).
fn default_simplex(x0: &[f64]) -> Vec<Vec<f64>> {
    let mut sim = vec![x0.to_vec()];
    for k in 0..x0.len() {
        let mut y = x0.to_vec();
        y[k] = if y[k] != 0.0 { (1.0 + 0.05) * y[k] } else { 0.00025 };
        sim.push(y);
    }
    sim
}

fn nelder_mead_nd<F: FnMut(&[f64]) -> Result<f64, String>>(
    mut func: F,
    initial: Vec<Vec<f64>>,
    xatol: f64,
    fatol: f64,
    maxiter: usize,
    maxfun: usize,
) -> Result<NmResult, String> {
    let (rho, chi, psi, sigma) = (1.0, 2.0, 0.5, 0.5);
    let n = initial[0].len();
    let mut sim = initial;
    let mut fsim = vec![f64::INFINITY; n + 1];
    let mut fcalls = 0usize;
    let mut call = |x: &[f64], fcalls: &mut usize| -> Result<f64, Stop> {
        if *fcalls >= maxfun {
            return Err(Stop::MaxFun);
        }
        *fcalls += 1;
        func(x).map_err(Stop::Error)
    };
    let resort = |sim: &mut Vec<Vec<f64>>, fsim: &mut Vec<f64>| {
        let ind = argsort_nan_last(fsim);
        *sim = ind.iter().map(|&i| sim[i].clone()).collect();
        *fsim = ind.iter().map(|&i| fsim[i]).collect();
    };
    for k in 0..=n {
        match call(&sim[k], &mut fcalls) {
            Ok(v) => fsim[k] = v,
            Err(Stop::MaxFun) => break,
            Err(Stop::Error(e)) => return Err(e),
        }
    }
    resort(&mut sim, &mut fsim);
    resort(&mut sim, &mut fsim);
    let mut iterations = 1usize;
    while fcalls < maxfun && iterations < maxiter {
        let xdiff = sim[1..]
            .iter()
            .flat_map(|row| row.iter().zip(&sim[0]).map(|(a, b)| (a - b).abs()))
            .fold(f64::NEG_INFINITY, |m, v| if v.is_nan() || m.is_nan() { f64::NAN } else { m.max(v) });
        let fdiff = fsim[1..]
            .iter()
            .map(|f| (fsim[0] - f).abs())
            .fold(f64::NEG_INFINITY, |m, v| if v.is_nan() || m.is_nan() { f64::NAN } else { m.max(v) });
        if xdiff <= xatol && fdiff <= fatol {
            break;
        }
        let step = (|| -> Result<(), Stop> {
            let mut xbar = vec![0.0; n];
            for row in &sim[..n] {
                for j in 0..n {
                    xbar[j] += row[j];
                }
            }
            for v in xbar.iter_mut() {
                *v /= n as f64;
            }
            let last = sim[n].clone();
            let xr: Vec<f64> = (0..n).map(|j| (1.0 + rho) * xbar[j] - rho * last[j]).collect();
            let fxr = call(&xr, &mut fcalls)?;
            let mut doshrink = false;
            if fxr < fsim[0] {
                let xe: Vec<f64> = (0..n).map(|j| (1.0 + rho * chi) * xbar[j] - rho * chi * last[j]).collect();
                let fxe = call(&xe, &mut fcalls)?;
                if fxe < fxr {
                    sim[n] = xe;
                    fsim[n] = fxe;
                } else {
                    sim[n] = xr;
                    fsim[n] = fxr;
                }
            } else if fxr < fsim[n - 1] {
                sim[n] = xr;
                fsim[n] = fxr;
            } else {
                if fxr < fsim[n] {
                    let xc: Vec<f64> = (0..n).map(|j| (1.0 + psi * rho) * xbar[j] - psi * rho * last[j]).collect();
                    let fxc = call(&xc, &mut fcalls)?;
                    if fxc <= fxr {
                        sim[n] = xc;
                        fsim[n] = fxc;
                    } else {
                        doshrink = true;
                    }
                } else {
                    let xcc: Vec<f64> = (0..n).map(|j| (1.0 - psi) * xbar[j] + psi * last[j]).collect();
                    let fxcc = call(&xcc, &mut fcalls)?;
                    if fxcc < fsim[n] {
                        sim[n] = xcc;
                        fsim[n] = fxcc;
                    } else {
                        doshrink = true;
                    }
                }
                if doshrink {
                    for j in 1..=n {
                        let s0 = sim[0].clone();
                        sim[j] = (0..n).map(|k| s0[k] + sigma * (sim[j][k] - s0[k])).collect();
                        fsim[j] = call(&sim[j].clone(), &mut fcalls)?;
                    }
                }
            }
            iterations += 1;
            Ok(())
        })();
        match step {
            Ok(()) | Err(Stop::MaxFun) => {}
            Err(Stop::Error(e)) => return Err(e),
        }
        resort(&mut sim, &mut fsim);
    }
    let fval = fsim.iter().copied().fold(f64::INFINITY, |m, v| if v.is_nan() || m.is_nan() { f64::NAN } else { m.min(v) });
    let success = !(fcalls >= maxfun || iterations >= maxiter);
    Ok(NmResult { x: sim[0].clone(), fun: fval, success })
}

// ------------------------------------------------------------------------------------------------------------------
// L-BFGS for the mixture weights
// ------------------------------------------------------------------------------------------------------------------

struct Lbfgs {
    x: Vec<f64>,
    f: f64,
    success: bool,
    iterations: usize,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Unconstrained L-BFGS (memory 10) with a strong-Wolfe line search (c1 = 1e-3, c2 = 0.9, as scipy's L-BFGS-B), stopped
/// as scipy stops it: gradient ∞-norm ≤ gtol, or a relative reduction ≤ ftol, or maxiter iterations.
fn lbfgs<F: Fn(&[f64]) -> (f64, Vec<f64>)>(fg: &F, x0: Vec<f64>, maxiter: usize, ftol: f64, gtol: f64) -> Lbfgs {
    let m = 10;
    let mut x = x0;
    let (mut f, mut g) = fg(&x);
    let mut s_hist: Vec<Vec<f64>> = Vec::new();
    let mut y_hist: Vec<Vec<f64>> = Vec::new();
    let inf_norm = |g: &[f64]| g.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let mut iterations = 0;
    if inf_norm(&g) <= gtol {
        return Lbfgs { x, f, success: true, iterations };
    }
    while iterations < maxiter {
        // two-loop recursion
        let mut q = g.clone();
        let k = s_hist.len();
        let mut alpha = vec![0.0; k];
        for i in (0..k).rev() {
            let rho = 1.0 / dot(&y_hist[i], &s_hist[i]);
            alpha[i] = rho * dot(&s_hist[i], &q);
            for (qj, yj) in q.iter_mut().zip(&y_hist[i]) {
                *qj -= alpha[i] * yj;
            }
        }
        let gamma = if k > 0 { dot(&s_hist[k - 1], &y_hist[k - 1]) / dot(&y_hist[k - 1], &y_hist[k - 1]) } else { 1.0 };
        for qj in q.iter_mut() {
            *qj *= gamma;
        }
        for i in 0..k {
            let rho = 1.0 / dot(&y_hist[i], &s_hist[i]);
            let beta = rho * dot(&y_hist[i], &q);
            for (qj, sj) in q.iter_mut().zip(&s_hist[i]) {
                *qj += (alpha[i] - beta) * sj;
            }
        }
        let mut d: Vec<f64> = q.iter().map(|v| -v).collect();
        let mut dg0 = dot(&d, &g);
        if dg0 >= 0.0 {
            d = g.iter().map(|v| -v).collect();
            dg0 = dot(&d, &g);
            s_hist.clear();
            y_hist.clear();
        }
        let norm_d = dot(&d, &d).sqrt();
        let step0 = if k == 0 { (1.0 / norm_d).min(1.0) } else { 1.0 };
        // strong-Wolfe line search (Nocedal & Wright 3.5 / 3.6, cubic interpolation)
        let (c1, c2) = (1e-3, 0.9);
        let eval = |a: f64| -> (f64, Vec<f64>, f64, Vec<f64>) {
            let xa: Vec<f64> = x.iter().zip(&d).map(|(xi, di)| xi + a * di).collect();
            let (fa, ga) = fg(&xa);
            let dga = dot(&ga, &d);
            (fa, ga, dga, xa)
        };
        let cubic = |a0: f64, f0: f64, d0: f64, a1: f64, f1: f64, d1: f64| -> f64 {
            let d1c = d0 + d1 - 3.0 * (f0 - f1) / (a0 - a1);
            let rad = d1c * d1c - d0 * d1;
            if rad < 0.0 {
                return 0.5 * (a0 + a1);
            }
            let d2 = rad.sqrt() * (a1 - a0).signum();
            let t = a1 - (a1 - a0) * (d1 + d2 - d1c) / (d1 - d0 + 2.0 * d2);
            let (lo, hi) = if a0 < a1 { (a0, a1) } else { (a1, a0) };
            if !t.is_finite() || t <= lo + 0.1 * (hi - lo) || t >= hi - 0.1 * (hi - lo) { 0.5 * (a0 + a1) } else { t }
        };
        let mut accepted: Option<(f64, Vec<f64>, Vec<f64>)> = None;
        let (mut a_prev, mut f_prev, mut dg_prev) = (0.0, f, dg0);
        let mut a = step0;
        for ls in 0..20 {
            let (fa, ga, dga, xa) = eval(a);
            if !fa.is_finite() {
                a = 0.5 * (a_prev + a);
                continue;
            }
            if fa > f + c1 * a * dg0 || (ls > 0 && fa >= f_prev) {
                // zoom between a_prev and a
                let (mut lo, mut flo, mut dlo, mut hi, mut fhi, mut dhi) = (a_prev, f_prev, dg_prev, a, fa, dga);
                for _ in 0..30 {
                    let aj = cubic(lo, flo, dlo, hi, fhi, dhi);
                    let (fj, gj, dgj, xj) = eval(aj);
                    if fj > f + c1 * aj * dg0 || fj >= flo {
                        hi = aj;
                        fhi = fj;
                        dhi = dgj;
                    } else {
                        if dgj.abs() <= -c2 * dg0 {
                            accepted = Some((fj, gj, xj));
                            break;
                        }
                        if dgj * (hi - lo) >= 0.0 {
                            hi = lo;
                            fhi = flo;
                            dhi = dlo;
                        }
                        lo = aj;
                        flo = fj;
                        dlo = dgj;
                        accepted = Some((fj, gj, xj));
                    }
                    if (hi - lo).abs() < 1e-14 * lo.abs().max(1.0) {
                        break;
                    }
                }
                break;
            }
            if dga.abs() <= -c2 * dg0 {
                accepted = Some((fa, ga, xa));
                break;
            }
            if dga >= 0.0 {
                let (mut lo, mut flo, mut dlo, mut hi, mut fhi, mut dhi) = (a, fa, dga, a_prev, f_prev, dg_prev);
                accepted = Some((fa, ga.clone(), xa.clone()));
                for _ in 0..30 {
                    let aj = cubic(lo, flo, dlo, hi, fhi, dhi);
                    let (fj, gj, dgj, xj) = eval(aj);
                    if fj > f + c1 * aj * dg0 || fj >= flo {
                        hi = aj;
                        fhi = fj;
                        dhi = dgj;
                    } else {
                        if dgj.abs() <= -c2 * dg0 {
                            accepted = Some((fj, gj, xj));
                            break;
                        }
                        if dgj * (hi - lo) >= 0.0 {
                            hi = lo;
                            fhi = flo;
                            dhi = dlo;
                        }
                        lo = aj;
                        flo = fj;
                        dlo = dgj;
                        accepted = Some((fj, gj, xj));
                    }
                    if (hi - lo).abs() < 1e-14 * lo.abs().max(1.0) {
                        break;
                    }
                }
                break;
            }
            a_prev = a;
            f_prev = fa;
            dg_prev = dga;
            accepted = Some((fa, ga, xa));
            a *= 2.0;
        }
        iterations += 1;
        let Some((f_new, g_new, x_new)) = accepted else {
            return Lbfgs { x, f, success: false, iterations };
        };
        if f_new > f {
            return Lbfgs { x, f, success: false, iterations };
        }
        let s: Vec<f64> = x_new.iter().zip(&x).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = g_new.iter().zip(&g).map(|(a, b)| a - b).collect();
        let reduction = (f - f_new) / f.abs().max(f_new.abs()).max(1.0);
        if dot(&s, &y) > 1e-10 * dot(&y, &y) {
            if s_hist.len() == m {
                s_hist.remove(0);
                y_hist.remove(0);
            }
            s_hist.push(s);
            y_hist.push(y);
        }
        x = x_new;
        f = f_new;
        g = g_new;
        if reduction <= ftol || inf_norm(&g) <= gtol {
            return Lbfgs { x, f, success: true, iterations };
        }
    }
    Lbfgs { x, f, success: false, iterations }
}

/// `joint.fit_mixture_weights`: free node weights maximising Σ_s [log Σ_j π_j A_sj − log Σ_j π_j T_sj].
fn fit_mixture_weights(a: &[Vec<f64>], t: &[Vec<f64>], maxiter: usize) -> (Vec<f64>, f64, bool, usize) {
    let m = a[0].len();
    let fg = |z: &[f64]| -> (f64, Vec<f64>) {
        let lz = lse(z, true);
        let log_pi: Vec<f64> = z.iter().map(|v| v - lz).collect();
        let per_star: Vec<(f64, Vec<f64>)> = a
            .par_iter()
            .zip(t.par_iter())
            .map(|(ar, tr)| {
                let mut buffer = Vec::with_capacity(m);
                let va: Vec<f64> = ar.iter().zip(&log_pi).map(|(x, p)| x + p).collect();
                let vt: Vec<f64> = tr.iter().zip(&log_pi).map(|(x, p)| x + p).collect();
                let la = scipy_lse(&va, true, &mut buffer);
                let lt = scipy_lse(&vt, true, &mut buffer);
                let g: Vec<f64> = (0..m).map(|j| (va[j] - la).exp() - (vt[j] - lt).exp()).collect();
                (la - lt, g)
            })
            .collect();
        let values: Vec<f64> = per_star.iter().map(|p| p.0).collect();
        let mut g = vec![0.0; m];
        for (_, gs) in &per_star {
            for j in 0..m {
                g[j] += gs[j];
            }
        }
        let total = np_sum(&g);
        let grad: Vec<f64> = (0..m).map(|j| -(g[j] - log_pi[j].exp() * total)).collect();
        (-np_sum(&values), grad)
    };
    // stopped tighter than scipy's L-BFGS-B defaults (ftol 2.2e-9, gtol 1e-5)
    let mut r = lbfgs(&fg, vec![0.0; m], maxiter, 1e-13, 1e-8);
    let mut iterations = r.iterations;
    // The softmax parametrisation leaves a weight that has shrunk towards zero with no gradient, so a search can stop
    // where a node would still raise the likelihood (2026-09-17: candidate 116, 0.05 nats below scipy). On the simplex
    // the optimum has ∂ℓ/∂π_j = Σ_s [A_sj / Σ π A − T_sj / Σ π T] ≤ 0 for every j (their π-weighted sum is zero); a node
    // above that gets 1 % of the weight and the search restarts, kept only if the likelihood rises.
    for _ in 0..50 {
        let lz = lse(&r.x, true);
        let log_pi: Vec<f64> = r.x.iter().map(|v| v - lz).collect();
        let derivative: Vec<f64> = (0..m)
            .map(|j| {
                a.iter()
                    .zip(t)
                    .map(|(ar, tr)| {
                        let va: Vec<f64> = ar.iter().zip(&log_pi).map(|(x, p)| x + p).collect();
                        let vt: Vec<f64> = tr.iter().zip(&log_pi).map(|(x, p)| x + p).collect();
                        (ar[j] - lse(&va, true)).exp() - (tr[j] - lse(&vt, true)).exp()
                    })
                    .sum::<f64>()
            })
            .collect();
        let (j, worst) = derivative.iter().enumerate().fold((0, f64::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
        if worst <= 1e-6 * a.len() as f64 {
            break;
        }
        let pi: Vec<f64> = log_pi.iter().map(|v| v.exp()).collect();
        let eps = 0.01;
        let start: Vec<f64> = pi
            .iter()
            .enumerate()
            .map(|(i, p)| ((1.0 - eps) * p + if i == j { eps } else { 0.0 }).max(1e-300).ln())
            .collect();
        let trial = lbfgs(&fg, start, maxiter, 1e-13, 1e-8);
        iterations += trial.iterations;
        if trial.f < r.f - 1e-12 {
            r = trial;
        } else {
            break;
        }
    }
    let lz = lse(&r.x, true);
    (r.x.iter().map(|v| v - lz).collect(), -r.f, r.success, iterations)
}

// ------------------------------------------------------------------------------------------------------------------
// the model
// ------------------------------------------------------------------------------------------------------------------

type GridKey = (PathBuf, String);

static GRIDS: OnceLock<Mutex<HashMap<GridKey, Arc<Mutex<IsochroneGrid>>>>> = OnceLock::new();

/// One isochrone grid per (directory, family) per process, shared by every model, with its caches.
fn shared_grid(directory: PathBuf, family: String, max_cached: usize) -> Result<Arc<Mutex<IsochroneGrid>>, String> {
    let grids = GRIDS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut grids = grids.lock().map_err(|e| e.to_string())?;
    let key = (directory.clone(), family.clone());
    if let Some(g) = grids.get(&key) {
        return Ok(g.clone());
    }
    let grid = Arc::new(Mutex::new(IsochroneGrid::open(directory, &family, max_cached)?));
    grids.insert(key, grid.clone());
    Ok(grid)
}

/// Per active star: [population, field] draw-marginalised log A and log T at one trial point.
struct Marg {
    a: Vec<[f64; 2]>,
    t: Vec<[f64; 2]>,
}

type Key = (usize, u64, u64, u64);

/// The stars a set of fits uses (rows of the kernel), with its own marginal cache (keyed by `id`): a cross-fit computes
/// marginals only for its own sample, so the three cross-fits of `compatible` do not pay for each other's stars.
struct View {
    id: usize,
    rows: Vec<usize>,
    position: Vec<usize>,
}

impl View {
    fn new(id: usize, rows: Vec<usize>, n_star: usize) -> Result<Self, String> {
        let mut position = vec![usize::MAX; n_star];
        for (i, &r) in rows.iter().enumerate() {
            if r >= n_star {
                return Err(format!("row {r} out of range"));
            }
            position[r] = i;
        }
        Ok(View { id, rows, position })
    }
}

/// A fitted single population.
#[derive(Clone)]
struct Single {
    feh: f64,
    age: f64,
    f_bhb: f64,
    ll: f64,
    field: f64,
    feh_err: f64,
    age_err: f64,
    success: bool,
    stars: usize,
    evaluations: usize,
    interval: Option<(f64, f64)>,
}

impl Single {
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("model", "single")?;
        d.set_item("feh", self.feh)?;
        d.set_item("age", self.age)?;
        d.set_item("f_bhb", self.f_bhb)?;
        d.set_item("ll", self.ll)?;
        d.set_item("field", self.field)?;
        d.set_item("feh_err", self.feh_err)?;
        d.set_item("age_err", self.age_err)?;
        d.set_item("success", self.success)?;
        d.set_item("stars", self.stars)?;
        d.set_item("n_evaluations", self.evaluations)?;
        if let Some((lo, hi)) = self.interval {
            d.set_item("feh_lo", lo)?;
            d.set_item("feh_hi", hi)?;
            d.set_item("feh_err_profile", (hi - lo) / 2.0)?;
        }
        Ok(d)
    }
}

/// Search settings shared by the point fits (`cmdem.fit_point` defaults).
#[derive(Clone, Copy)]
struct Search {
    feh_bounds: (f64, f64),
    age_bounds: (f64, f64),
    n_scan: (usize, usize),
    n_starts: usize,
}

/// One cross-fit: which rows fit the full population and each fold (from Python, which owns the random numbers).
struct Plan {
    stars: Vec<usize>,
    full: Vec<usize>,
    profile: Vec<usize>,
    folds: Vec<(Vec<usize>, Option<Vec<usize>>)>,
    aic: bool,
}

struct CrossFit {
    full: Single,
    values: Vec<Vec<f64>>,
    scoring: &'static str,
    correction: f64,
}

/// The population likelihood of a fixed star set: kernel data, isochrones, extinction, and a cache of per-star
/// marginals per trial point over the `active` stars (those any fit uses; scores may use every kernel star).
#[pyclass(module = "stellars", frozen)]
pub struct PopulationModel {
    kernel: CmdKernel,
    grid: Arc<Mutex<IsochroneGrid>>,
    poly_g: Polynomial,
    poly_rp: Polynomial,
    ext_grid: Vec<f64>,
    r0: f64,
    dwarfs: (Vec<f64>, Vec<f64>),
    giants: (Vec<f64>, Vec<f64>),
    beta: f64,
    n_points: usize,
    q_grid: Vec<f64>,
    view: View,
    next_view: AtomicUsize,
    cache: Mutex<HashMap<Key, Arc<Marg>>>,
    builds: AtomicUsize,
    parallel: bool,
}

fn rows_from(obj: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    if let Ok(a) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        return a.as_array().iter().map(|&v| usize::try_from(v).map_err(|_| PyValueError::new_err("negative row"))).collect();
    }
    let v: Vec<i64> = obj.extract()?;
    v.into_iter().map(|x| usize::try_from(x).map_err(|_| PyValueError::new_err("negative row"))).collect()
}

fn f64s_from(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(a) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(a.as_array().to_vec());
    }
    obj.extract()
}

fn err(e: String) -> PyErr {
    PyValueError::new_err(e)
}

fn mix(t: &Template, beta: f64, f_bhb: f64) -> Vec<f64> {
    let mut singles = t.single_w.clone();
    let mut blue = Vec::new();
    if f_bhb > 0.0 {
        let hb: Vec<f64> = singles.iter().zip(&t.hb_mask).filter(|(_, m)| **m).map(|(v, _)| *v).collect();
        let total_hb = np_sum(&hb);
        for (v, &m) in singles.iter_mut().zip(&t.hb_mask) {
            if m {
                *v *= 1.0 - f_bhb;
            }
        }
        let scale = (1.0 - beta) * f_bhb * total_hb;
        blue = t.bhb_w.as_ref().map(|w| w.iter().map(|x| scale * x).collect()).unwrap_or_default();
    }
    let mut w: Vec<f64> = singles
        .iter()
        .map(|v| (1.0 - beta) * v)
        .chain(t.binary_w.iter().map(|v| beta * v))
        .chain(blue)
        .collect();
    let total = py_max(np_sum(&w), 1e-300);
    for v in w.iter_mut() {
        *v /= total;
    }
    w
}

impl PopulationModel {
    fn prepare(&self, feh: f64, age: f64, f_bhb: f64) -> Result<Atoms, String> {
        let t = {
            let mut grid = self.grid.lock().map_err(|e| e.to_string())?;
            grid.template_at(feh, age, self.n_points, &self.q_grid, f_bhb)?
        };
        let weights = mix(&t, self.beta, f_bhb);
        let teff_norm: Vec<f64> = t
            .atoms
            .iter()
            .map(|at| {
                let x = at[1] - at[2];
                let dwarf = interp(x, &self.dwarfs.0, &self.dwarfs.1);
                let teff = if at[0] < 3.5 { interp(x, &self.giants.0, &self.giants.1) } else { dwarf };
                teff.clamp(3500.0, 50000.0) / 5040.0
            })
            .collect();
        let kg = self.poly_g.table(&teff_norm, &self.ext_grid, self.r0);
        let kr = self.poly_rp.table(&teff_norm, &self.ext_grid, self.r0);
        if weights.len() != t.atoms.len() {
            return Err(format!("template ({feh}, {age}) has {} atoms and {} weights", t.atoms.len(), weights.len()));
        }
        Ok(Atoms::new(&t.atoms, &weights, &kg, &kr, self.ext_grid.len(), self.kernel.apparent_gr))
    }

    /// The marginals at exactly (feh, age, f_bhb) (callers round the key), from the cache or computed. Two threads that
    /// need the same point at once may both compute it (identical results); nothing blocks inside the kernel.
    fn marginals_at(&self, v: &View, feh: f64, age: f64, f_bhb: f64) -> Result<Arc<Marg>, String> {
        let key = (v.id, feh.to_bits(), age.to_bits(), f_bhb.to_bits());
        if let Some(hit) = self.cache.lock().map_err(|e| e.to_string())?.get(&key) {
            return Ok(hit.clone());
        }
        let atoms = self.prepare(feh, age, f_bhb)?;
        let out = self.kernel.marginal_rows(&atoms, &self.ext_grid, &v.rows);
        let marg = Arc::new(Marg { a: out.iter().map(|r| [r[0], r[1]]).collect(), t: out.iter().map(|r| [r[2], r[3]]).collect() });
        let mut cache = self.cache.lock().map_err(|e| e.to_string())?;
        let entry = cache.entry(key).or_insert_with(|| {
            self.builds.fetch_add(1, Ordering::Relaxed);
            marg
        });
        Ok(entry.clone())
    }

    fn single_key(feh: f64, age: f64) -> (f64, f64) {
        (py_round(feh, 5), py_round(age, 4))
    }

    fn positions(&self, v: &View, rows: &[usize]) -> Result<Vec<usize>, String> {
        rows.iter()
            .map(|&r| match v.position.get(r) {
                Some(&p) if p != usize::MAX => Ok(p),
                _ => Err(format!("row {r} is not among the model's active stars")),
            })
            .collect()
    }

    fn profile(m: &Marg, pos: &[usize]) -> (f64, f64) {
        let a: Vec<[f64; 2]> = pos.iter().map(|&p| m.a[p]).collect();
        let t: Vec<[f64; 2]> = pos.iter().map(|&p| m.t[p]).collect();
        let (fun, x, _) = brent_bounded(|z| profile_value(&a, &t, z), -12.0, 6.0, 1e-4, 500);
        (fun, x)
    }

    fn single_nll(&self, v: &View, pos: &[usize], feh: f64, age: f64, f_bhb: f64) -> Result<(f64, f64), String> {
        let (f, a) = Self::single_key(feh, age);
        let m = self.marginals_at(v, f, a, f_bhb)?;
        Ok(Self::profile(&m, pos))
    }

    /// Evaluate the scan points of a point fit in parallel, so the searches that follow find them cached.
    fn prefetch_scan(&self, v: &View, search: &Search, options: &[f64]) -> Result<(), String> {
        if !self.parallel {
            return Ok(());
        }
        let fehs = crate::play::linspace(search.feh_bounds.0, search.feh_bounds.1, search.n_scan.0);
        let ages = crate::play::linspace(search.age_bounds.0, search.age_bounds.1, search.n_scan.1);
        let mut points: Vec<(f64, f64, f64)> = Vec::new();
        for &o in options {
            for &f in &fehs {
                for &a in &ages {
                    points.push((f, a, o));
                }
            }
        }
        points.par_iter().try_for_each(|&(f, a, o)| {
            let (f, a) = Self::single_key(f, a);
            self.marginals_at(v, f, a, o).map(|_| ())
        })
    }

    /// `unions.point_fit`: scan, Nelder-Mead, field profile, curvature errors (`play::point_fit_core`'s search, with
    /// the Nelder-Mead starts and the curvature points evaluated concurrently; each start is deterministic, so the
    /// result is the sequential one).
    fn point_fit(&self, v: &View, pos: &[usize], f_bhb: f64, start: Option<(f64, f64)>, search: &Search) -> Result<Single, String> {
        let (feh_bounds, age_bounds) = (search.feh_bounds, search.age_bounds);
        let calls = AtomicUsize::new(0);
        let inside = |x: &[f64; 2]| feh_bounds.0 <= x[0] && x[0] <= feh_bounds.1 && age_bounds.0 <= x[1] && x[1] <= age_bounds.1;
        let f = |x: &[f64; 2]| -> Result<f64, String> {
            if !inside(x) {
                return Ok(1e12);
            }
            calls.fetch_add(1, Ordering::Relaxed);
            self.single_nll(v, pos, x[0], x[1], f_bhb).map(|r| r.0)
        };
        let step = [
            (feh_bounds.1 - feh_bounds.0) / (search.n_scan.0 as f64 - 1.0),
            (age_bounds.1 - age_bounds.0) / (search.n_scan.1 as f64 - 1.0),
        ];
        let seeds: Vec<[f64; 2]> = match start {
            Some((a, b)) => vec![[a.clamp(feh_bounds.0, feh_bounds.1), b.clamp(age_bounds.0, age_bounds.1)]],
            None => {
                let mut scored = Vec::new();
                for a in crate::play::linspace(feh_bounds.0, feh_bounds.1, search.n_scan.0) {
                    for b in crate::play::linspace(age_bounds.0, age_bounds.1, search.n_scan.1) {
                        let x = [a, b];
                        scored.push((f(&x)?, x));
                    }
                }
                scored.sort_by(|p, q| p.0.partial_cmp(&q.0).unwrap_or(std::cmp::Ordering::Equal));
                scored.into_iter().take(search.n_starts.max(1)).map(|(_, x)| x).collect()
            }
        };
        let run = |s0: &[f64; 2]| -> Result<([f64; 2], f64, bool), String> {
            let simplex = [*s0, [s0[0] + 0.5 * step[0], s0[1]], [s0[0], s0[1] + 0.5 * step[1]]];
            let mut g = |x: &[f64; 2]| f(x);
            crate::play::nelder_mead(&mut g, simplex, 2e-3, 1e-3, 400)
        };
        let runs: Vec<Result<([f64; 2], f64, bool), String>> =
            if self.parallel { seeds.par_iter().map(run).collect() } else { seeds.iter().map(run).collect() };
        let mut best: Option<([f64; 2], f64, bool)> = None;
        for r in runs {
            let r = r?;
            if best.as_ref().is_none_or(|b| r.1 < b.1) {
                best = Some(r);
            }
        }
        let (x, _, success) = best.ok_or_else(|| "no Nelder-Mead start".to_string())?;
        let nll_x = f(&x)?;
        let steps = [0.05, 0.5];
        let probes: Vec<[f64; 2]> = (0..2)
            .flat_map(|i| {
                let (mut up, mut down) = (x, x);
                up[i] += steps[i];
                down[i] -= steps[i];
                [up, down]
            })
            .collect();
        let values: Vec<f64> = if self.parallel {
            probes.par_iter().map(|p| f(p)).collect::<Result<_, _>>()?
        } else {
            probes.iter().map(|p| f(p)).collect::<Result<_, _>>()?
        };
        let mut err = [f64::NAN; 2];
        for i in 0..2 {
            let (fu, fd) = (values[2 * i], values[2 * i + 1]);
            let h = steps[i];
            let curvature = (fu - 2.0 * nll_x + fd) / (h * h);
            if curvature > 1e-9 && fu.max(fd) < 1e11 {
                err[i] = (1.0 / curvature).sqrt();
            }
        }
        let (nll, z) = self.single_nll(v, pos, x[0], x[1], f_bhb)?;
        Ok(Single {
            feh: x[0],
            age: x[1],
            f_bhb,
            ll: -nll,
            field: 1.0 / (1.0 + (-z).exp()),
            feh_err: err[0],
            age_err: err[1],
            success,
            stars: pos.len(),
            evaluations: calls.load(Ordering::Relaxed),
            interval: None,
        })
    }

    /// `unions.single_population`: the best of the f_bhb options by likelihood (the first on a tie).
    fn fit_single(&self, v: &View, pos: &[usize], options: &[f64], start: Option<(f64, f64)>, search: &Search) -> Result<Single, String> {
        if start.is_none() {
            self.prefetch_scan(v, search, options)?;
        }
        let fits: Vec<Result<Single, String>> = if self.parallel {
            options.par_iter().map(|&o| self.point_fit(v, pos, o, start, search)).collect()
        } else {
            options.iter().map(|&o| self.point_fit(v, pos, o, start, search)).collect()
        };
        let mut best: Option<Single> = None;
        for f in fits {
            let f = f?;
            if best.as_ref().is_none_or(|b| f.ll > b.ll) {
                best = Some(f);
            }
        }
        best.ok_or_else(|| "no f_bhb options".to_string())
    }

    /// `unions.profile_interval`: the 1σ [Fe/H] interval of the profile likelihood (age optimised at each metallicity).
    fn profile_interval(&self, v: &View, pos: &[usize], best: &Single, search: &Search) -> Result<(f64, f64), String> {
        let (half_width, step, level): (f64, f64, f64) = (0.8, 0.1, 0.5);
        // numpy.arange(-half_width, half_width + 1e-9, step): start + i · (second − first)
        let (start, stop) = (-half_width, half_width + 1e-9);
        let len = ((stop - start) / step).ceil() as usize;
        let delta = (start + step) - start;
        let mut grid: Vec<f64> = (0..len)
            .map(|i| {
                let v = match i {
                    0 => start,
                    1 => start + step,
                    _ => start + i as f64 * delta,
                };
                (best.feh + v).max(search.feh_bounds.0).min(search.feh_bounds.1)
            })
            .collect();
        grid.push(best.feh);
        grid.sort_by(|a, b| a.partial_cmp(b).unwrap());
        grid.dedup();
        let f_bhb = best.f_bhb;
        let profile_at = |feh: f64| -> Result<f64, String> {
            let mut failure = None;
            let (fun, _, _) = brent_bounded(
                |age| match self.single_nll(v, pos, feh, age, f_bhb) {
                    Ok(v) => v.0,
                    Err(e) => {
                        failure = Some(e);
                        f64::NAN
                    }
                },
                search.age_bounds.0,
                search.age_bounds.1,
                0.05,
                500,
            );
            match failure {
                Some(e) => Err(e),
                None => Ok(fun),
            }
        };
        let prof: Vec<f64> = if self.parallel {
            grid.par_iter().map(|&f| profile_at(f)).collect::<Result<_, _>>()?
        } else {
            grid.iter().map(|&f| profile_at(f)).collect::<Result<_, _>>()?
        };
        let lowest = prof.iter().copied().fold(f64::INFINITY, f64::min);
        let prof: Vec<f64> = prof.iter().map(|p| p - lowest).collect();
        let mut centre = 0;
        for i in 1..prof.len() {
            if prof[i] < prof[centre] {
                centre = i;
            }
        }
        let crossing = |indices: Vec<usize>| -> f64 {
            let mut previous = centre;
            for &i in &indices {
                if prof[i] > level {
                    let (x0, x1, y0, y1) = (grid[previous], grid[i], prof[previous], prof[i]);
                    return x0 + (level - y0) * (x1 - x0) / (y1 - y0);
                }
                previous = i;
            }
            if let Some(&last) = indices.last() { grid[last] } else { grid[centre] }
        };
        Ok((crossing((0..centre).rev().collect()), crossing((centre + 1..grid.len()).collect())))
    }

    /// Per-draw log-likelihoods (rows × K) of a node mixture: log Σ_j w_j A_j − log Σ_j w_j T_j (`joint.draw_loglik`).
    fn draw_loglik_nodes(&self, nodes: &[(f64, f64)], f_bhb: f64, log_weights: Option<&[f64]>, rows: &[usize]) -> Result<Vec<Vec<f64>>, String> {
        let m = nodes.len();
        let lw: Vec<f64> = match log_weights {
            Some(w) if w.len() == m => w.to_vec(),
            Some(_) => return Err("node log weights must match the nodes".into()),
            None => vec![-(m as f64).ln(); m],
        };
        let per_node: Vec<Vec<Vec<(f64, f64)>>> = nodes
            .iter()
            .map(|&(f, a)| self.prepare(f, a, f_bhb).map(|atoms| self.kernel.draw_rows(&atoms, &self.ext_grid, rows)))
            .collect::<Result<_, _>>()?;
        let k = self.kernel.n_draw;
        Ok((0..rows.len())
            .into_par_iter()
            .map(|s| {
                let mut buffer = Vec::with_capacity(m);
                let (mut va, mut vt) = (vec![0.0; m], vec![0.0; m]);
                (0..k)
                    .map(|d| {
                        for j in 0..m {
                            let (la, lt) = per_node[j][s][d];
                            va[j] = la.max(-1e6) + lw[j];
                            vt[j] = lt + lw[j];
                        }
                        scipy_lse(&va, true, &mut buffer) - scipy_lse(&vt, true, &mut buffer)
                    })
                    .collect()
            })
            .collect())
    }

    fn score_single(&self, fit: &Single, rows: &[usize]) -> Result<Vec<Vec<f64>>, String> {
        self.draw_loglik_nodes(&[(fit.feh, fit.age)], fit.f_bhb, None, rows)
    }

    /// Per star and node, the draw-collapsed columns of a bundle with the field column last (`Columns.collapse` after
    /// `_assemble_columns`; the field's detected density is carried at the mean node detectability).
    fn node_columns(&self, nodes: &[(f64, f64)], f_bhb: f64, use_field: bool, rows: &[usize]) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>), String> {
        let m = nodes.len();
        let atoms: Vec<Atoms> = if self.parallel {
            nodes.par_iter().map(|&(f, a)| self.prepare(f, a, f_bhb)).collect::<Result<_, _>>()?
        } else {
            nodes.iter().map(|&(f, a)| self.prepare(f, a, f_bhb)).collect::<Result<_, _>>()?
        };
        let per_node: Vec<Vec<Vec<(f64, f64)>>> = atoms.iter().map(|at| self.kernel.draw_rows(at, &self.ext_grid, rows)).collect();
        let k = self.kernel.n_draw;
        let log_m = (m as f64).ln();
        let columns: Vec<(Vec<f64>, Vec<f64>)> = (0..rows.len())
            .into_par_iter()
            .map(|s| {
                let star = rows[s];
                let mut buffer = Vec::with_capacity(m.max(k));
                let mut t_nodes = vec![0.0; m];
                let mut a_lanes = vec![vec![0.0; k]; m + 1];
                let mut t_lanes = vec![vec![0.0; k]; m + 1];
                for d in 0..k {
                    let lw = self.kernel.log_w[star * k + d];
                    for j in 0..m {
                        let (la, lt) = per_node[j][s][d];
                        t_nodes[j] = lt;
                        a_lanes[j][d] = la.max(-1e6) + lw;
                        t_lanes[j][d] = lt + lw;
                    }
                    let tbar = scipy_lse(&t_nodes, true, &mut buffer) - log_m;
                    let field = if use_field { self.kernel.log_field[star * k + d] } else { f64::NEG_INFINITY };
                    a_lanes[m][d] = (field + tbar).max(-1e6) + lw;
                    t_lanes[m][d] = tbar + lw;
                }
                let a: Vec<f64> = a_lanes.iter().map(|lane| scipy_lse(lane, false, &mut buffer)).collect();
                let t: Vec<f64> = t_lanes.iter().map(|lane| scipy_lse(lane, false, &mut buffer)).collect();
                (a, t)
            })
            .collect();
        Ok(columns.into_iter().unzip())
    }

    fn cross_fit_plan(&self, plan: &Plan, options: &[f64], fold_options: &[f64], profile_errors: bool, search: &Search) -> Result<CrossFit, String> {
        let mut rows: Vec<usize> = plan.full.iter().chain(&plan.profile).copied().collect();
        for (_, train) in &plan.folds {
            if let Some(t) = train {
                rows.extend(t.iter().copied());
            }
        }
        rows.sort_unstable();
        rows.dedup();
        let view = View::new(self.next_view.fetch_add(1, Ordering::Relaxed), rows, self.kernel.n_star)?;
        let v = &view;
        let full_pos = self.positions(v, &plan.full)?;
        let mut all_options: Vec<f64> = options.to_vec();
        for o in fold_options {
            if !all_options.contains(o) {
                all_options.push(*o);
            }
        }
        self.prefetch_scan(v, search, &all_options)?;
        let full_fit = || -> Result<Single, String> {
            let mut full = self.fit_single(v, &full_pos, options, None, search)?;
            if profile_errors {
                let pos = self.positions(v, &plan.profile)?;
                full.interval = Some(self.profile_interval(v, &pos, &full, search)?);
            }
            Ok(full)
        };
        let fold_fit = |(_, train): &(Vec<usize>, Option<Vec<usize>>)| -> Result<Option<Single>, String> {
            match train {
                Some(rows) if !plan.aic => Ok(Some(self.fit_single(v, &self.positions(v, rows)?, fold_options, None, search)?)),
                _ => Ok(None),
            }
        };
        let (full, parts) = if self.parallel {
            rayon::join(full_fit, || plan.folds.par_iter().map(fold_fit).collect::<Result<Vec<_>, _>>())
        } else {
            (full_fit(), plan.folds.iter().map(fold_fit).collect::<Result<Vec<_>, _>>())
        };
        let (full, parts) = (full?, parts?);
        let k = self.kernel.n_draw;
        let mut values = vec![vec![f64::NAN; k]; plan.stars.len()];
        if plan.aic {
            let correction = 3.0 / plan.stars.len() as f64;
            let scored = self.score_single(&full, &plan.stars)?;
            for (row, s) in values.iter_mut().zip(scored) {
                *row = s.iter().map(|v| v - correction).collect();
            }
            return Ok(CrossFit { full, values, scoring: "full fit with AIC correction", correction });
        }
        let position: HashMap<usize, usize> = plan.stars.iter().enumerate().map(|(i, &s)| (s, i)).collect();
        let score_fold = |((fold, _), part): (&(Vec<usize>, Option<Vec<usize>>), &Option<Single>)| {
            let part = part.as_ref().unwrap_or(&full);
            self.score_single(part, fold).map(|v| (fold.clone(), v))
        };
        let scored: Vec<(Vec<usize>, Vec<Vec<f64>>)> = if self.parallel {
            plan.folds.par_iter().zip(parts.par_iter()).map(score_fold).collect::<Result<_, _>>()?
        } else {
            plan.folds.iter().zip(parts.iter()).map(score_fold).collect::<Result<_, _>>()?
        };
        for (fold, rows) in scored {
            for (s, v) in fold.iter().zip(rows) {
                values[position[s]] = v;
            }
        }
        Ok(CrossFit { full, values, scoring: "cross-fitted", correction: 0.0 })
    }

    /// `groups.marginal_loglik` for kernel rows.
    fn marginal_loglik(&self, values: &[Vec<f64>], rows: &[usize], field_fraction: f64) -> Vec<f64> {
        let k = self.kernel.n_draw;
        let use_field = field_fraction > 0.0;
        let f = py_min(py_max(field_fraction, 1e-12), 1.0 - 1e-12);
        let (lp, lf) = ((-f).ln_1p(), f.ln());
        let mut buffer = Vec::with_capacity(k);
        rows.iter()
            .zip(values)
            .map(|(&star, v)| {
                let lane: Vec<f64> = (0..k)
                    .map(|d| {
                        let pop = if v[d].is_finite() { v[d] } else { f64::NEG_INFINITY };
                        let per_draw = if use_field {
                            let fld = self.kernel.log_field[star * k + d];
                            let fld = if fld.is_finite() { fld } else { f64::NEG_INFINITY };
                            np_logaddexp(pop + lp, fld + lf)
                        } else {
                            pop
                        };
                        self.kernel.log_w[star * k + d] + per_draw
                    })
                    .collect();
                scipy_lse(&lane, true, &mut buffer)
            })
            .collect()
    }
}

/// numpy.logaddexp (with its −inf and equal-argument cases).
fn np_logaddexp(x: f64, y: f64) -> f64 {
    if x == y {
        return x + std::f64::consts::LN_2;
    }
    let tmp = x - y;
    if tmp > 0.0 {
        x + (-tmp).exp().ln_1p()
    } else if tmp <= 0.0 {
        y + tmp.exp().ln_1p()
    } else {
        tmp
    }
}

/// `groups.pair_statistic` / `union_statistic` on the per-star differences.
fn statistic(d: &[f64]) -> (f64, usize, f64, f64) {
    let d: Vec<f64> = d.iter().copied().filter(|v| v.is_finite()).collect();
    let n = d.len();
    if n < 2 {
        return (0.0, n, 0.0, 0.0);
    }
    let total = np_sum(&d);
    let sd = np_std_ddof1(&d);
    let z = if sd > 0.0 {
        total / (sd * (n as f64).sqrt())
    } else if total > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };
    (total, n, total / n as f64, z)
}

fn statistic_dict<'py>(py: Python<'py>, stat: (f64, usize, f64, f64), z_max: f64, per_star_max: f64) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("D", stat.0)?;
    d.set_item("n", stat.1)?;
    d.set_item("per_star", stat.2)?;
    d.set_item("z", stat.3)?;
    d.set_item("vetoed", stat.3 > z_max && stat.2 > per_star_max)?;
    Ok(d)
}

fn plan_from(py_plan: &Bound<'_, PyAny>) -> PyResult<Plan> {
    let get = |name: &str| py_plan.get_item(name);
    let folds_obj = get("folds")?;
    let mut folds = Vec::new();
    for item in folds_obj.try_iter()? {
        let item = item?;
        let fold = rows_from(&item.get_item(0)?)?;
        let train = item.get_item(1)?;
        let train = if train.is_none() { None } else { Some(rows_from(&train)?) };
        folds.push((fold, train));
    }
    Ok(Plan {
        stars: rows_from(&get("stars")?)?,
        full: rows_from(&get("full")?)?,
        profile: rows_from(&get("profile")?)?,
        folds,
        aic: get("aic")?.extract()?,
    })
}

fn values_array<'py>(py: Python<'py>, values: &[Vec<f64>], k: usize) -> PyResult<Bound<'py, PyAny>> {
    let flat: Vec<f64> = values.iter().flat_map(|r| r.iter().copied()).collect();
    Ok(PyArray1::from_vec(py, flat).reshape([values.len(), k])?.into_any())
}

fn matrix<'py>(py: Python<'py>, rows: &[Vec<f64>]) -> PyResult<Bound<'py, PyAny>> {
    let n = rows.len();
    let m = rows.first().map_or(0, |r| r.len());
    let flat: Vec<f64> = rows.iter().flat_map(|r| r.iter().copied()).collect();
    Ok(PyArray1::from_vec(py, flat).reshape([n, m])?.into_any())
}

#[pymethods]
impl PopulationModel {
    /// PopulationModel(kernel, grid_directory, family, g_powers, g_coeffs, rp_powers, rp_coeffs, ext_grid,
    /// dwarfs_colour, dwarfs_teff, giants_colour, giants_teff, active=None, ...).
    ///
    /// `kernel` holds the stars (their order defines the rows); the extinction polynomials are dustapprox's for G and
    /// RP (`population._dustapprox_polynomials`), the colour-temperature relation `population._colour_teff_relation`.
    /// `active` lists the rows any fit may use (default all). `parallel` runs fits, folds and scan points concurrently.
    /// `fast` uses the vectorised star loop (AVX2), equal to the exact one to rounding.
    #[new]
    #[pyo3(signature = (kernel, grid_directory, family, g_powers, g_coeffs, rp_powers, rp_coeffs, ext_grid, dwarfs_colour,
                        dwarfs_teff, giants_colour, giants_teff, active = None, r0 = 3.1, beta = 0.1, n_points = 140,
                        q_grid = None, max_cached = 2000, parallel = true, fast = false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        kernel: PyRef<'_, CmdKernel>,
        grid_directory: PathBuf,
        family: String,
        g_powers: PyReadonlyArray1<'_, i64>,
        g_coeffs: PyReadonlyArray1<'_, f64>,
        rp_powers: PyReadonlyArray1<'_, i64>,
        rp_coeffs: PyReadonlyArray1<'_, f64>,
        ext_grid: PyReadonlyArray1<'_, f64>,
        dwarfs_colour: PyReadonlyArray1<'_, f64>,
        dwarfs_teff: PyReadonlyArray1<'_, f64>,
        giants_colour: PyReadonlyArray1<'_, f64>,
        giants_teff: PyReadonlyArray1<'_, f64>,
        active: Option<&Bound<'_, PyAny>>,
        r0: f64,
        beta: f64,
        n_points: usize,
        q_grid: Option<&Bound<'_, PyAny>>,
        max_cached: usize,
        parallel: bool,
        fast: bool,
    ) -> PyResult<Self> {
        let mut kernel: CmdKernel = CmdKernel::clone(&kernel);
        if fast && !crate::kernel::fast_available() {
            return Err(PyValueError::new_err("fast=True needs AVX2"));
        }
        kernel.fast = fast;
        let n = kernel.n_star;
        let active = match active {
            Some(a) => rows_from(a)?,
            None => (0..n).collect(),
        };
        let view = View::new(0, active, n).map_err(err)?;
        let ext_grid = ext_grid.as_array().to_vec();
        if ext_grid.len() < 2 {
            return Err(PyValueError::new_err("the extinction grid needs two nodes"));
        }
        Ok(PopulationModel {
            kernel,
            grid: shared_grid(grid_directory, family, max_cached).map_err(err)?,
            poly_g: Polynomial::new(&g_powers.as_array().to_vec(), &g_coeffs.as_array().to_vec()).map_err(err)?,
            poly_rp: Polynomial::new(&rp_powers.as_array().to_vec(), &rp_coeffs.as_array().to_vec()).map_err(err)?,
            ext_grid,
            r0,
            dwarfs: (dwarfs_colour.as_array().to_vec(), dwarfs_teff.as_array().to_vec()),
            giants: (giants_colour.as_array().to_vec(), giants_teff.as_array().to_vec()),
            beta,
            n_points,
            q_grid: match q_grid {
                Some(q) => f64s_from(q)?,
                None => vec![0.5, 0.75, 1.0],
            },
            view,
            next_view: AtomicUsize::new(1),
            cache: Mutex::new(HashMap::new()),
            builds: AtomicUsize::new(0),
            parallel,
        })
    }

    /// Number of distinct trial points evaluated so far (the size of the marginal cache).
    #[getter]
    fn builds(&self) -> usize {
        self.builds.load(Ordering::Relaxed)
    }

    /// The active-star marginals at one trial point, keyed as `unions.FastMarginals` keys it: (a, t), each (n_active, 2).
    fn marginals<'py>(&self, py: Python<'py>, feh: f64, age: f64, f_bhb: f64) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let (f, a) = Self::single_key(feh, age);
        let m = py.detach(|| self.marginals_at(&self.view, f, a, f_bhb)).map_err(err)?;
        let a: Vec<Vec<f64>> = m.a.iter().map(|r| r.to_vec()).collect();
        let t: Vec<Vec<f64>> = m.t.iter().map(|r| r.to_vec()).collect();
        Ok((matrix(py, &a)?, matrix(py, &t)?))
    }

    /// (1) One isochrone plus the field (`unions.single_population`, with `profile_interval` when `profile`).
    #[pyo3(signature = (rows, f_bhb_options = vec![0.0, 0.5], start = None, feh_bounds = (-2.6, 0.2), age_bounds = (8.0, 14.0),
                        n_scan = (9, 5), n_starts = 3, profile = false))]
    #[allow(clippy::too_many_arguments)]
    fn fit_isochrone<'py>(
        &self,
        py: Python<'py>,
        rows: &Bound<'py, PyAny>,
        f_bhb_options: Vec<f64>,
        start: Option<(f64, f64)>,
        feh_bounds: (f64, f64),
        age_bounds: (f64, f64),
        n_scan: (usize, usize),
        n_starts: usize,
        profile: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let rows = rows_from(rows)?;
        let search = Search { feh_bounds, age_bounds, n_scan, n_starts };
        let fit = py
            .detach(|| -> Result<Single, String> {
                let v = &self.view;
                let pos = self.positions(v, &rows)?;
                let mut fit = self.fit_single(v, &pos, &f_bhb_options, start, &search)?;
                if profile {
                    fit.interval = Some(self.profile_interval(v, &pos, &fit, &search)?);
                }
                Ok(fit)
            })
            .map_err(err)?;
        fit.to_dict(py)
    }

    /// The profile-likelihood [Fe/H] interval around a given fit (`unions.profile_interval` alone): (lo, hi).
    #[pyo3(name = "profile_interval", signature = (rows, feh, age, f_bhb, feh_bounds = (-2.6, 0.2), age_bounds = (8.0, 14.0)))]
    #[allow(clippy::too_many_arguments)]
    fn profile_interval_py<'py>(
        &self,
        py: Python<'py>,
        rows: &Bound<'py, PyAny>,
        feh: f64,
        age: f64,
        f_bhb: f64,
        feh_bounds: (f64, f64),
        age_bounds: (f64, f64),
    ) -> PyResult<(f64, f64)> {
        let rows = rows_from(rows)?;
        let search = Search { feh_bounds, age_bounds, n_scan: (9, 5), n_starts: 3 };
        let best = Single {
            feh, age, f_bhb, ll: f64::NAN, field: f64::NAN, feh_err: f64::NAN, age_err: f64::NAN, success: true,
            stars: rows.len(), evaluations: 0, interval: None,
        };
        py.detach(|| {
            let v = &self.view;
            let pos = self.positions(v, &rows)?;
            self.profile_interval(v, &pos, &best, &search)
        })
        .map_err(err)
    }

    /// (2) One age with [Fe/H] ~ N(μ, σ²) plus the field (`cmdem.fit_point_spread`). `gh_nodes` and `gh_log_weights`
    /// are numpy's Gauss-Hermite nodes and log(w / √π) (odd count; the centre node carries the field column). Without
    /// `start` the single isochrone is fitted first (here, in Rust).
    #[pyo3(signature = (rows, f_bhb, gh_nodes, gh_log_weights, start = None, feh_bounds = (-2.6, 0.2), age_bounds = (8.0, 14.0),
                        sigma_max = 0.8, profile_sigmas = vec![0.0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6]))]
    #[allow(clippy::too_many_arguments)]
    fn fit_spread<'py>(
        &self,
        py: Python<'py>,
        rows: &Bound<'py, PyAny>,
        f_bhb: f64,
        gh_nodes: Vec<f64>,
        gh_log_weights: Vec<f64>,
        start: Option<(f64, f64)>,
        feh_bounds: (f64, f64),
        age_bounds: (f64, f64),
        sigma_max: f64,
        profile_sigmas: Vec<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let rows = rows_from(rows)?;
        if gh_nodes.len() % 2 == 0 || gh_nodes.len() != gh_log_weights.len() {
            return Err(PyValueError::new_err("an odd number of Gauss-Hermite nodes, with one log weight each"));
        }
        let search = Search { feh_bounds, age_bounds, n_scan: (9, 5), n_starts: 3 };
        let result = py
            .detach(|| -> Result<SpreadFit, String> {
                let pos = self.positions(&self.view, &rows)?;
                self.spread(&self.view, &pos, f_bhb, &gh_nodes, &gh_log_weights, start, &search, sigma_max, &profile_sigmas)
            })
            .map_err(err)?;
        let d = PyDict::new(py);
        d.set_item("model", "spread")?;
        d.set_item("feh", result.mu)?;
        d.set_item("age", result.age)?;
        d.set_item("sigma", result.sigma)?;
        d.set_item("f_bhb", f_bhb)?;
        d.set_item("field", result.field)?;
        d.set_item("feh_err", result.err[0])?;
        d.set_item("age_err", result.err[1])?;
        d.set_item("ll", result.ll)?;
        d.set_item("ll_sigma_zero", result.ll_zero)?;
        d.set_item("ts_sigma", result.ts)?;
        d.set_item("p_sigma_zero", result.p)?;
        d.set_item("profile_sigma", matrix(py, &result.profile.iter().map(|r| vec![r.0, r.1]).collect::<Vec<_>>())?)?;
        d.set_item("status", if result.success { "converged" } else { "max_iter" })?;
        d.set_item("at_edge", result.at_edge)?;
        d.set_item("n_isochrones", result.n_isochrones)?;
        d.set_item("stars", rows.len())?;
        Ok(d)
    }

    /// (3) Free weights over the templates `fehs` × `ages` (build_bundle order) with, when `with_field`, the field as one
    /// more weight: `joint.fit_population(model="bundle")` (field=True) or `joint.fit_field_population` (field=False).
    #[pyo3(signature = (rows, fehs, ages, f_bhb = 0.0, with_field = true, maxiter = 2000))]
    #[allow(clippy::too_many_arguments)]
    fn fit_bundle<'py>(
        &self,
        py: Python<'py>,
        rows: &Bound<'py, PyAny>,
        fehs: Vec<f64>,
        ages: Vec<f64>,
        f_bhb: f64,
        with_field: bool,
        maxiter: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let rows = rows_from(rows)?;
        let nodes: Vec<(f64, f64)> = fehs.iter().flat_map(|&f| ages.iter().map(move |&a| (f, a))).collect();
        let (log_pi, ll, ok, iterations) = py
            .detach(|| -> Result<(Vec<f64>, f64, bool, usize), String> {
                let (mut a, mut t) = self.node_columns(&nodes, f_bhb, with_field, &rows)?;
                if !with_field {
                    for r in a.iter_mut().chain(t.iter_mut()) {
                        r.pop();
                    }
                }
                Ok(fit_mixture_weights(&a, &t, maxiter))
            })
            .map_err(err)?;
        let d = PyDict::new(py);
        d.set_item("ll", ll)?;
        d.set_item("success", ok)?;
        d.set_item("iterations", iterations)?;
        d.set_item("stars", rows.len())?;
        d.set_item("f_bhb", f_bhb)?;
        if with_field {
            let m = nodes.len();
            let lz = lse(&log_pi[..m], true);
            let node_w: Vec<f64> = log_pi[..m].iter().map(|v| v - lz).collect();
            let feh: Vec<f64> = node_w.iter().zip(&nodes).map(|(w, n)| w.exp() * n.0).collect();
            let age: Vec<f64> = node_w.iter().zip(&nodes).map(|(w, n)| w.exp() * n.1).collect();
            d.set_item("model", "bundle")?;
            d.set_item("field", log_pi[m].exp())?;
            d.set_item("feh", np_sum(&feh))?;
            d.set_item("age", np_sum(&age))?;
            d.set_item("log_pi", PyArray1::from_vec(py, node_w))?;
        } else {
            d.set_item("model", "field")?;
            d.set_item("log_pi", PyArray1::from_vec(py, log_pi))?;
        }
        d.set_item("keys", PyList::new(py, nodes.iter().map(|n| (n.0, n.1)))?)?;
        Ok(d)
    }

    /// The draw-collapsed (star, node) columns `fit_bundle` optimises, field column last: (a, t).
    #[pyo3(signature = (rows, fehs, ages, f_bhb = 0.0, with_field = true))]
    fn bundle_columns<'py>(
        &self,
        py: Python<'py>,
        rows: &Bound<'py, PyAny>,
        fehs: Vec<f64>,
        ages: Vec<f64>,
        f_bhb: f64,
        with_field: bool,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let rows = rows_from(rows)?;
        let nodes: Vec<(f64, f64)> = fehs.iter().flat_map(|&f| ages.iter().map(move |&a| (f, a))).collect();
        let (a, t) = py.detach(|| self.node_columns(&nodes, f_bhb, with_field, &rows)).map_err(err)?;
        Ok((matrix(py, &a)?, matrix(py, &t)?))
    }

    /// (5) Per (row, draw) log-likelihoods of a node mixture (`joint.draw_loglik`): nodes are `fehs` × `ages`, weights
    /// `node_log_weights` (default equal). rows default to every kernel star.
    #[pyo3(signature = (fehs, ages, f_bhb = 0.0, node_log_weights = None, rows = None))]
    fn draw_loglik<'py>(
        &self,
        py: Python<'py>,
        fehs: Vec<f64>,
        ages: Vec<f64>,
        f_bhb: f64,
        node_log_weights: Option<Vec<f64>>,
        rows: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let rows = match rows {
            Some(r) => rows_from(r)?,
            None => (0..self.kernel.n_star).collect(),
        };
        let nodes: Vec<(f64, f64)> = fehs.iter().flat_map(|&f| ages.iter().map(move |&a| (f, a))).collect();
        let values = py.detach(|| self.draw_loglik_nodes(&nodes, f_bhb, node_log_weights.as_deref(), &rows)).map_err(err)?;
        values_array(py, &values, self.kernel.n_draw)
    }

    /// (5) `joint.population_draw_loglik` for a fitted population dict (models single, streamfinder, spread, bundle,
    /// field); spread needs `gh_nodes` / `gh_log_weights`, bundle and field their node grids `fehs` × `ages`.
    #[pyo3(signature = (fit, rows = None, gh_nodes = None, gh_log_weights = None, fehs = None, ages = None))]
    fn score<'py>(
        &self,
        py: Python<'py>,
        fit: &Bound<'py, PyDict>,
        rows: Option<&Bound<'py, PyAny>>,
        gh_nodes: Option<Vec<f64>>,
        gh_log_weights: Option<Vec<f64>>,
        fehs: Option<Vec<f64>>,
        ages: Option<Vec<f64>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let rows = match rows {
            Some(r) => rows_from(r)?,
            None => (0..self.kernel.n_star).collect(),
        };
        let model: String = fit.get_item("model")?.ok_or_else(|| PyValueError::new_err("fit has no model"))?.extract()?;
        let item = |name: &str| -> PyResult<Bound<'py, PyAny>> {
            fit.get_item(name)?.ok_or_else(|| PyValueError::new_err(format!("fit has no {name}")))
        };
        let f_bhb: f64 = match fit.get_item("f_bhb")? {
            Some(v) => v.extract()?,
            None => 0.0,
        };
        let (nodes, lw): (Vec<(f64, f64)>, Option<Vec<f64>>) = match model.as_str() {
            "single" | "streamfinder" => (vec![(item("feh")?.extract()?, item("age")?.extract()?)], None),
            "spread" => {
                let (x, w) = (gh_nodes.ok_or_else(|| PyValueError::new_err("spread needs gh_nodes"))?,
                              gh_log_weights.ok_or_else(|| PyValueError::new_err("spread needs gh_log_weights"))?);
                let (mu, sigma, age): (f64, f64, f64) = (item("feh")?.extract()?, item("sigma")?.extract()?, item("age")?.extract()?);
                let scale = 2f64.sqrt() * sigma;
                let age = py_round(age, 2);
                (x.iter().map(|&xi| (np_round(mu + scale * xi, 2).max(-2.9).min(0.3), age)).collect(), Some(w))
            }
            "bundle" | "field" => {
                let (f, a) = (fehs.ok_or_else(|| PyValueError::new_err("bundle and field need fehs"))?,
                              ages.ok_or_else(|| PyValueError::new_err("bundle and field need ages"))?);
                let lw = f64s_from(&item("log_pi")?)?;
                (f.iter().flat_map(|&x| a.iter().map(move |&y| (x, y))).collect(), Some(lw))
            }
            other => return Err(PyValueError::new_err(format!("unknown population model {other}"))),
        };
        let f_bhb = if model == "field" { 0.0 } else { f_bhb };
        let values = py.detach(|| self.draw_loglik_nodes(&nodes, f_bhb, lw.as_deref(), &rows)).map_err(err)?;
        values_array(py, &values, self.kernel.n_draw)
    }

    /// (6) `unions.cross_fit` for one plan (a dict: stars, full, profile, folds [(fold, train or None)], aic): the full
    /// fit, the members' held-out per-draw values (stars × K) and notes.
    #[pyo3(signature = (plan, f_bhb_options = vec![0.0, 0.5], fold_options = None, profile_errors = false,
                        feh_bounds = (-2.6, 0.2), age_bounds = (8.0, 14.0)))]
    #[allow(clippy::too_many_arguments)]
    fn cross_fit<'py>(
        &self,
        py: Python<'py>,
        plan: &Bound<'py, PyAny>,
        f_bhb_options: Vec<f64>,
        fold_options: Option<Vec<f64>>,
        profile_errors: bool,
        feh_bounds: (f64, f64),
        age_bounds: (f64, f64),
    ) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyAny>, Bound<'py, PyDict>)> {
        let plan = plan_from(plan)?;
        let fold_options = fold_options.unwrap_or_else(|| f_bhb_options.clone());
        let search = Search { feh_bounds, age_bounds, n_scan: (9, 5), n_starts: 3 };
        let before = self.builds();
        let cf = py.detach(|| self.cross_fit_plan(&plan, &f_bhb_options, &fold_options, profile_errors, &search)).map_err(err)?;
        let notes = PyDict::new(py);
        notes.set_item("scoring", cf.scoring)?;
        if cf.scoring != "cross-fitted" {
            notes.set_item("correction_per_star", cf.correction)?;
        }
        notes.set_item("shared_builds", self.builds() - before)?;
        Ok((cf.full.to_dict(py)?, values_array(py, &cf.values, self.kernel.n_draw)?, notes))
    }

    /// (4) Are A and B one population? Cross-fits A, B and A ∪ B (plans as for `cross_fit`), scores each set under the
    /// other's full fit, and returns the pairwise and the union statistics (`groups.pair_statistic`, `union_statistic`)
    /// with their veto decisions (z > `z` and D / n > `per_star`), plus the three fits. The union is fitted at A's and
    /// B's common f_bhb when they agree (`unions.inherited_f_bhb`).
    #[pyo3(signature = (plan_a, plan_b, plan_union, f_bhb_options = vec![0.0, 0.5], z = 3.0, per_star = 0.05, min_members = 8,
                        feh_bounds = (-2.6, 0.2), age_bounds = (8.0, 14.0)))]
    #[allow(clippy::too_many_arguments)]
    fn compatible<'py>(
        &self,
        py: Python<'py>,
        plan_a: &Bound<'py, PyAny>,
        plan_b: &Bound<'py, PyAny>,
        plan_union: &Bound<'py, PyAny>,
        f_bhb_options: Vec<f64>,
        z: f64,
        per_star: f64,
        min_members: usize,
        feh_bounds: (f64, f64),
        age_bounds: (f64, f64),
    ) -> PyResult<Bound<'py, PyDict>> {
        let (pa, pb, pu) = (plan_from(plan_a)?, plan_from(plan_b)?, plan_from(plan_union)?);
        let out = PyDict::new(py);
        if pa.stars.len() < min_members || pb.stars.len() < min_members {
            out.set_item("tested", false)?;
            out.set_item("vetoed", false)?;
            return Ok(out);
        }
        let search = Search { feh_bounds, age_bounds, n_scan: (9, 5), n_starts: 3 };
        type Outcome = (CrossFit, CrossFit, CrossFit, (f64, usize, f64, f64), (f64, usize, f64, f64));
        let result = py
            .detach(|| -> Result<Outcome, String> {
                let (ra, rb) = if self.parallel {
                    rayon::join(
                        || self.cross_fit_plan(&pa, &f_bhb_options, &f_bhb_options, false, &search),
                        || self.cross_fit_plan(&pb, &f_bhb_options, &f_bhb_options, false, &search),
                    )
                } else {
                    (
                        self.cross_fit_plan(&pa, &f_bhb_options, &f_bhb_options, false, &search),
                        self.cross_fit_plan(&pb, &f_bhb_options, &f_bhb_options, false, &search),
                    )
                };
                let (ca, cb) = (ra?, rb?);
                let union_options = if ca.full.f_bhb == cb.full.f_bhb { vec![ca.full.f_bhb] } else { f_bhb_options.clone() };
                let cu = self.cross_fit_plan(&pu, &union_options, &union_options, false, &search)?;
                let own_a = self.marginal_loglik(&ca.values, &pa.stars, ca.full.field);
                let own_b = self.marginal_loglik(&cb.values, &pb.stars, cb.full.field);
                let other_a = self.marginal_loglik(&self.score_single(&cb.full, &pa.stars)?, &pa.stars, cb.full.field);
                let other_b = self.marginal_loglik(&self.score_single(&ca.full, &pb.stars)?, &pb.stars, ca.full.field);
                let at: HashMap<usize, usize> = pu.stars.iter().enumerate().map(|(i, &s)| (s, i)).collect();
                let pick = |rows: &[usize]| -> Result<Vec<Vec<f64>>, String> {
                    rows.iter()
                        .map(|s| at.get(s).map(|&i| cu.values[i].clone()).ok_or_else(|| format!("row {s} is not in the union")))
                        .collect()
                };
                let union_a = self.marginal_loglik(&pick(&pa.stars)?, &pa.stars, cu.full.field);
                let union_b = self.marginal_loglik(&pick(&pb.stars)?, &pb.stars, cu.full.field);
                let pair: Vec<f64> = own_a.iter().zip(&other_a).map(|(o, x)| o - x)
                    .chain(own_b.iter().zip(&other_b).map(|(o, x)| o - x)).collect();
                let union: Vec<f64> = own_a.iter().zip(&union_a).map(|(o, x)| o - x)
                    .chain(own_b.iter().zip(&union_b).map(|(o, x)| o - x)).collect();
                Ok((ca, cb, cu, statistic(&pair), statistic(&union)))
            })
            .map_err(err)?;
        let (ca, cb, cu, pair, union) = result;
        out.set_item("tested", true)?;
        out.set_item("pair", statistic_dict(py, pair, z, per_star)?)?;
        let union_dict = statistic_dict(py, union, z, per_star)?;
        out.set_item("vetoed", union.3 > z && union.2 > per_star)?;
        out.set_item("union", union_dict)?;
        out.set_item("fit_a", ca.full.to_dict(py)?)?;
        out.set_item("fit_b", cb.full.to_dict(py)?)?;
        out.set_item("fit_union", cu.full.to_dict(py)?)?;
        out.set_item("values_a", values_array(py, &ca.values, self.kernel.n_draw)?)?;
        out.set_item("values_b", values_array(py, &cb.values, self.kernel.n_draw)?)?;
        out.set_item("values_union", values_array(py, &cu.values, self.kernel.n_draw)?)?;
        Ok(out)
    }

    /// `groups.marginal_loglik` for kernel rows: per-star log Σ_k r_k [(1 − f) L_pop + f L_field].
    fn marginal_loglik_rows<'py>(&self, py: Python<'py>, values: numpy::PyReadonlyArray2<'py, f64>, rows: &Bound<'py, PyAny>, field_fraction: f64) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let rows = rows_from(rows)?;
        let v = values.as_array();
        if v.dim() != (rows.len(), self.kernel.n_draw) {
            return Err(PyValueError::new_err("values must be (rows, K)"));
        }
        let vals: Vec<Vec<f64>> = v.rows().into_iter().map(|r| r.to_vec()).collect();
        Ok(PyArray1::from_vec(py, self.marginal_loglik(&vals, &rows, field_fraction)))
    }
}

struct SpreadFit {
    mu: f64,
    age: f64,
    sigma: f64,
    field: f64,
    err: [f64; 2],
    ll: f64,
    ll_zero: f64,
    ts: f64,
    p: f64,
    profile: Vec<(f64, f64)>,
    success: bool,
    at_edge: bool,
    n_isochrones: usize,
}

impl PopulationModel {
    #[allow(clippy::too_many_arguments)]
    fn spread(
        &self,
        v: &View,
        pos: &[usize],
        f_bhb: f64,
        gh_x: &[f64],
        gh_lw: &[f64],
        start: Option<(f64, f64)>,
        search: &Search,
        sigma_max: f64,
        profile_sigmas: &[f64],
    ) -> Result<SpreadFit, String> {
        let (feh_bounds, age_bounds) = (search.feh_bounds, search.age_bounds);
        let centre = gh_x.len() / 2;
        let sqrt2 = 2f64.sqrt();
        let used: Mutex<HashSet<(u64, u64)>> = Mutex::new(HashSet::new());
        let marginal = |feh: f64, age: f64| -> Result<Arc<Marg>, String> {
            let (f, a) = (py_round(feh.max(-2.9).min(0.3), 2), py_round(age, 2));
            used.lock().map_err(|e| e.to_string())?.insert((f.to_bits(), a.to_bits()));
            self.marginals_at(v, f, a, f_bhb)
        };
        let profile = |mu: f64, age: f64, sigma: f64| -> Result<(f64, f64), String> {
            let nodes: Vec<Arc<Marg>> = gh_x.iter().map(|&x| marginal(mu + sqrt2 * sigma * x, age)).collect::<Result<_, _>>()?;
            let mut buffer = Vec::with_capacity(gh_x.len());
            let mut lane = vec![0.0; gh_x.len()];
            let (mut a_pop, mut t_pop, mut a_fld, mut t_fld) = (Vec::with_capacity(pos.len()), Vec::with_capacity(pos.len()),
                                                                 Vec::with_capacity(pos.len()), Vec::with_capacity(pos.len()));
            for &p in pos {
                for (j, node) in nodes.iter().enumerate() {
                    lane[j] = node.a[p][0] + gh_lw[j];
                }
                a_pop.push(scipy_lse(&lane, false, &mut buffer));
                for (j, node) in nodes.iter().enumerate() {
                    lane[j] = node.t[p][0] + gh_lw[j];
                }
                t_pop.push(scipy_lse(&lane, false, &mut buffer));
                a_fld.push(nodes[centre].a[p][1]);
                t_fld.push(nodes[centre].t[p][1]);
            }
            let mut d = vec![0.0; pos.len()];
            let neg = |z: f64, d: &mut Vec<f64>| -> f64 {
                let f = expit(z);
                let (lp, lf) = ((-f).ln_1p(), f.ln());
                for i in 0..pos.len() {
                    d[i] = np_logaddexp(a_pop[i] + lp, a_fld[i] + lf) - np_logaddexp(t_pop[i] + lp, t_fld[i] + lf);
                }
                -np_sum(d)
            };
            let (fun, x, _) = brent_bounded(|z| neg(z, &mut d), -12.0, 6.0, 1e-4, 500);
            Ok((fun, x))
        };
        let inside = |mu: f64, age: f64| feh_bounds.0 <= mu && mu <= feh_bounds.1 && age_bounds.0 <= age && age <= age_bounds.1;
        let objective = |x: &[f64]| -> Result<f64, String> {
            if inside(x[0], x[1]) { Ok(profile(x[0], x[1], py_min(x[2].abs(), sigma_max))?.0) } else { Ok(1e12) }
        };
        let start = match start {
            Some(s) => s,
            None => {
                let p = self.fit_single(v, pos, &[f_bhb], None, search)?;
                (p.feh, p.age)
            }
        };
        let runs: Vec<Result<NmResult, String>> = {
            let run = |s0: f64| {
                let x0 = vec![start.0, start.1, s0];
                let simplex = vec![
                    x0.clone(),
                    vec![x0[0] + 0.1, x0[1] + 0.0, x0[2] + 0.0],
                    vec![x0[0] + 0.0, x0[1] + 0.5, x0[2] + 0.0],
                    vec![x0[0] + 0.0, x0[1] + 0.0, x0[2] + 0.1],
                ];
                nelder_mead_nd(&objective, simplex, 2e-3, 1e-3, 600, usize::MAX)
            };
            if self.parallel {
                [0.0, 0.15, 0.35].par_iter().map(|&s| run(s)).collect()
            } else {
                [0.0, 0.15, 0.35].iter().map(|&s| run(s)).collect()
            }
        };
        let mut best: Option<NmResult> = None;
        for r in runs {
            let r = r?;
            if best.as_ref().is_none_or(|b| r.fun < b.fun) {
                best = Some(r);
            }
        }
        let best = best.unwrap();
        let mut x_best = vec![best.x[0], best.x[1], py_min(best.x[2].abs(), sigma_max)];
        let at_start = vec![start.0, start.1, 0.0];
        if objective(&at_start)? < objective(&x_best)? {
            x_best = at_start;
        }
        let (mu, age, sigma) = (x_best[0], x_best[1], x_best[2]);
        let (ll, z) = profile(mu, age, sigma)?;
        let mut errors = [f64::NAN; 2];
        for (i, h) in [(0usize, 0.05), (1, 0.5)] {
            let mut up = x_best.clone();
            up[i] += h;
            let mut down = x_best.clone();
            down[i] -= h;
            let (fu, fd) = (objective(&up)?, objective(&down)?);
            let curvature = (fu - 2.0 * ll + fd) / (h * h);
            if curvature > 1e-9 && py_max(fu, fd) < 1e11 {
                errors[i] = (1.0 / curvature).sqrt();
            }
        }
        let profile_at = |s: f64| -> Result<(f64, f64), String> {
            let r = nelder_mead_nd(
                |y: &[f64]| objective(&[y[0], y[1], s]),
                vec![vec![mu, age], vec![mu + 0.1, age], vec![mu, age + 0.5]],
                2e-3,
                1e-3,
                300,
                usize::MAX,
            )?;
            Ok((s, -r.fun))
        };
        let sigmas: Vec<f64> = profile_sigmas.iter().copied().filter(|&s| s <= sigma_max).collect();
        let rows: Vec<(f64, f64)> = if self.parallel {
            sigmas.par_iter().map(|&s| profile_at(s)).collect::<Result<_, _>>()?
        } else {
            sigmas.iter().map(|&s| profile_at(s)).collect::<Result<_, _>>()?
        };
        let ll_zero = match rows.iter().find(|r| r.0 == 0.0) {
            Some(r) => r.1,
            None => {
                let r = nelder_mead_nd(|y: &[f64]| objective(&[y[0], y[1], 0.0]), default_simplex(&[mu, age]), 1e-4, 1e-4, 400, 400)?;
                -r.fun
            }
        };
        let ts = py_max(0.0, 2.0 * (-ll - ll_zero));
        let p = if ts > 0.0 { 0.5 * libm::erfc((ts / 2.0).sqrt()) } else { 1.0 };
        let at_edge = py_min(mu - feh_bounds.0, feh_bounds.1 - mu) < 0.01
            || py_min(age - age_bounds.0, age_bounds.1 - age) < 0.05
            || sigma > sigma_max - 0.01;
        let n_isochrones = used.lock().map_err(|e| e.to_string())?.len();
        Ok(SpreadFit {
            mu,
            age,
            sigma,
            field: expit(z),
            err: errors,
            ll: -ll,
            ll_zero,
            ts,
            p,
            profile: rows,
            success: best.success,
            at_edge,
            n_isochrones,
        })
    }
}

/// `joint.fit_mixture_weights` alone, on given (star, node) columns a, t: (log π, log-likelihood, converged).
#[pyfunction]
#[pyo3(signature = (a, t, maxiter = 2000))]
pub fn fit_mixture_weights_columns<'py>(
    py: Python<'py>,
    a: numpy::PyReadonlyArray2<'py, f64>,
    t: numpy::PyReadonlyArray2<'py, f64>,
    maxiter: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64, bool)> {
    if a.as_array().dim() != t.as_array().dim() {
        return Err(PyValueError::new_err("a and t must have the same shape"));
    }
    let av: Vec<Vec<f64>> = a.as_array().rows().into_iter().map(|r| r.to_vec()).collect();
    let tv: Vec<Vec<f64>> = t.as_array().rows().into_iter().map(|r| r.to_vec()).collect();
    let (log_pi, ll, ok, _) = py.detach(|| fit_mixture_weights(&av, &tv, maxiter));
    Ok((PyArray1::from_vec(py, log_pi), ll, ok))
}

/// Python's round(x, digits) as this crate computes it (for tests).
#[pyfunction]
pub fn round_like_python(x: f64, digits: usize) -> f64 {
    py_round(x, digits)
}

