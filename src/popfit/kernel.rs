//! The population likelihood's hot loop (DesiSubstructure ClaudeScratch/PopFitv2, 2026-09-30): for each star, the IMF x selection
//! weighted sum of Gaussians over a template of isochrone points, and the smallest quadratic form to the sequence points.
//!
//! Per star n with position X_n (absolute g, r, z) and inverse covariance A_n, over template points x_k (sorted in r) with weights w_k:
//!     like_n = sum_k w_k exp(-q_nk / 2),   q_nk = (X_n - x_k)^T A_n (X_n - x_k)
//!     minq_n = min over k with seq_k of q_nk
//! Only points with |r_n - r_k| < half_width_n are visited (binary search in the sorted r). Outside the window q_nk >= dr^2 / C_rr, so with
//! half_width = K sqrt(C_rr) each skipped term is below exp(-K^2 / 2) of its weight, while the window holds a term of at least
//! exp(-minq_all / 2): a star falls back to the full template when its window is empty, when its closest visited point has q > K^2 / 2
//! (so skipped terms are < exp(-K^2 / 4) relative), or when no sequence point in the window has q <= K^2 / 2 (so minq is exact).
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// the second pass keeps terms within DQ of the star's smallest q: dropped terms are < exp(-DQ/2) = 1e-13 of the largest one
const DQ: f64 = 60.0;

/// one rayon pool per requested size, built on first use and reused (building a pool per call cost ~1 ms: most of a small call)
fn pool(n_threads: usize) -> Option<Arc<rayon::ThreadPool>> {
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    let mut map = POOLS.get_or_init(|| Mutex::new(HashMap::new())).lock().ok()?;
    if let Some(p) = map.get(&n_threads) {
        return Some(p.clone());
    }
    let p = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(n_threads).build().ok()?);
    map.insert(n_threads, p.clone());
    Some(p)
}

#[inline]
fn quad(a: &[f64], d0: f64, d1: f64, d2: f64) -> f64 {
    a[0] * d0 * d0 + a[4] * d1 * d1 + a[8] * d2 * d2 + 2.0 * (a[1] * d0 * d1 + a[2] * d0 * d2 + a[5] * d1 * d2)
}

/// pop_terms(X (n, 3), A (n, 3, 3), half_width (n), tx (K, 3) sorted by column 1, tw (K), seq (K) as 0/1, k_sigma, n_threads = 0,
/// far_sigma = 0) -> (like (n), minq (n)); n_threads 0 = rayon's global pool, otherwise a pool of that size.
/// far_sigma > 0 (the far-star shortcut): a star whose closest point in its window is beyond far_sigma skips the full-template fallback
/// and the exp over the full template: it returns its window sum (a lower bound, off only for stars > k_sigma from every point) and its
/// EXACT smallest q to the sequence (a q-only scan), so distances and any cut on them are unchanged
#[pyfunction]
#[pyo3(signature = (x, a, half_width, tx, tw, seq, k_sigma, n_threads = 0, far_sigma = 0.0))]
#[allow(clippy::too_many_arguments)]
pub fn pop_terms<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    a: PyReadonlyArray3<'py, f64>,
    half_width: PyReadonlyArray1<'py, f64>,
    tx: PyReadonlyArray2<'py, f64>,
    tw: PyReadonlyArray1<'py, f64>,
    seq: PyReadonlyArray1<'py, u8>,
    k_sigma: f64,
    n_threads: usize,
    far_sigma: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let x = x.as_array();
    let a = a.as_array();
    let hw = half_width.as_array();
    let tx = tx.as_array();
    let tw = tw.as_array();
    let seq = seq.as_array();
    let n = x.nrows();
    let k = tx.nrows();
    let xs: Vec<[f64; 3]> = (0..n).map(|i| [x[[i, 0]], x[[i, 1]], x[[i, 2]]]).collect();
    let am: Vec<[f64; 9]> = (0..n)
        .map(|i| {
            let mut m = [0.0; 9];
            for r in 0..3 {
                for c in 0..3 {
                    m[3 * r + c] = a[[i, r, c]];
                }
            }
            m
        })
        .collect();
    let hws: Vec<f64> = hw.iter().copied().collect();
    let t: Vec<[f64; 3]> = (0..k).map(|j| [tx[[j, 0]], tx[[j, 1]], tx[[j, 2]]]).collect();
    let w: Vec<f64> = tw.iter().copied().collect();
    let sq: Vec<bool> = seq.iter().map(|&s| s != 0).collect();
    let r_sorted: Vec<f64> = t.iter().map(|p| p[1]).collect();
    let q_cut = k_sigma * k_sigma;

    let run = || -> Vec<(f64, f64)> {
        (0..n)
            .into_par_iter()
            .map(|i| {
                let [x0, x1, x2] = xs[i];
                if !(x0.is_finite() && x1.is_finite() && x2.is_finite()) {
                    return (0.0, f64::NAN);
                }
                let am = &am[i];
                // two passes: the smallest q (no exp), then exp only where q < q_min + DQ (the rest is < exp(-DQ/2) of the largest term)
                let scan = |lo: usize, hi: usize| {
                    let mut minq = f64::INFINITY;
                    let mut minq_all = f64::INFINITY;
                    for j in lo..hi {
                        let q = quad(am, x0 - t[j][0], x1 - t[j][1], x2 - t[j][2]);
                        if q < minq_all {
                            minq_all = q;
                        }
                        if sq[j] && q < minq {
                            minq = q;
                        }
                    }
                    let q_top = minq_all + DQ;
                    let mut like = 0.0;
                    for j in lo..hi {
                        let q = quad(am, x0 - t[j][0], x1 - t[j][1], x2 - t[j][2]);
                        if q < q_top {
                            like += w[j] * (-0.5 * q).exp();
                        }
                    }
                    (like, minq, minq_all)
                };
                let lo = r_sorted.partition_point(|&r| r < x1 - hws[i]);
                let hi = r_sorted.partition_point(|&r| r <= x1 + hws[i]);
                let (like, minq, minq_all) = scan(lo, hi);
                let far_q = far_sigma * far_sigma;
                if far_sigma > 0.0 && far_sigma <= k_sigma && hi > lo && minq_all > far_q {
                    // the far-star shortcut: no exp over the full template - only a q scan, so the sequence distance stays exact
                    // (the likelihood is the window sum: exact to the skipped terms, a lower bound only for stars >k_sigma from every point)
                    let mut minq_full = f64::INFINITY;
                    for j in 0..k {
                        if sq[j] {
                            let q = quad(am, x0 - t[j][0], x1 - t[j][1], x2 - t[j][2]);
                            if q < minq_full {
                                minq_full = q;
                            }
                        }
                    }
                    return (like, minq_full);
                }
                if hi <= lo || minq_all > 0.5 * q_cut || !(minq <= 0.5 * q_cut) {
                    let (like, minq, _) = scan(0, k);
                    return (like, minq);
                }
                (like, minq)
            })
            .collect()
    };
    let out: Vec<(f64, f64)> = py.detach(|| {
        if n_threads == 0 {
            run()
        } else {
            match pool(n_threads) {
                Some(p) => p.install(run),
                None => run(),
            }
        }
    });
    let like: Vec<f64> = out.iter().map(|o| o.0).collect();
    let minq: Vec<f64> = out.iter().map(|o| o.1).collect();
    Ok((like.into_pyarray(py), minq.into_pyarray(py)))
}
