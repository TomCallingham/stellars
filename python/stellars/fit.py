from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from .classes import IsochroneFamily
import numpy as np


def fitting_mean(IsoFam: "IsochroneFamily", obs_x):
    d2s = np.zeros(len(IsoFam.files), dtype=float)
    for i, tree in enumerate(IsoFam.mag_col_trees):
        dist_2 = tree.query(obs_x)[0] ** 2
        d2s[i] = np.mean(dist_2)
    ind_iso_best = np.argmin(d2s)
    iso_best = IsoFam.load_isochrone(ind_iso_best)
    return d2s, ind_iso_best, iso_best


def fitting_med(IsoFam: "IsochroneFamily", obs_x):
    d2s = np.zeros(len(IsoFam.files), dtype=float)
    for i, tree in enumerate(IsoFam.mag_col_trees):
        dist_2 = tree.query(obs_x)[0] ** 2
        d2s[i] = np.median(dist_2)
    ind_iso_best = np.argmin(d2s)
    iso_best = IsoFam.load_isochrone(ind_iso_best)
    return d2s, ind_iso_best, iso_best


def fitting_percent(IsoFam: "IsochroneFamily", obs_x, p=75):
    d2s = np.zeros(len(IsoFam.files), dtype=float)
    # N = obs_x.shape[0]
    for i, tree in enumerate(IsoFam.mag_col_trees):
        dist_2 = tree.query(obs_x, sqr_dists=True)[0]
        d2_cut = np.nanpercentile(dist_2, [p])
        dist_2[d2_cut < dist_2] = d2_cut
        d2s[i] = np.mean(dist_2)
    ind_iso_best = np.argmin(d2s)
    iso_best = IsoFam.load_isochrone(ind_iso_best)
    return d2s, ind_iso_best, iso_best


def fitting_robust(
    IsoFam: "IsochroneFamily", obs_x, p_start=75, p_min=50, verbose=True
):
    ind_iso_best = fitting_percent(IsoFam, obs_x, p=p_start)[1]

    n = obs_x.shape[0]
    ind_percent = int(np.ceil(n * p_min / 100))
    dist_2 = IsoFam.mag_col_trees[ind_iso_best].query(obs_x, sqr_dists=True)[0]
    sort_dist = np.sort(np.sqrt(dist_2))
    ks_dist = np.linspace(0, sort_dist[-1], obs_x.shape[0]) - sort_dist
    ks_dist[:ind_percent] = 0
    if ks_dist.max() > 0:
        ind_max = np.argmax(ks_dist)
        p_max = 100 * (ind_max / n)
    else:
        # No kink beyond the floor: fit ALL the stars (p_max = 100), not the p_min fraction (Tom, 2026-09-30: "if no kink is found, it should
        # fall back on using all stars, not the default fraction"). argmax of the zeroed entries would return 0 (p_max = 0, a fit to the
        # single closest star); the last entry is always 0 by construction, so this is every n <= 9 at p_min = 80. Before 2026-09-30 this
        # fell back to p_max = p_min (b195b83).
        p_max = 100.0

    if verbose:
        print(f"Fitting with p_max:{p_max:.1f}")
    d2s, ind_iso_best, iso_best = fitting_percent(IsoFam, obs_x, p_max)
    return d2s, ind_iso_best, iso_best, p_max


def fitting_robust_filter(
    IsoFam: "IsochroneFamily", obs_x, filter_x=None, p_start=80, p_min=80, verbose=True
):
    """The robust fit's CMD outliers as a cut. fitting_robust on obs_x picks the isochrone from the obs_x stars inside p_max (the kink in
    their sorted distances); the stars beyond it are the outliers fitting_percent caps. A star passes if its squared distance to that
    isochrone is within the p_max-th percentile of obs_x's (fitting_percent's cap). Returns the boolean filter for filter_x (default
    obs_x; rows with non-finite magnitudes are False), with ind_iso_best, iso_best and p_max."""
    obs_x = np.asarray(obs_x, dtype=np.float64)
    finite = np.isfinite(obs_x).all(axis=1)
    _, ind_iso_best, iso_best, p_max = fitting_robust(
        IsoFam, np.ascontiguousarray(obs_x[finite]), p_start=p_start, p_min=p_min, verbose=verbose
    )
    d2_cut = np.nanpercentile(IsoFam.distance_tree(obs_x, ind_iso_best), p_max)
    filter_x = obs_x if filter_x is None else np.asarray(filter_x, dtype=np.float64)
    d2 = IsoFam.distance_tree(filter_x, ind_iso_best)
    return np.isfinite(d2) & (d2 <= d2_cut), ind_iso_best, iso_best, p_max
