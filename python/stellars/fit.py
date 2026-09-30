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
