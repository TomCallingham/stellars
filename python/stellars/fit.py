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


def fitting_percent(IsoFam: "IsochroneFamily", obs_x, p=75, obs_err=None):
    """obs_err (optional, one per row): distances are divided by it (distance / error throughout)"""
    d2s = np.zeros(len(IsoFam.files), dtype=float)
    # N = obs_x.shape[0]
    for i, tree in enumerate(IsoFam.mag_col_trees):
        dist_2 = tree.query(obs_x, sqr_dists=True)[0]
        if obs_err is not None:
            dist_2 = dist_2 / obs_err**2
        d2_cut = np.nanpercentile(dist_2, [p])
        dist_2[d2_cut < dist_2] = d2_cut
        d2s[i] = np.mean(dist_2)
    ind_iso_best = np.argmin(d2s)
    iso_best = IsoFam.load_isochrone(ind_iso_best)
    return d2s, ind_iso_best, iso_best


def fitting_robust(
    IsoFam: "IsochroneFamily", obs_x, p_start=75, p_min=50, verbose=True, obs_err=None
):
    ind_iso_best = fitting_percent(IsoFam, obs_x, p=p_start, obs_err=obs_err)[1]

    n = obs_x.shape[0]
    ind_percent = int(np.ceil(n * p_min / 100))
    dist_2 = IsoFam.mag_col_trees[ind_iso_best].query(obs_x, sqr_dists=True)[0]
    if obs_err is not None:
        dist_2 = dist_2 / obs_err**2
    sort_dist = np.sort(np.sqrt(dist_2))
    ks_dist = np.linspace(0, sort_dist[-1], obs_x.shape[0]) - sort_dist
    if ks_dist.max() > 0 and np.argmax(ks_dist) < ind_percent:
        # The kink asks to cut more stars than the p_min floor allows: cut at the floor instead (Tom, 2026-11-02: "if it wants to cut at 60%,
        # under the max of 80%, it should instead cut at the max"). Before, the kink search was restricted to the stars above the floor, and with
        # few stars the kink there compared the line with the first outlier itself (T2-058: 13 stars, 2 blue dwarfs) and fell back to ALL stars.
        p_max = p_min
    elif ks_dist[ind_percent:].max(initial=0) > 0:
        ind_max = ind_percent + np.argmax(ks_dist[ind_percent:])
        p_max = 100 * (ind_max / n)
    else:
        # No kink beyond the floor: fit ALL the stars (p_max = 100), not the p_min fraction (Tom, 2026-09-30: "if no kink is found, it should
        # fall back on using all stars, not the default fraction"). argmax of the zeroed entries would return 0 (p_max = 0, a fit to the
        # single closest star); the last entry is always 0 by construction, so this is every n <= 9 at p_min = 80. Before 2026-09-30 this
        # fell back to p_max = p_min (b195b83).
        p_max = 100.0

    if verbose:
        print(f"Fitting with p_max:{p_max:.1f}")
    d2s, ind_iso_best, iso_best = fitting_percent(IsoFam, obs_x, p_max, obs_err=obs_err)
    return d2s, ind_iso_best, iso_best, p_max


def distance_bhb_decam(obs_x):
    """distance (mag) of each absolute DECam (g, r) row to the empirical BHB ridge (cmd.bhb_locus_decam, Bystrom et al.); NaN rows NaN"""
    from pykdtree.kdtree import KDTree
    from .cmd import bhb_locus_decam
    col, mr = bhb_locus_decam()
    tree = KDTree(np.ascontiguousarray(np.stack([mr + col, mr], axis=-1), dtype=np.float64))
    obs_x = np.asarray(obs_x, dtype=np.float64)
    finite = np.isfinite(obs_x).all(axis=1)
    dist = np.full(obs_x.shape[0], np.nan)
    dist[finite] = tree.query(np.ascontiguousarray(obs_x[finite]))[0]
    return dist


def fitting_robust_filter(
    IsoFam: "IsochroneFamily", obs_x, filter_x=None, p_start=80, p_min=80, min_dist=0.01, max_dist=None, bhb_dist=None, verbose=True,
    obs_err=None, filter_err=None,
):
    """The robust fit's CMD outliers as a cut. fitting_robust on obs_x picks the isochrone from the obs_x stars inside p_max (the kink in
    their sorted distances); the stars beyond it are the outliers fitting_percent caps. A star passes if its distance to that isochrone
    is within d_cut = max(the p_max-th percentile obs_x distance, min_dist): the floor min_dist (mag) keeps a population the isochrone
    fits well from losing its outer 100 - p_max per cent; max_dist (mag, optional) caps it, so a scattered population cannot widen its own
    cut. bhb_dist (mag, DECam only): a star also passes if it is within bhb_dist of the
    empirical BHB ridge (distance_bhb_decam), since the model's HB colour need not match the population's. Returns the boolean filter for
    filter_x (default obs_x; rows with non-finite magnitudes are False), ind_iso_best, iso_best, p_max and d_cut.
    obs_err / filter_err (optional, one error per row of obs_x / filter_x; filter_err defaults to obs_err when filter_x is obs_x): every
    distance - the fit, the kink, the cut, min_dist, max_dist and bhb_dist - is then distance / error; rows with a non-finite error fail."""
    obs_x = np.asarray(obs_x, dtype=np.float64)
    obs_scale = np.ones(obs_x.shape[0]) if obs_err is None else np.asarray(obs_err, dtype=np.float64)
    finite = np.isfinite(obs_x).all(axis=1) & np.isfinite(obs_scale)
    _, ind_iso_best, iso_best, p_max = fitting_robust(
        IsoFam, np.ascontiguousarray(obs_x[finite]), p_start=p_start, p_min=p_min, verbose=verbose,
        obs_err=None if obs_err is None else obs_scale[finite],
    )
    d_cut = max(np.sqrt(np.nanpercentile(IsoFam.distance_tree(obs_x, ind_iso_best) / obs_scale**2, p_max)), min_dist)
    if max_dist is not None:
        d_cut = min(d_cut, max_dist)
    if filter_x is None:
        filter_x, filter_scale = obs_x, obs_scale
    else:
        filter_x = np.asarray(filter_x, dtype=np.float64)
        filter_scale = np.ones(filter_x.shape[0]) if obs_err is None else np.asarray(filter_err, dtype=np.float64)
    d2 = IsoFam.distance_tree(filter_x, ind_iso_best) / filter_scale**2
    keep = np.isfinite(d2) & (d2 <= d_cut**2)
    if bhb_dist is not None:
        assert IsoFam.system == "decam", "the BHB ridge is DECam (g, r)"
        keep |= distance_bhb_decam(filter_x) / filter_scale <= bhb_dist
    return keep, ind_iso_best, iso_best, p_max, d_cut
