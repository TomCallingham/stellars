"""Colour-magnitude signal densities from stellars isochrones, for matched-filter stream selections.

Systems: "DECam" (colour g - r, magnitude M_r) and "Gaia" (colour BP - RP, magnitude M_G), absolute magnitudes.
A template is an isochrone's points weighted by the IMF along initial mass (brighter than the survey limit at the stream's
distance) plus a blue horizontal branch locus. The signal density is the template smeared in colour by the star's photometric
error, an intrinsic colour width and in magnitude by the distance-modulus spread; it is tabulated on a colour-magnitude grid at
a few colour-error levels (the "cube") and interpolated per star. Used by rivers.norv (Gaia / DECam scoring without radial
velocities).
"""
import numpy as np
from scipy.ndimage import gaussian_filter

DECAM_DEPTH = {"g": 24.0, "r": 23.4}   # DECaLS DR9 typical 5 sigma point-source depths
DECAM_LIMIT = 23.0                     # r used as the template's faint limit in DECam
GAIA_LIMIT = 20.7                      # G at which Gaia DR3 completeness falls off
CMD_GRID = {"DECam": (np.linspace(-0.5, 1.5, 201), np.linspace(-4, 8, 241)),
            "Gaia": (np.linspace(-0.5, 2.0, 251), np.linspace(-4, 8, 241))}
SIG_LEVELS = np.array([0.01, 0.02, 0.04, 0.08, 0.16, 0.32])   # colour-error levels the cube is tabulated at
IMF_SLOPE = -2.35                      # Salpeter


def isochrone_index(family, age_gyr, feh):
    """index of the family's isochrone at the grid age and [M/H] nearest the request"""
    ages = np.unique(family.ages_mets[:, 0])
    mets = np.unique(family.ages_mets[:, 1])
    return int(family.find_ind_age_met(ages[np.argmin(np.abs(ages - age_gyr))], mets[np.argmin(np.abs(mets - feh))]))


def bhb_locus_decam():
    """blue horizontal branch ridge line in DECam (g - r, M_r) (Bystrom et al.)"""
    col = np.linspace(-0.3, 0.0, 100)
    mg = 0.566 - 0.392 * col + 2.729 * col ** 2 + 29.1128 * col ** 3 + 113.569 * col ** 4
    mg[col > -0.05] = 0.564 - 0.5 * col[col > -0.05]
    return col, mg - col


def colour_error(system, app, app2):
    """1 sigma colour error: DECaLS from the survey depths (app = r, app2 = g), Gaia DR3 from pygaia (app = G)"""
    if system == "DECam":
        err_r = 1.0857 / (5 * 10 ** (-0.4 * (np.asarray(app, dtype=float) - DECAM_DEPTH["r"])))
        err_g = 1.0857 / (5 * 10 ** (-0.4 * (np.asarray(app2, dtype=float) - DECAM_DEPTH["g"])))
        return np.sqrt(err_g ** 2 + err_r ** 2)
    from pygaia.errors.photometric import magnitude_uncertainty
    g = np.clip(np.nan_to_num(np.asarray(app, dtype=float), nan=21.0), 4.0, 21.0)
    return np.sqrt(magnitude_uncertainty("bp", g, release="dr3") ** 2 + magnitude_uncertainty("rp", g, release="dr3") ** 2) / 1000


def colour_transform(g_r, bp_rp, g_minus_r):
    """quadratic fits of Gaia BP - RP and G - r against DECam g - r, from stars with both photometries (pass hot, bright stars)"""
    ok = np.isfinite(g_r) & np.isfinite(bp_rp) & np.isfinite(g_minus_r)
    return {"bprp": np.polyfit(g_r[ok], bp_rp[ok], 2), "G-r": np.polyfit(g_r[ok], g_minus_r[ok], 2), "n": int(ok.sum())}


def template_points(iso_df, system, transform, f_bhb, m_limit):
    """isochrone points (IMF-weighted along initial mass, brighter than m_limit) and BHB points; weights sum to 1"""
    mini = iso_df["M/Mo(ini)"].to_numpy()
    w_iso = np.clip(np.gradient(mini), 0, None) * mini ** IMF_SLOPE
    if system == "DECam":
        c_iso = (iso_df["g"] - iso_df["r"]).to_numpy()
        m_iso = iso_df["r"].to_numpy()
    else:
        c_iso = (iso_df["G_BP"] - iso_df["G_RP"]).to_numpy()
        m_iso = iso_df["G"].to_numpy()
    keep = m_iso < m_limit
    c_iso, m_iso, w_iso = c_iso[keep], m_iso[keep], w_iso[keep]
    w_iso = (1 - f_bhb) * w_iso / w_iso.sum()
    gr_bhb, mr_bhb = bhb_locus_decam()
    if system == "DECam":
        c_bhb, m_bhb = gr_bhb, mr_bhb
    else:
        c_bhb = np.polyval(transform["bprp"], gr_bhb)
        m_bhb = mr_bhb + np.polyval(transform["G-r"], gr_bhb)
    w_bhb = np.full(len(c_bhb), f_bhb / len(c_bhb))
    return np.concatenate([c_iso, c_bhb]), np.concatenate([m_iso, m_bhb]), np.concatenate([w_iso, w_bhb])


def signal_cube(points, system, sigma_int, sigma_mu):
    """signal CMD density (per mag^2) on CMD_GRID at every SIG_LEVELS colour error"""
    cg, mg = CMD_GRID[system]
    dc = cg[1] - cg[0]
    dmag = mg[1] - mg[0]
    hist = np.histogram2d(points[0], points[1], bins=[cg, mg], weights=points[2])[0]
    cube = []
    for s in SIG_LEVELS:
        sc = np.sqrt(s ** 2 + sigma_int ** 2)
        dens = gaussian_filter(hist, sigma=[sc / dc, sigma_mu / dmag], mode="constant")
        cube.append(dens / (dens.sum() * dc * dmag))
    return np.array(cube)


def lookup_signal(cube, system, c, m, sig):
    """signal density at each star, interpolated in log colour error between the cube's levels (0 outside the grid)"""
    cg, mg = CMD_GRID[system]
    ic = np.clip(np.searchsorted(cg, c) - 1, 0, len(cg) - 2)
    im = np.clip(np.searchsorted(mg, m) - 1, 0, len(mg) - 2)
    inside = (c > cg[0]) & (c < cg[-1]) & (m > mg[0]) & (m < mg[-1])
    ls = np.log(np.clip(np.nan_to_num(sig, nan=SIG_LEVELS[-1]), SIG_LEVELS[0], SIG_LEVELS[-1]))
    x = np.interp(ls, np.log(SIG_LEVELS), np.arange(len(SIG_LEVELS)))
    lo = np.floor(x).astype(int)
    hi = np.minimum(lo + 1, len(SIG_LEVELS) - 1)
    f = x - lo
    val = (1 - f) * cube[lo, ic, im] + f * cube[hi, ic, im]
    return np.where(inside & np.isfinite(c) & np.isfinite(m), val, 0.0)


def isochrone_signal(family, system, age_gyr, feh, transform, distmod, sigma_int, sigma_mu, f_bhb=0.05, limit=None):
    """the signal cube of one isochrone at a stream distance modulus: template truncated at the apparent-magnitude limit (default: the survey limit), smeared"""
    if limit is None:
        limit = DECAM_LIMIT if system == "DECam" else GAIA_LIMIT
    iso_df = family.load_isochrone(isochrone_index(family, age_gyr, feh)).df
    return signal_cube(template_points(iso_df, system, transform, f_bhb, limit - distmod), system, sigma_int, sigma_mu)
