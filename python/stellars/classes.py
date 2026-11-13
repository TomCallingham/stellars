from pathlib import Path
import polars as pl
import numpy as np
import os

# from scipy.spatial import KDTree
from pykdtree.kdtree import KDTree
from tqdm import tqdm
from .config import folder_parquet
from .fit import fitting_mean, fitting_med, fitting_percent, fitting_robust, fitting_robust_filter
from .pregrid import download_pregrid

from concurrent.futures import ThreadPoolExecutor


class Isochrone:
    def __init__(
        self, file_name="/home/tcallingh/data/BaSTI/Decams_parquet/base_file.parquet"
    ):
        self.file_name = file_name
        self.init_data()
        self.init_metadata()

    def init_data(self):
        df = pl.read_parquet(self.file_name)
        self.df = df

    def init_metadata(self):
        self.metadata = dict(pl.read_parquet_metadata(self.file_name))
        del self.metadata["ARROW:schema"]
        self.age = float(self.metadata["Age_Myr"]) / 1000
        self.mh = float(self.metadata["MH"])

    # def draw_star_bin(self, ind_bin):
    #     return self.g[ind_bin]


_system_default_mag = {"decam": "r", "gaia-dr3": "G"}
_system_default_fit_colours = {"decam": ["g", "r"], "gaia-dr3": ["G", "G_RP"]}


class IsochroneFamily:
    def __init__(self, model, system="decam"):
        self.model = model
        self.system = system
        self.family_file = get_model_family_file(model, system)
        self.family_folder = get_model_folder(model, system)

        self.mag_col = _system_default_mag[system]
        self.fit_cols = _system_default_fit_colours[system]

        self.init_base()
        self.loaded_isochrones = {}
        self._mag_col_trees = None

    def load_isochrone(self, ind_iso) -> Isochrone | list[Isochrone]:
        file = self.files[ind_iso]
        if isinstance(ind_iso, list):
            return [self.load_single_isochrone(f) for f in file]
        return self.load_single_isochrone(ind_iso)

    def load_single_isochrone(self, ind_iso: int) -> Isochrone:
        if ind_iso in self.loaded_isochrones:
            return self.loaded_isochrones[ind_iso]
        file = f"{self.family_folder}/{self.files[ind_iso]}"
        iso = Isochrone(file)
        self.loaded_isochrones[ind_iso] = iso
        return iso

    def load_isochrone_age_met(self, age, met) -> Isochrone:
        ind_iso = self.find_ind_age_met(age, met)
        return self.load_isochrone(ind_iso)

    def find_ind_age_met(self, age, met) -> int | list[int]:
        age_met = np.vstack((np.asarray(age), np.asarray(met))).T
        ind_iso = self.kstree.query(age_met)[1]
        if age_met.shape[0] == 1:
            ind_iso = ind_iso[0]
        return ind_iso

    def init_base(self):
        if not os.path.isfile(self.family_file):
            create_iso_family(self.model, self.system)
        df = pl.read_parquet(self.family_file)
        self.ages_mets = df.select(["ages", "mets"]).to_numpy()
        self.files = df["files"].to_numpy()
        self.kstree = KDTree(self.ages_mets)

    def _iso_path(self, iso_ind: int) -> str:
        return f"{self.family_folder}/{self.files[iso_ind]}"

    def _read_iso_fit_X(self, iso_ind: int, *, dtype=np.float32) -> np.ndarray:
        parq_file = self._iso_path(iso_ind)
        return pl.read_parquet(parq_file, columns=self.fit_cols).v.astype(dtype)

    @property
    def mag_col_trees(self):
        if self._mag_col_trees is None:
            self.setup_iso_trees()
        return self._mag_col_trees

    def setup_iso_trees(
        self,
        workers: int = 8,
        dtype=np.float64,
    ):
        print("setting up trees...")
        """
        Build per-isochrone (col, mag) arrays and optionally cKDTrees.
        reads min  from parquet
        """
        # one packed file per family (packed_fit_X): opening the ~5000 small isochrone files cold on the cluster's CephFS takes
        # 0.5-9 s each (3.6 ms when cached), i.e. hours per worker on a node that has not read them before - the PopFit "deadlock"
        xs = self.packed_fit_X(workers=workers)
        self._mag_col_trees = [KDTree(x.astype(dtype)) for x in xs]
        print("Trees built!")

    def _packed_file(self) -> Path:
        return self.family_folder.joinpath(f"{self.model}_{self.system}_fitX_{'_'.join(self.fit_cols)}.npz")

    def packed_fit_X(self, workers: int = 8) -> list[np.ndarray]:
        """Every isochrone's fit columns (float64, as stored), in self.files order, from the family's packed .npz; written once
        (atomically, so concurrent workers are safe) from the individual files if missing or built for a different file list."""
        packed = self._packed_file()
        if packed.is_file():
            with np.load(packed, allow_pickle=False) as npz:
                if np.array_equal(npz["files"], self.files.astype(str)):
                    x, offsets = npz["x"], npz["offsets"]
                    return [x[offsets[i]:offsets[i + 1]] for i in range(len(self.files))]
            print(f"{packed.name}: file list differs from the family, repacking")
        print(f"packing {len(self.files)} isochrones into {packed.name} (once)...")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            xs = list(ex.map(lambda i: self._read_iso_fit_X(i, dtype=np.float64), range(len(self.files))))
        offsets = np.concatenate([[0], np.cumsum([len(x) for x in xs])])
        tmp = packed.with_name(f"{packed.stem}.{os.getpid()}.tmp.npz")
        np.savez(tmp, x=np.concatenate(xs), offsets=offsets, files=self.files.astype(str))
        os.replace(tmp, packed)
        return xs

    def fit_mean(self, obs_x):
        return fitting_mean(self, obs_x)

    def fit_med(self, obs_x):
        return fitting_med(self, obs_x)

    def fit_percent(self, obs_x, p=75):
        return fitting_percent(self, obs_x, p)

    def fit_robust(self, obs_x, p_start=80, p_min=80, verbose=True):
        return fitting_robust(
            self, obs_x, p_start=p_start, p_min=p_min, verbose=verbose
        )

    def fit_robust_filter(self, obs_x, filter_x=None, p_start=80, p_min=80, min_dist=0.01, max_dist=None, bhb_dist=None, verbose=True,
                          obs_err=None, filter_err=None):
        return fitting_robust_filter(
            self, obs_x, filter_x=filter_x, p_start=p_start, p_min=p_min, min_dist=min_dist, max_dist=max_dist, bhb_dist=bhb_dist, verbose=verbose,
            obs_err=obs_err, filter_err=filter_err,
        )

    def distance_tree(self, obs_x, iso_ind):
        finite_filt = np.isfinite(obs_x).all(axis=1)
        dist_2 = np.full(obs_x.shape[0], np.nan)
        dist_2[finite_filt] = self.mag_col_trees[iso_ind].query(
            obs_x[finite_filt, :], sqr_dists=True
        )[0]
        return dist_2


def get_model_folder(model, system="decam"):
    model_folder = Path(f"{folder_parquet}{model}_{system}/")
    return model_folder


def get_model_family_file(model, system="decam"):
    return get_model_folder(model, system).joinpath(f"{model}_{system}_family.parquet")


def create_iso_family(model, system):
    print(f"Creating IsoFamily for {model} {system}")
    family_file = get_model_family_file(model, system)
    family_folder = get_model_folder(model, system)

    all_files = list(family_folder.glob("**/**.parquet"))

    n_files = len(all_files)
    print(f"{n_files} Found")
    if n_files < 100:
        print("Under 100 isos found, downloading Pre Grid")
        download_pregrid(model, system)
        return create_iso_family(model, system)

    mets, ages, files = [], [], []

    for f in (bar := tqdm(all_files, desc="indexing...", unit="file")):
        bar.set_postfix_str(f.name)
        try:
            meta_data = pl.read_parquet_metadata(f)
            age_meta = float(meta_data["Age_Myr"]) / 1000
            ages.append(age_meta)
            met_meta = float(meta_data["MH"])
            mets.append(met_meta)
            abs_path = Path(f).resolve()
            rel_path = abs_path.relative_to(family_folder)
            files.append(str(rel_path))
        except Exception as e:
            if "family" not in f.name:
                print(e)
                print(f)
    mets, ages, files = np.asarray(mets), np.asarray(ages), np.asarray(files)
    sort_idx = np.lexsort((ages, mets))
    mets, ages, files = mets[sort_idx], ages[sort_idx], files[sort_idx]
    df = pl.from_dict({"mets": mets, "ages": ages, "files": files})
    df.write_parquet(family_file)
    return IsochroneFamily(model, system)
