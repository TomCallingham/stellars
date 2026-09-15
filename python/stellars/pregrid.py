import tarfile
from .utils import download
from .process_txt_isochrone import convert_iso_txt_parquet
from .config import folder_temp, folder_txt
from pathlib import Path
from tqdm import tqdm

pre_url = "http://basti-iac.oa-abruzzo.inaf.it/PREISOCS/"


def pre_grid_download_url(model, system="decam"):
    return f"{pre_url}{model}/{model}_{system}.tar"


def download_pregrid(model, system="decam"):
    url = pre_grid_download_url(model, system)
    pre_grid_tar = download(url, out_dir=folder_temp)

    isochrone_grid_name = pre_grid_tar.stem

    folder_temp_grid = Path(f"{folder_temp}{isochrone_grid_name}")
    folder_txt_grid = Path(f"{folder_txt}{isochrone_grid_name}")

    print("Unzipping...")
    with tarfile.open(pre_grid_tar, "r:tar") as tar:
        tar.extractall(folder_temp_grid, filter="data")

    gz_files = list(folder_temp_grid.glob("**.**.tar.gz"))

    for gz_file in (bar := tqdm(gz_files, desc="Unzipping", unit="file")):
        bar.set_postfix_str(Path(gz_file).name)
        with tarfile.open(gz_file, "r:gz") as tar:
            tar.extractall(folder_txt_grid, filter="data")
    txt_files = list(folder_txt_grid.glob("**/**/**.isc_**"))

    print("converting to parquet...")
    for p_txt in (bar := tqdm(txt_files, desc="Converting", unit="file")):
        bar.set_postfix_str(Path(p_txt).name)
        convert_iso_txt_parquet(p_txt)
    print("Converted all!")

