from .config import folder_txt,folder_parquet
from pathlib import Path
import polars as pl
import numpy as np
import re

def convert_iso_txt_parquet(path_txt):
    rel = path_txt.relative_to(folder_txt)
    path_parquet = (folder_parquet / rel).with_suffix(".parquet")
    
    out_dir = Path(path_parquet.parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    df,metadata = read_isochrone_txt_with_metadata(path_txt)
    save_parquet_with_metadata(df,metadata,path_parquet)

    
    
def read_isochrone_txt_with_metadata(file_path):
    # Read lines
    with open(file_path, "r") as f:
        lines = f.readlines()
    # Extract metadata
    metadata_pattern = (
    r"Np\s*=\s*(\d+)\s*"
    r"\[M/H\]\s*=\s*([-\d.]+)\s*"
    r"Z\s*=\s*([\d.]+)\s*"
    r"Y\s*=\s*([\d.]+)\s*"
    r"Age \(Myr\)\s*=\s*([\d.]+)"
    )
    match = re.search(metadata_pattern, lines[4])
    
    if  match:
        metadata = {
            "Np": int(match.group(1)),
            "MH": float(match.group(2)),
            "Z": float(match.group(3)),
            "Y": float(match.group(4)),
            "Age_Myr": float(match.group(5))
        }
    else:
        raise ValueError("Metadata not found")
    columns = lines[6].lstrip("#").strip().split()
    data = np.loadtxt(lines[8:], dtype=np.float64)
    df = pl.DataFrame(data, schema=columns).cast(pl.Float64)

    return df, metadata
    
    
def save_parquet_with_metadata(df: pl.DataFrame, metadata: dict, output_path: str):
    # Convert metadata dict to string for Parquet storage
    parquet_metadata = {k: str(v) for k, v in metadata.items()}

    # Write DataFrame to parquet with metadata
    df.write_parquet(output_path, metadata=parquet_metadata)
