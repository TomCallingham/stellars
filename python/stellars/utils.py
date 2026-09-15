from .config import folder_temp
from typing import Literal

AlphaMode = Literal["solar", "enhanced", "depleted", 0.0, 0.4, -0.2]


def select_model(
    *,
    alpha: AlphaMode = "solar",
    overshooting: bool = True,
    diffusion: bool = True,
    mass_loss: bool = True,
    He: Literal[0.247, 0.275, 0.300, 0.320] = 0.247,
) -> str:
    """
    Return BaSTI model_dir string like:
      P00O1D1E1Y247  (solar-scaled, [alpha/Fe]=0.0)
      P04O1D1E1Y247  (alpha-enhanced, [alpha/Fe]=+0.4)
      M02O1D1E1Y247  (alpha-depleted, [alpha/Fe]=-0.2)

    The suffix encodes physics flags:
      O{0/1} overshooting
      D{0/1} diffusion
      E{0/1} mass-loss
      Y{247/275/300/320} helium fraction x1000
    """
    if alpha in ("solar", 0.0):
        prefix = "P00"
    elif alpha in ("enhanced", 0.4):
        prefix = "P04"
    elif alpha in ("depleted", -0.2):
        prefix = "M02"
    else:
        raise ValueError(
            f"alpha must be one of solar/enhanced/depleted or 0.0/0.4/-0.2; got {alpha!r}"
        )

    y = int(round(He * 1000))
    model = f"{prefix}O{int(overshooting)}D{int(diffusion)}E{int(mass_loss)}Y{y:03d}"
    return model


from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlretrieve
from tqdm import tqdm


def download(
    url: str, out_dir: str | Path = folder_temp, filename: str | None = None
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if filename is None:
        filename = Path(urlparse(url).path).name or "download.tar"
    out_path = out_dir / filename

    bar = None

    def hook(blocknum: int, blocksize: int, totalsize: int):
        nonlocal bar
        downloaded = blocknum * blocksize
        if bar is None:
            # totalsize may be -1 if unknown
            bar = tqdm(
                total=totalsize if totalsize > 0 else None,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
            )
        # tqdm wants increments
        bar.update(downloaded - bar.n)

    print("Downloading....")
    try:
        urlretrieve(url, out_path, reporthook=hook)
    finally:
        if bar is not None:
            bar.close()

    return out_path
