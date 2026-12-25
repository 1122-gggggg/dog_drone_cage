"""Where code, map data and videos live; each can be overridden with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _path(variable: str, default: Path) -> Path:
    return Path(os.environ.get(variable) or default).expanduser().resolve()


DATA = _path("CAGE_DATA", ROOT / "data")  # maps, poses and alignment (see README)
VIDEOS = _path("CAGE_VIDEOS", ROOT / "videos")
WULAI = _path("CAGE_WULAI", ROOT / "wulai-sfm-localization")
EDM = _path("CAGE_EDM", WULAI / "mapping/third_party/EDM")
CALIB = ROOT / "calib"
DRONE_VIDEO = VIDEOS / "P2560256.MP4"
DOG_VIDEO = VIDEOS / "機器狗同時.mp4"
DRONE_MODEL = DATA / "site_export/cage_drone/model"  # COLMAP format, map units
DOG_MODEL = DATA / "site_export/cage_dogmap/model"
