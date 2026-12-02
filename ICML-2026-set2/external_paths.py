import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = os.environ.get(
    "UDBM_V1_DATA_ROOT",
    os.path.join(str(ROOT), "data"),
)


def add_external_paths() -> None:
    for path in (ROOT,):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
