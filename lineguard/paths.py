"""Shared paths for the reference checkout and isolated reproduction runs."""

import os
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
RUN = Path(os.environ.get("LINEGUARD_OUTPUT", ROOT))
MODELS = Path(os.environ.get("LINEGUARD_MODELS", ROOT / "models"))
DOCS = RUN / "docs"
OUT = RUN / "results"


@contextmanager
def checkpoint(path):
    """Read an individual checkpoint or one named member, without extracting files."""
    path = Path(path)
    if path.is_file():
        with path.open("rb") as stream:
            yield stream
        return
    archive = path.parent / "checkpoints.zip"
    if not archive.is_file():
        raise FileNotFoundError(f"Missing {path} and {archive}")
    with ZipFile(archive) as z:
        try:
            raw = z.read(path.name)
        except KeyError as exc:
            raise FileNotFoundError(f"{path.name} is not in {archive}") from exc
    with BytesIO(raw) as stream:
        yield stream
