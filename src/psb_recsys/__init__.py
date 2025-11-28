"""PSB Banking Recommendation System."""

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("psb-recsys")
except PackageNotFoundError:  # pragma: no cover - during editable installs
    __version__ = "0.0.0"

__all__ = ["__version__"]

