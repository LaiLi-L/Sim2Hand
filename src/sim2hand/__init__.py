"""A lightweight robotics toolkit for MuJoCo and Isaac Sim."""

__version__ = "1.3.1"

from .config import Config

__all__ = ["Config", "Stamp", "attach", "render_before_close", "iter_rgb_windows"]


def __getattr__(name):
    # The desktop monitor and CLI help should not load the HDF5 or NumPy runtimes.
    if name in ("Stamp", "attach"):
        from . import session

        value = getattr(session, name)
    elif name == "render_before_close":
        from .adapters.isaac.training import render_before_close as value
    elif name == "iter_rgb_windows":
        from .visual import iter_rgb_windows as value
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()).union(__all__))
