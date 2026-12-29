"""Isaac Sim's classic camera interface, with and without CPU device keywords."""

from functools import lru_cache
import inspect

from . import as_numpy


@lru_cache(maxsize=32)
def _options(fn):
    # Cache classes and unbound functions only. Retaining a bound Camera method
    # would also retain its render product after the caller closed the scene.
    return frozenset(
        p.name
        for p in inspect.signature(fn).parameters.values()
        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    )


def _accepts(method, name):
    return name in _options(getattr(method, "__func__", method))


def create(Camera, *, prim_path, name, resolution):
    options = (
        {"annotator_device": "cpu"} if _accepts(Camera, "annotator_device") else {}
    )
    return Camera(prim_path=prim_path, name=name, resolution=resolution, **options)


def initialize(cam):
    # In 4.5 initialize() always attaches the RGB annotator.
    if _accepts(cam.initialize, "attach_rgb_annotator"):
        cam.initialize(attach_rgb_annotator=True)
    else:
        cam.initialize()


def aperture(cam, value):
    # Both implementations set vertical aperture from the actual render size.
    if _accepts(cam.set_horizontal_aperture, "maintain_square_pixels"):
        cam.set_horizontal_aperture(value, maintain_square_pixels=True)
    else:
        cam.set_horizontal_aperture(value)


def _cpu(method):
    return method(device="cpu") if _accepts(method, "device") else method()


def read_rgb(cam):
    data = _cpu(cam.get_rgb)
    return None if data is None else as_numpy(data)


def intrinsics(cam):
    return as_numpy(_cpu(cam.get_intrinsics_matrix))


def detach(cam):
    if "rgb" in getattr(cam, "_custom_annotators", {}):
        cam.remove_rgb_from_frame()
    elif not hasattr(cam, "destroy"):
        rgb = getattr(cam, "_rgb_annotator", None)
        if rgb is not None:
            rgb.detach()
    clock = getattr(cam, "_fabric_time_annotator", None)
    if clock is not None:
        clock.detach()


def destroy(cam):
    if hasattr(cam, "destroy"):
        cam.destroy()
    else:
        # In 4.5 Camera owns its anonymous product until __del__. Release it
        # before the next view is allocated. Never touch an external product.
        product = getattr(cam, "_render_product", None)
        if product is not None:
            product.destroy()
            cam._render_product = None
