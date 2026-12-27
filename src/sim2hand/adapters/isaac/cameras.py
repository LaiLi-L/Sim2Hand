"""Logical pinhole views. Reading an authored USD camera allocates no RenderProduct."""

import numpy as np

from ...inspect import require


def pinhole(
    name,
    eye,
    target,
    *,
    parent="world",
    resolution=(320, 240),
    fx_px=None,
    up=None,
    consumers=("training",),
):
    """Create a centered, square-pixel perspective view in the named parent's frame."""
    view = dict(
        id=name,
        parent=parent,
        resolution=list(resolution),
        projection="pinhole",
        offset=list(eye),
        look_at=list(target),
        consumers=list(consumers),
        fx_px=resolution[0] * 0.9 if fx_px is None else fx_px,
    )
    if up is not None:
        view["up"] = list(up)
    return view


def from_prim(stage, spec, links, bodies):
    """Extract static local camera extrinsics and the pinhole lens from a composed prim."""
    from pxr import UsdGeom

    require(
        set(spec) <= {"id", "prim", "resolution", "consumers", "mode"},
        "A USD camera uses its own lens and pose. Do not supply manual extrinsics.",
    )
    p = stage.GetPrimAtPath(spec["prim"])
    require(
        p and p.IsA(UsdGeom.Camera), "Expected a USD Camera at " + str(spec["prim"])
    )
    camera = UsdGeom.Camera(p)
    require(
        camera.GetProjectionAttr().Get() == "perspective"
        and not any(
            abs(a.Get()) > 1e-6
            for a in (
                camera.GetHorizontalApertureOffsetAttr(),
                camera.GetVerticalApertureOffsetAttr(),
            )
        ),
        "Only centered perspective cameras are supported",
    )
    model = p.GetAttribute("cameraProjectionType")
    require(
        (not model or model.Get() in (None, "pinhole"))
        and not any("LensDistortion" in name for name in p.GetAppliedSchemas()),
        "Use a custom renderer for distorted camera models",
    )
    width, height = spec["resolution"]
    aperture = camera.GetHorizontalApertureAttr().Get()
    require(
        aperture > 0
        and abs(aperture / camera.GetVerticalApertureAttr().Get() - width / height)
        < 1e-4,
        "Camera aperture and requested aspect ratio differ. Specify a calibrated pinhole view.",
    )
    cache = UsdGeom.XformCache()
    matrix = np.asarray(cache.GetLocalToWorldTransform(p), dtype=float).T
    by_path = {v: k for k, v in links.items()}
    parent = "world"
    ancestor = p.GetParent()
    while not ancestor.IsPseudoRoot():
        path = str(ancestor.GetPath())
        require(
            path not in bodies.values(),
            "A body-mounted camera needs an explicit registered link",
        )
        if path in by_path:
            matrix = np.linalg.solve(
                np.asarray(cache.GetLocalToWorldTransform(ancestor)).T, matrix
            )
            parent = by_path[path]
            break
        ancestor = ancestor.GetParent()
    rotation, xyz = matrix[:3, :3], matrix[:3, 3]
    require(
        np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
        and np.linalg.det(rotation) > 0,
        "Camera has a scale, shear or reflection",
    )
    view = pinhole(
        spec["id"],
        xyz.tolist(),
        (xyz - rotation[:, 2]).tolist(),
        up=rotation[:, 1].tolist(),
        parent=parent,
        resolution=spec["resolution"],
        fx_px=width * camera.GetFocalLengthAttr().Get() / aperture,
        consumers=spec.get("consumers", ["training"]),
    )
    view["clip_m"] = list(camera.GetClippingRangeAttr().Get())
    view["source_prim"] = spec["prim"]
    if "mode" in spec:
        view["mode"] = spec["mode"]
    return view
