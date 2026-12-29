"""Read a local franka_description bundle supplied with the URDF importer.

This loader targets just its Panda URDF and triangulated, metre-scale DAE
files. Both arms are authored in memory. It never converts into the simulator
installation or downloads assets. Other robots should use the host interface.
"""

from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

from ...geometry import quaternion
from .handover import BASE, JOINTS, PROFILE

BUNDLE = Path("data/urdf/robots/franka_description")
MODEL = "robots/panda_arm_hand.urdf"
STEMS = [f"link{i}" for i in range(8)] + ["hand", "finger"]


def locate(exe=None):
    custom = os.environ.get("S2H_FRANKA_DESCRIPTION")
    if custom:
        path = Path(custom).expanduser().resolve()
        if not (path / MODEL).is_file():
            raise FileNotFoundError(f"Missing {MODEL} in S2H_FRANKA_DESCRIPTION")
        return path
    home = Path(exe or sys.executable).resolve().parent
    roots = [home, *list(home.parents)[:3]]
    if os.environ.get("ISAAC_PATH"):
        roots.append(Path(os.environ["ISAAC_PATH"]))
    # Standalone and pip installations place the extension in different roots.
    # Only inspect the selected interpreter's own package directory.
    for root in (home, home.parent):
        if root.name.lower() in ("scripts", "bin"):
            base = root.parent
            roots.append(base / "Lib/site-packages/isaacsim")
            roots.extend(
                sorted((base / "lib").glob("python3.*/site-packages/isaacsim"))
            )
    for root in dict.fromkeys(roots):
        for extensions in ("exts", "extscache", "extsDeprecated"):
            for prefix in ("isaacsim.asset.importer.urdf", "omni.importer.urdf"):
                for ext in sorted((root / extensions).glob(prefix + "*")):
                    if (ext.name == prefix or ext.name.startswith(prefix + "-")) and (
                        ext / BUNDLE / MODEL
                    ).is_file():
                        return ext / BUNDLE
    raise FileNotFoundError(
        "Dual Panda needs the URDF importer's franka_description. "
        "Set S2H_FRANKA_DESCRIPTION to the folder containing robots/ and meshes/."
    )


def fingerprint(folder):
    h = sha256()
    for entry in (
        [MODEL]
        + [f"meshes/visual/{k}.dae" for k in STEMS]
        + [f"meshes/collision/{k}.stl" for k in STEMS if k != "finger"]
    ):
        h.update(entry.encode())
        h.update(sha256((folder / entry).read_bytes()).digest())
    return dict(kind="franka_description", version=PROFILE, sha256=h.hexdigest())


def rot(axis, angle):
    c, s = np.cos(angle), np.sin(angle)
    r = np.eye(3)
    j, k = (axis + 1) % 3, (axis + 2) % 3
    r[j, j], r[k, k], r[k, j], r[j, k] = c, c, s, -s
    return r


def matrix(xyz, rotation):
    t = np.eye(4)
    t[:3, 3], t[:3, :3] = xyz, rotation
    return t


def origin(tag):
    xyz = np.fromstring(tag.attrib["xyz"], sep=" ")
    x, y, z = np.fromstring(tag.attrib["rpy"], sep=" ")
    return matrix(xyz, rot(2, z) @ rot(1, y) @ rot(0, x))


def joints(folder):
    """Collapse just the unpowered, massless link8 into the hand mount."""
    model = ET.parse(folder / MODEL)
    links = {node.get("name"): node for node in model.iter("link")}
    specs = {}
    for node in model.iter("joint"):
        name = node.get("name")
        parent = node.find("parent").get("link")
        child = node.find("child").get("link")
        frame = origin(node.find("origin"))
        if child == "panda_link8":
            flange = (parent, frame)
            continue
        if parent == "panda_link8":
            parent, frame = flange[0], flange[1] @ frame
        limit = node.find("limit")
        bounds = (
            tuple(float(limit.get(k)) for k in ("lower", "upper", "effort", "velocity"))
            if limit is not None
            else None
        )
        axis = node.find("axis")
        direction = (
            np.fromstring(axis.get("xyz"), sep=" ") if axis is not None else np.zeros(3)
        )
        specs[child] = (name, parent, frame, direction, bounds)
    if [v[0] for v in specs.values() if v[4]] != JOINTS:
        raise ValueError("Expected stock Franka Panda joint order and limits")
    return links, specs


def transforms(specs, index, q):
    pose = {"panda_link0": matrix(BASE[index], rot(2, np.pi * index))}
    targets = dict(zip(JOINTS, q, strict=True))
    for child, (name, parent, frame, axis, bounds) in specs.items():
        pose[child] = pose[parent] @ frame
        if bounds is None:
            continue
        value = targets[name]
        if not bounds[0] <= value <= bounds[1]:
            raise ValueError(f"Out of bounds: {name}={value}")
        if name.startswith("panda_finger"):
            delta = matrix(axis * value, np.eye(3))
        else:
            delta = matrix(np.zeros(3), rot(2, value))
        pose[child] = pose[child] @ delta
    return pose


def appearance(stage, name, rgb, roughness=0.36, metal=0.0):
    from pxr import Gf, Sdf, UsdShade

    path = "/World/Looks/" + name
    mat = UsdShade.Material.Get(stage, path)
    if not mat:
        mat = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*map(float, rgb))
        )
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def bind(prim, material):
    from pxr import UsdShade

    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


@lru_cache(maxsize=10)
def visuals(file):
    """Resolve per-corner normals and node frames in the bundled COLLADA files."""
    root = ET.parse(file).getroot()
    for node in root.iter():
        node.tag = node.tag.rsplit("}", 1)[-1]
    if (
        root.findtext("asset/up_axis") != "Z_UP"
        or float(root.find("asset/unit").get("meter")) != 1
    ):
        raise ValueError(f"Unsupported mesh units or axes in {file.name}")
    ids = {n.get("id"): n for n in root.iter() if n.get("id")}
    chunks = []
    for node in root.findall(".//visual_scene/node"):
        item = node.find("instance_geometry")
        mesh = ids[item.get("url")[1:]].find("mesh")
        frame = np.fromstring(node.findtext("matrix"), sep=" ").reshape(4, 4)
        tri = mesh.find("triangles")
        indices = np.fromstring(tri.findtext("p"), sep=" ", dtype=np.int32).reshape(
            -1, 2
        )
        values = {}
        for inp in tri.findall("input"):
            data = ids[inp.get("source")[1:]]
            if data.tag == "vertices":
                data = ids[data.find("input").get("source")[1:]]
            coords = np.fromstring(data.findtext("float_array"), sep=" ").reshape(-1, 3)
            values[inp.get("semantic")] = (
                coords @ frame[:3, :3].T,
                indices[:, int(inp.get("offset"))],
            )
        points, faces = values["VERTEX"]
        normals, corners = values["NORMAL"]
        mat = ids[item.find(".//instance_material").get("target")[1:]]
        rgb = ids[mat.find("instance_effect").get("url")[1:]].findtext(
            ".//diffuse/color"
        )
        color = np.fromstring(rgb, sep=" ")[:3]
        chunks.append((points + frame[:3, 3], faces, normals[corners], color))
    if not chunks:
        raise ValueError(f"No triangles in {file.name}")
    return chunks


def _mesh(stage, path, xyz, indices):
    from pxr import UsdGeom, Vt

    item = UsdGeom.Mesh.Define(stage, path)
    item.CreatePointsAttr(
        Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(xyz, dtype=np.float32))
    )
    item.CreateFaceVertexIndicesAttr(
        Vt.IntArray.FromNumpy(np.ascontiguousarray(indices, dtype=np.int32))
    )
    item.CreateFaceVertexCountsAttr(
        Vt.IntArray.FromNumpy(np.full(len(indices) // 3, 3, dtype=np.int32))
    )
    item.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    return item


def _link_meshes(folder, stage, path, key, pad, index):
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade, PhysxSchema, Vt

    finger = key.endswith("finger")
    stem = "finger" if finger else key.removeprefix("panda_")
    sign = -1 if key == "panda_rightfinger" else 1
    flip = np.array([sign, sign, 1])
    chunks = visuals(folder / f"meshes/visual/{stem}.dae")
    for i, (xyz, faces, normals, color) in enumerate(chunks):
        mesh = _mesh(stage, f"{path}/Shell{i}", xyz * flip, faces)
        mesh.CreateNormalsAttr(
            Vt.Vec3fArray.FromNumpy(
                np.ascontiguousarray(normals * flip, dtype=np.float32)
            )
        )
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        if color.max() - color.min() > 0.25:
            material = appearance(
                stage,
                "Enamel" + str(index),
                [(0.014, 0.39, 0.37), (0.88, 0.29, 0.055)][index],
            )
        elif color.mean() < 0.49:
            material = appearance(stage, "Graphite", (0.022, 0.032, 0.049), 0.4, 0.24)
        else:
            material = appearance(stage, "Porcelain", (0.79, 0.835, 0.86), 0.24, 0.14)
        bind(mesh.GetPrim(), material)
    if finger:
        # The gripping patch of the stock finger ends at local z=53.9 mm.
        # Use a flat parallel pad instead of a convex hull across the taper.
        shape = UsdGeom.Cube.Define(stage, path + "/Grip")
        shape.CreateSizeAttr(1.0)
        shape.AddTranslateOp().Set(Gf.Vec3d(0, sign * 0.008, 0.0445))
        shape.AddScaleOp().Set(Gf.Vec3f(0.020, 0.016, 0.018))
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(
            pad.material, UsdShade.Tokens.weakerThanDescendants, "physics"
        )
    else:
        triangles = np.fromfile(
            folder / f"meshes/collision/{stem}.stl",
            dtype=[("points", "<f4", (4, 3)), ("tag", "<u2")],
            offset=84,
        )["points"][:, 1:].reshape(-1, 3)
        xyz, ids = np.unique(triangles, axis=0, return_inverse=True)
        shape = _mesh(stage, path + "/Collider", xyz, ids.ravel())
        UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr(
            "convexHull"
        )
    shape.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    collision = PhysxSchema.PhysxCollisionAPI.Apply(shape.GetPrim())
    collision.CreateContactOffsetAttr(0.0007)
    collision.CreateRestOffsetAttr(0.0)


def arm(folder, stage, root, index, targets, pad):
    from pxr import Gf, UsdGeom, UsdPhysics, PhysxSchema
    from isaacsim.core.prims import SingleArticulation

    def quat(rotation):
        return Gf.Quatf(*map(float, quaternion(rotation)))

    links, specs = joints(folder)
    poses = transforms(specs, index, targets)
    UsdGeom.Xform.Define(stage, root)
    for name, pose in poses.items():
        path = root + "/" + name
        link = UsdGeom.Xform.Define(stage, path)
        link.AddTranslateOp().Set(Gf.Vec3d(*map(float, pose[:3, 3])))
        link.AddOrientOp().Set(quat(pose[:3, :3]))
        prim = link.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)
        mass = UsdPhysics.MassAPI.Apply(prim)
        inertia = links[name].find("inertial")
        mass.CreateMassAttr(float(inertia.find("mass").get("value")))
        mass.CreateDiagonalInertiaAttr(
            Gf.Vec3f(
                *[float(inertia.find("inertia").get(k)) for k in ("ixx", "iyy", "izz")]
            )
        )
        mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0))
        _link_meshes(folder, stage, path, name, pad, index)
    anchor = UsdPhysics.FixedJoint.Define(stage, root + "/base")
    anchor.CreateBody1Rel().SetTargets([root + "/panda_link0"])
    anchor.CreateLocalPos0Attr(Gf.Vec3f(*map(float, BASE[index])))
    anchor.CreateLocalRot0Attr(quat(poses["panda_link0"][:3, :3]))
    UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
    api = PhysxSchema.PhysxArticulationAPI.Apply(anchor.GetPrim())
    api.CreateEnabledSelfCollisionsAttr(False)
    api.CreateSolverPositionIterationCountAttr(32)
    api.CreateSolverVelocityIterationCountAttr(8)
    for child, (name, parent, frame, axis, limit) in specs.items():
        angular = name.startswith("panda_joint")
        cls = (
            UsdPhysics.FixedJoint
            if not limit
            else (UsdPhysics.RevoluteJoint if angular else UsdPhysics.PrismaticJoint)
        )
        joint = cls.Define(stage, root + "/" + name)
        joint.CreateBody0Rel().SetTargets([root + "/" + parent])
        joint.CreateBody1Rel().SetTargets([root + "/" + child])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float, frame[:3, 3])))
        flip = rot(0, np.pi) if axis[1] < 0 else np.eye(3)
        joint.CreateLocalRot0Attr(quat(frame[:3, :3] @ flip))
        joint.CreateLocalRot1Attr(quat(flip))
        if not limit:
            continue
        j = JOINTS.index(name)
        scale = 180 / np.pi if angular else 1
        joint.CreateAxisAttr("Z" if angular else "Y")
        joint.CreateLowerLimitAttr(float(limit[0] * scale))
        joint.CreateUpperLimitAttr(float(limit[1] * scale))
        drive = UsdPhysics.DriveAPI.Apply(
            joint.GetPrim(), "angular" if angular else "linear"
        )
        drive.CreateTypeAttr("force")
        kp, kd = (
            ((13000.0, 430.0) if j < 4 else (3200.0, 94.0))
            if angular
            else (1450.0, 12.0)
        )
        drive.CreateStiffnessAttr(float(kp / scale))
        drive.CreateDampingAttr(float(kd / scale))
        drive.CreateMaxForceAttr(limit[2])
        drive.CreateTargetPositionAttr(float(targets[j] * scale))
        PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim()).CreateMaxJointVelocityAttr(
            float(limit[3] * scale)
        )
    return SingleArticulation(prim_path=root, name=root.split("/")[-1])
