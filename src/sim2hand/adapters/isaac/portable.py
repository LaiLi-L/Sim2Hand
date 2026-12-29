"""Opt-in, factory-free reconstruction of rigid Isaac scenes in a fresh worker."""

from __future__ import annotations

import time

import numpy as np

from ...geometry import angle_deg
from ...inspect import require
from . import IsaacAdapter, as_numpy, pose
from .bundle import PROFILE, freeze, verified_files, verify_references, has_kit_clock
from .rigid import compare_rigid


def _view(robot):
    """Kit 5.1 exposes link paths and current world transforms on the tensor view."""
    view = getattr(getattr(robot, "_articulation_view", None), "_physics_view", None)
    require(
        view is not None and len(view.prim_paths) == 1,
        "Pass initialized SingleArticulation instances after world.reset()",
    )
    return view


def _actor(key, robot):
    view = _view(robot)
    meta = view.shared_metatype
    names = list(robot.dof_names)
    types = [str(value).split(".")[-1] for value in meta.dof_types]
    require(
        len(names)
        and len(names) == len(types)
        and set(types) <= {"Rotation", "Translation"},
        f"Unsupported joint type on {key}: {types}",
    )
    return dict(
        id=key,
        path=str(view.prim_paths[0]),
        joints=names,
        units=["rad" if slot == "Rotation" else "m" for slot in types],
        links=list(meta.link_names),
        link_paths=list(view.link_paths[0]),
    )


def _rigid_paths(stage):
    from pxr import UsdGeom, UsdPhysics, UsdRender

    require(
        UsdGeom.GetStageUpAxis(stage) == "Z"
        and abs(UsdGeom.GetStageMetersPerUnit(stage) - 1.0) < 1e-7,
        "Portable capture requires a metre, Z-up stage",
    )
    paths = set()
    clock = has_kit_clock(stage)
    for p in stage.Traverse():
        path = str(p.GetPath())
        if path.startswith(("/Render/", "/OmniverseKit_")) or (
            clock and path in ("/Orchestrator", "/Orchestrator/OgnReadFabricTime")
        ):
            continue
        tags = " ".join([p.GetTypeName(), *p.GetAppliedSchemas()]).lower()
        require(
            not any(
                word in tags
                for word in (
                    "deformable",
                    "particle",
                    "cloth",
                    "fluid",
                    "skeleton",
                    "omni graph",
                    "omnigraph",
                    "scriptingapi",
                )
            )
            and not p.IsA(UsdRender.Product),
            f"Unsupported dynamic or rendering prim {path}. Supply a custom restorer.",
        )
        if (
            p.HasAPI(UsdPhysics.RigidBodyAPI)
            and UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get()
        ):
            paths.add(path)
    return paths


class _ObservedBody:
    """Access an existing PhysX body without adding it to the host scene."""

    def __init__(self, world, path):
        self.prim_path = path
        self.view = world.physics_sim_view.create_rigid_body_view(path)
        require(self.view.count == 1, "Cannot resolve rigid body " + path)

    def get_world_pose(self):
        p = as_numpy(self.view.get_transforms())[0]
        return p[:3], p[[6, 3, 4, 5]]

    def set_world_pose(self, position, orientation):
        """Only used by explicit replay. PhysX expects xyzw, recordings use wxyz."""
        transform = np.empty((1, 7), dtype=np.float32)
        transform[0, :3] = position
        transform[0, 3:] = np.asarray(orientation)[[1, 2, 3, 0]]
        self.view.set_transforms(transform, np.zeros(1, dtype=np.int32))


def _observed_bodies(world, paths):
    names = {}
    for path in sorted(paths):
        key = path.rsplit("/", 1)[-1]
        if key in names:
            key = path.lstrip("/")
        require(key not in names, "Provide an explicit object registry")
        names[key] = _ObservedBody(world, path)
    return names


def _mounts(actors, aliases):
    # Record all rigid links so another camera can be mounted after capture.
    registry = {}
    for item in actors:
        for link, path in zip(item["links"], item["link_paths"], strict=True):
            key = link if len(actors) == 1 else item["id"] + "/" + link
            require(key not in registry, "Ambiguous link name " + key)
            registry[key] = path
    for name, key in (aliases or {}).items():
        require(key in registry and name not in registry, "Invalid mount alias " + name)
        registry[name] = registry.pop(key)
    require("world" not in registry, "Alias the robot link named world")
    return registry


def _joint_edges(stage, links):
    """Keep only actual USD joint bindings. Link order does not imply connectivity."""
    from pxr import UsdPhysics

    indices = {path: i for i, path in enumerate(links.values())}
    edges = set()
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            a = joint.GetBody0Rel().GetForwardedTargets()
            b = joint.GetBody1Rel().GetForwardedTargets()
            if len(a) == len(b) == 1 and str(a[0]) in indices and str(b[0]) in indices:
                edge = tuple(sorted((indices[str(a[0])], indices[str(b[0])])))
                if edge[0] != edge[1]:
                    edges.add(edge)
    return [list(e) for e in sorted(edges)]


class PortableScene(IsaacAdapter):
    """Read initialized articulations and all moving bodies. Never step or reset the host."""

    def __init__(
        self,
        world,
        robot,
        objects,
        camera_specs,
        *,
        control_hz=None,
        task="",
        controller="host",
        action_names=None,
        units=None,
        mounts=None,
        asset_roots=(),
        clock="control",
        visuals=None,
        diagnostic=False,
    ):
        import omni.usd
        from pxr import UsdGeom
        from ...render import validate_spec
        from ...config import Config

        robots = dict(robot) if isinstance(robot, dict) else {"robot": robot}
        require(
            robots and all(isinstance(n, str) and n and "/" not in n for n in robots),
            "Use one initialized robot or a nonempty {id: robot} mapping",
        )
        self.robots = list(robots.values())
        actors = [_actor(k, v) for k, v in robots.items()]
        self.stage = omni.usd.get_context().get_stage()
        self.asset_roots = tuple(asset_roots)
        self.link_paths = [p for a in actors for p in a["link_paths"]]
        all_paths = _rigid_paths(self.stage)
        require(
            len(set(self.link_paths)) == len(self.link_paths)
            and set(self.link_paths) <= all_paths,
            "Repeated robot or missing rigid links: "
            + str(sorted(set(self.link_paths) - all_paths)),
        )
        remaining = all_paths - set(self.link_paths)
        if objects is None:
            objects = _observed_bodies(world, remaining)
        require(
            isinstance(objects, dict),
            "Pass all dynamic bodies by name, or None to discover them",
        )
        paths = {k: str(body.prim_path) for k, body in objects.items()}
        require(
            set(paths.values()) == remaining and len(paths) == len(remaining),
            "Rigid body coverage mismatch. Missing: "
            + str(sorted(remaining - set(paths.values())))
            + ". Extra: "
            + str(sorted(set(paths.values()) - remaining))
            + ". Pass objects=None to discover all.",
        )
        # A host may animate a visual-only prop by writing its transform each tick.
        # Only accept independently movable prim roots, never an articulation subtree.
        visuals = {} if visuals is None else visuals
        require(
            isinstance(visuals, dict) and not (visuals.keys() & objects.keys()),
            "Give every visual object a unique name",
        )
        self.visuals = list(visuals)
        for key, obj in visuals.items():
            path = str(obj.prim_path)
            prim = self.stage.GetPrimAtPath(path)
            require(
                prim
                and UsdGeom.Xformable(prim)
                and not prim.IsInstanceProxy()
                and not path.startswith(("/Render/", "/OmniverseKit_"))
                and not any(
                    other == path
                    or other.startswith(path + "/")
                    or path.startswith(other + "/")
                    for other in all_paths | set(paths.values())
                ),
                "Expected an independent visual prim: " + path,
            )
            paths[key] = path
        require(
            type(diagnostic) is bool and (not diagnostic or "Calibration" in visuals),
            "A diagnostic run requires a visual marker named Calibration",
        )
        objects = {**objects, **visuals}
        super().__init__(
            world,
            self.robots[0],
            objects,
            camera_specs,
            control_hz=control_hz,
            profile=PROFILE,
            task=task,
            controller=controller,
            clock=clock,
        )
        names = [
            (a["id"] + "/" if len(actors) > 1 else "") + n
            for a in actors
            for n in a["joints"]
        ]
        detected = [u for a in actors for u in a["units"]]
        require(
            units is None or list(units) == detected,
            "Joint units disagree with PhysX: " + str(detected),
        )
        self.angular = np.asarray(detected) == "rad"
        links = _mounts(actors, mounts)
        from .cameras import from_prim

        self.cameras[:] = [
            from_prim(self.stage, c, links, paths) if "prim" in c else c
            for c in self.cameras
        ]
        self.mount_names = list(links)
        self.indices = [self.link_paths.index(p) for p in links.values()]
        self.desc.update(
            actors=actors,
            joints=names,
            units=detected,
            action_names=names if action_names is None else list(action_names),
            mounts=self.mount_names,
            mount_paths=links,
            body_paths=paths,
            diagnostic=diagnostic,
            visuals=self.visuals,
            version=_kit_version(),
            stride=self.stride,
            mount_aliases=dict(mounts or {}),
            joint_edges=_joint_edges(self.stage, links),
        )
        self.desc["capabilities"].update(restore=True, render=True, action_replay=False)
        require(1 <= len(self.cameras) <= 16, "Supply 1 to 16 logical cameras")
        Config().resolve(self.cameras)
        for spec in self.cameras:
            validate_spec(spec, self.desc)

    def _check_bodies(self):
        bodies = {
            v for k, v in self.desc["body_paths"].items() if k not in self.visuals
        }
        require(
            _rigid_paths(self.stage) == set(self.link_paths) | bodies,
            "Rigid bodies changed after registration. Rebuild the adapter.",
        )

    def prepare_capture(self, output):
        self._check_bodies()
        self.desc["asset"] = freeze(self.stage, output, self.asset_roots)

    def rebase_clock(self):
        """World.reset replaces the PhysX views that the host does not own."""
        self._check_bodies()
        require(
            self.dt == float(self.world.get_physics_dt())
            and all(
                _actor(actor["id"], robot) == actor
                for actor, robot in zip(self.desc["actors"], self.robots, strict=True)
            ),
            "The timestep or articulation changed at reset. Start a new recording.",
        )
        for key, body in self.objects.items():
            if isinstance(body, _ObservedBody):
                self.objects[key] = _ObservedBody(self.world, body.prim_path)
        super().rebase_clock()

    def q(self):
        return np.concatenate([as_numpy(r.get_joint_positions()) for r in self.robots])

    def measure_mounts(self):
        raw = np.concatenate(
            [as_numpy(_view(r).get_link_transforms())[0] for r in self.robots]
        )
        return raw[self.indices][:, [0, 1, 2, 6, 3, 4, 5]].astype(float)

    def snapshot(self):
        state = dict(
            q=self.q(), root=pose(self.robots[0]), mounts=self.measure_mounts()
        )
        if len(self.robots) > 1:
            state["other_roots"] = np.stack([pose(r) for r in self.robots[1:]])
        if self.objects:
            state["objects"] = np.stack([pose(obj) for obj in self.objects.values()])
        return state

    def restore(self, state):
        import omni.physx

        lo = 0
        for robot, base in zip(
            self.robots, [state["root"], *state.get("other_roots", [])], strict=True
        ):
            current = pose(robot)
            if (
                np.linalg.norm(current[:3] - base[:3]) > 1e-6
                or angle_deg(current[3:], base[3:]) > 0.001
            ):
                robot.set_world_pose(position=base[:3], orientation=base[3:])
            hi = lo + len(robot.dof_names)
            q = state["q"][lo:hi].astype(np.float32)
            robot.set_joint_positions(q)
            robot.set_joint_velocities(np.zeros_like(q))
            lo = hi
        for entity, p in zip(
            self.objects.values(), state.get("objects", []), strict=True
        ):
            entity.set_world_pose(position=p[:3], orientation=p[3:])
        self.world.physics_sim_view.update_articulations_kinematic()
        omni.physx.get_physx_interface().update_transformations(
            True, True, False, False
        )

    def compare(self, state, actual):
        return compare_rigid(state, actual, self.angular)


def _kit_version():
    try:
        from isaacsim.core.version import get_version

        return str(get_version()[0])
    except (ImportError, IndexError):
        return "Isaac standalone"


def load_portable(app, source, scene):
    from pathlib import Path
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation, SingleRigidPrim, SingleXFormPrim
    from isaacsim.core.utils.stage import open_stage

    path = verified_files(Path(source) / "scene", scene["asset"])
    verify_references(path, scene["asset"])
    require(open_stage(str(path)), "Cannot open frozen USD stage")
    until = time.monotonic() + 90
    for _ in range(10):
        app.update()
    while omni.usd.get_context().get_stage_loading_status()[2]:
        if time.monotonic() >= until:
            raise TimeoutError("Frozen stage still loading after 90 s")
        app.update()
    dt = scene["physics_dt"]
    world = World(
        stage_units_in_meters=1.0, physics_dt=dt, rendering_dt=dt * scene["stride"]
    )
    robots = {
        item["id"]: world.scene.add(
            SingleArticulation(prim_path=item["path"], name=f"s2h_arm_{n}")
        )
        for n, item in enumerate(scene["actors"])
    }
    objects, visuals = {}, {}
    for n, k in enumerate(scene["objects"]):
        path = scene["body_paths"][k]
        if k in scene.get("visuals", ()):
            visuals[k] = world.scene.add(
                SingleXFormPrim(prim_path=path, name=f"s2h_visual_{n}")
            )
        else:
            objects[k] = world.scene.add(
                SingleRigidPrim(prim_path=path, name=f"s2h_body_{n}")
            )
    world.reset()
    host = PortableScene(
        world,
        robots,
        objects,
        scene["cameras"],
        control_hz=scene["clock"]["hz"],
        visuals=visuals,
        diagnostic=scene["diagnostic"],
        mounts=scene["mount_aliases"],
        task=scene["task"],
        controller=scene["controller"],
        action_names=scene["action_names"],
        clock=scene["clock"]["source"],
    )
    for key in (
        "actors",
        "joints",
        "units",
        "objects",
        "mount_paths",
        "mounts",
        "body_paths",
        "stride",
        "physics_dt",
        "frame",
        "clock",
    ):
        require(host.desc[key] == scene[key], f"Restored scene differs in {key}")
    host.desc["asset"] = scene["asset"]
    if "joint_edges" in scene:
        require(
            host.desc["joint_edges"] == scene["joint_edges"],
            "Restored joint connectivity changed",
        )
    return host
