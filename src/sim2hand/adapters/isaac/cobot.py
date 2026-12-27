"""Private-scene compatibility for the native Cobot front-14 trajectory, Kit 5.1."""

from __future__ import annotations
import csv
import time

import h5py
import numpy as np

from ...contracts import front16
from ...geometry import rotation, quaternion, angle_deg
from ...inspect import require
from ...session import Stamp
from ...shard import Shards
from . import pose
from .vision import CameraGroup

JOINTS = [f"{prefix}_joint{k}" for prefix in ("fl", "fr") for k in range(1, 9)]
MOUNTS = {"cam_high": None, "cam_left_wrist": "fl_link6", "cam_right_wrist": "fr_link6"}
TOLERANCE = np.array([0.005, 0.005, 0.001, 0.5])


def transform(parent, local):
    r = rotation(parent[3:])
    return np.r_[parent[:3] + r @ local[:3, 3], quaternion(r @ local[:3, :3])]


class NativeHost:
    def __init__(self, app, job, event):
        import omni.physx
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
        from isaacsim.core.utils.stage import open_stage
        from pxr import Usd, UsdGeom, UsdPhysics
        from .assets import verify

        path, info = verify(job["assets"], job["source"], mdl=job["mdl"])
        event("dependencies", verified=len(info["files"]))
        require(open_stage(str(path)), "Could not open the pinned stage")
        deadline = time.monotonic() + 90
        for _ in range(60):
            app.update()
        while omni.usd.get_context().get_stage_loading_status()[2]:
            if time.monotonic() > deadline:
                raise TimeoutError("Scene still loading after 90 s")
            app.update()
        stage = self.stage = omni.usd.get_context().get_stage()
        require(
            UsdGeom.GetStageUpAxis(stage) == "Z"
            and abs(UsdGeom.GetStageMetersPerUnit(stage) - 1) < 1e-7,
            "Expected metre Z-up stage",
        )
        # The USD shipped by Kit 5.1 exposes Pcp errors only on individual prim indices.
        if hasattr(stage, "GetCompositionErrors"):
            self.warnings = [str(e) for e in stage.GetCompositionErrors()]
        else:
            self.warnings = [
                str(e)
                for p in stage.TraverseAll()
                for e in p.GetPrimIndex().localErrors
            ]
        require(
            all(
                "</visuals/inertial_link>" in e
                and "Unresolved reference prim path" in e
                for e in self.warnings
            ),
            "Unresolved USD composition: " + " | ".join(self.warnings[:3]),
        )
        entities = info["entities"]
        robot = entities["robot"]
        # Resolve visual instances only in this worker's transient session layer.
        # Do not modify physics prims, source layers, or the cached asset bundle.
        self.robot_path = robot
        visuals = [
            p
            for p in stage.Traverse()
            if p.GetPath().HasPrefix(robot)
            and p.GetName() == "visuals"
            and p.IsInstance()
        ]
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            for visual in visuals:
                visual.SetInstanceable(False)
        self.meshes = [
            p
            for p in stage.Traverse()
            if "/visuals/" in str(p.GetPath())
            and p.IsA(UsdGeom.Mesh)
            and str(p.GetPath()).startswith(robot + "/")
        ]
        for link in (
            "fl_link6",
            "fl_link7",
            "fl_link8",
            "fr_link6",
            "fr_link7",
            "fr_link8",
        ):
            require(
                any(
                    ("/" + link + "/") in str(p.GetPath())
                    and UsdGeom.Imageable(p).ComputeVisibility() != "invisible"
                    for p in self.meshes
                ),
                f"No visible mesh for {link}",
            )
        event("visuals", instances=len(visuals), meshes=len(self.meshes))
        for name in ("fl_link6", "fl_link7"):
            mesh = next(
                p for p in self.meshes if ("/" + name + "/") in str(p.GetPath())
            )
            bbox = (
                UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
                .ComputeWorldBound(mesh)
                .ComputeAlignedRange()
            )
            event(
                "mesh",
                path=str(mesh.GetPath()),
                points=len(UsdGeom.Mesh(mesh).GetPointsAttr().Get()),
                purpose=str(UsdGeom.Imageable(mesh).ComputePurpose()),
                bounds=str(bbox),
            )
        bodies = [
            str(p.GetPath())
            for p in stage.Traverse()
            if p.HasAPI(UsdPhysics.RigidBodyAPI)
        ]
        external = [p for p in bodies if not (p == robot or p.startswith(robot + "/"))]
        require(
            external == [entities["object"]],
            f"Unregistered or missing dynamic object: {external}",
        )
        self.camera_name = job["specs"][0]["id"]
        self.camera_path = entities["cameras"][self.camera_name]
        self.parent_name = MOUNTS[self.camera_name]
        anchor = robot + ("/" + self.parent_name if self.parent_name else "")
        camera = stage.GetPrimAtPath(self.camera_path)
        parent = stage.GetPrimAtPath(anchor)
        require(
            parent.IsValid() and camera.IsValid() and camera.IsA(UsdGeom.Camera),
            "Missing camera or mount",
        )
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())

        def matrix(prim):
            return np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float).T

        self.local = np.linalg.inv(matrix(parent)) @ matrix(camera)
        # Copy only the calibrated lens into a standalone camera outside the articulation.
        # The per-frame mount still follows the recorded link in world coordinates.
        self.product_camera = "/World/S2H_" + self.camera_name
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            new_camera = UsdGeom.Camera.Define(stage, self.product_camera).GetPrim()
            for attr in camera.GetAttributes():
                if attr.GetName() in (
                    "focalLength",
                    "clippingRange",
                    "horizontalAperture",
                    "verticalAperture",
                    "horizontalApertureOffset",
                    "verticalApertureOffset",
                    "projection",
                    "focusDistance",
                    "fStop",
                ):
                    new_camera.GetAttribute(attr.GetName()).Set(attr.Get())
        self.world = World(stage_units_in_meters=1.0)
        context = self.world.get_physics_context()
        context.enable_fabric(False)
        context.set_physx_update_transformations_settings(
            update_to_usd=True, update_velocities_to_usd=False
        )
        self.physx = omni.physx.get_physx_interface()
        self.arm = self.world.scene.add(
            SingleArticulation(prim_path=robot, name="s2h_native")
        )
        self.body = self.world.scene.add(
            SingleRigidPrim(prim_path=entities["object"], name="s2h_object")
        )
        self.world.reset()
        self.world.step(render=False)
        dofs = list(self.arm.dof_names)
        require(
            set(JOINTS) <= set(dofs),
            "Missing Cobot front joints: " + str(set(JOINTS) - set(dofs)),
        )
        self.indices = np.array([dofs.index(name) for name in JOINTS], dtype=np.int32)
        self.other = [i for i, name in enumerate(dofs) if name not in JOINTS]
        self.other_names = [dofs[i] for i in self.other]
        self.fixed = self.arm.get_joint_positions()[self.other].copy()
        if self.parent_name:
            self.link = self.arm._articulation_view.get_link_index(self.parent_name)
        event(
            "scene",
            rigid_bodies=len(bodies),
            unrecorded=self.other_names,
            composition_warnings=self.warnings,
        )

    def restore(self, record):
        root = record["root"]
        self.arm.set_world_pose(position=root[:3], orientation=root[3:])
        self.arm.set_joint_positions(
            record["q"].astype(np.float32), joint_indices=self.indices
        )
        self.arm.set_joint_velocities(
            np.zeros(16, dtype=np.float32), joint_indices=self.indices
        )
        obj = record["objects"][0]
        self.body.set_world_pose(position=obj[:3], orientation=obj[3:])
        self.world.physics_sim_view.update_articulations_kinematic()
        self.physx.update_transformations(True, True, False, False)
        record["mounts"] = self.measure_mounts()

    def visual_delta(self):
        from pxr import UsdGeom

        cache = UsdGeom.XformCache()
        links = self.arm._articulation_view
        raw = np.asarray(links._physics_view.get_link_transforms())[0]
        errors = {}
        for name in (
            "fl_link6",
            "fl_link7",
            "fl_link8",
            "fr_link6",
            "fr_link7",
            "fr_link8",
        ):
            prim = self.stage.GetPrimAtPath(self.robot_path + "/" + name)
            data = np.asarray(cache.GetLocalToWorldTransform(prim)).T
            ref = raw[links.get_link_index(name)]
            errors[name] = [
                float(np.linalg.norm(data[:3, 3] - ref[:3])),
                angle_deg(quaternion(data[:3, :3]), ref[[6, 3, 4, 5]]),
            ]
        return errors

    def show_robot(self, visible):
        from pxr import Usd, UsdGeom

        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            imageable = UsdGeom.Imageable(self.stage.GetPrimAtPath(self.robot_path))
            imageable.GetVisibilityAttr().Set(
                UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible
            )

    def measure_mounts(self):
        if not self.parent_name:
            return pose(self.arm)[None, :]
        raw = np.asarray(
            self.arm._articulation_view._physics_view.get_link_transforms()
        )[0, self.link]
        return np.array([raw[[0, 1, 2, 6, 3, 4, 5]]], dtype=float)

    def snapshot(self):
        q = self.arm.get_joint_positions()
        require(
            np.allclose(q[self.other], self.fixed, atol=0.00001, rtol=0),
            "Unrecorded joint changed during frozen reconstruction",
        )
        return dict(
            q=q[self.indices], root=pose(self.arm), objects=pose(self.body)[None, :]
        )

    def stamp(self):
        tick = int(self.world.current_time_step_index)
        return Stamp(tick, float(self.world.current_time), tick)


class NativeCamera(CameraGroup):
    tolerances = TOLERANCE

    def add(self, specs):
        from isaacsim.sensors.camera import Camera

        require(len(specs) == 1, "Run a single native camera in each worker")
        self.specs.extend(specs)
        name = specs[0]["id"]
        c = Camera(
            prim_path=self.host.product_camera,
            name="s2h_" + name,
            resolution=(320, 240),
            annotator_device="cpu",
        )
        c.initialize(attach_rgb_annotator=True)
        self.devices[name] = c
        self.products[c.get_render_product_path()] = name
        self.frames[name] = 0

    def place(self, state):
        camera = self.devices[self.host.camera_name]
        target = transform(state["mounts"][0], self.host.local)
        camera.set_world_pose(
            position=target[:3], orientation=target[3:], camera_axes="usd"
        )
        p, q = camera.get_world_pose(camera_axes="usd")
        require(
            np.linalg.norm(p - target[:3]) <= 0.0002
            and angle_deg(q, target[3:]) <= 0.05,
            "Native camera mount readback differs",
        )
        return {self.host.camera_name: np.r_[p, q]}

    @staticmethod
    def compare(state, readback):
        d = np.abs(state["q"] - readback["q"]).reshape(2, 8)
        expected = np.vstack([state["root"], state["objects"], state["mounts"]])
        actual = np.vstack([readback["root"], readback["objects"], readback["mounts"]])
        return np.array(
            [
                d[:, :6].max(),
                d[:, 6:].max(),
                np.linalg.norm(expected[:, :3] - actual[:, :3], axis=1).max(),
                max(angle_deg(x[3:], y[3:]) for x, y in zip(expected, actual)),
            ]
        )


def _frame(f, k):
    obs = f["observations"]
    require(obs["object_valid"][k] == 1, f"Missing object pose at row {k}")
    return dict(
        q=front16(obs["qpos"][k]),
        root=obs["robot_root_pose"][k],
        objects=obs["object_pose"][k][None, :],
    )


def _probe_visibility(host, group, state, event):
    """Measure the effect of the robot on the actual pixels at a frozen pose."""

    def frame():
        return group.read(state, warmup=True)[host.camera_name]["rgb"].astype(np.int16)

    first = host.stamp()
    try:
        host.show_robot(False)
        for _ in range(4):
            hidden = frame()
        noise = np.abs(hidden - frame())
    finally:
        host.show_robot(True)
    for _ in range(5):
        visible = frame()
    change = np.abs(visible - hidden)
    stats = dict(
        mean=float(change.mean()),
        background_noise=float(noise.mean()),
        changed_pixels=int((change.max(axis=-1) > 30).sum()),
        noise_pixels=int((noise.max(axis=-1) > 30).sum()),
    )
    event("visibility_test", **stats)
    require(host.stamp() == first, "Visibility test advanced physics")
    return stats


def presence(host, group, state, event):
    # RTX may still be admitting meshes after an async stage load. Keep this bounded.
    for _ in range(3):
        stats = _probe_visibility(host, group, state, event)
        if (
            stats["changed_pixels"] > stats["noise_pixels"] + 120
            and stats["mean"] > stats["background_noise"] + 0.18
        ):
            return stats
    raise ValueError(f"No robot visibility evidence in {host.camera_name}: {stats}")


def restore_native(app, job, event, root):
    from pxr import UsdRender

    host = NativeHost(app, job, event)
    name = host.camera_name
    group = NativeCamera(host, job["specs"])
    try:
        app.reset_render_settings()
        with h5py.File(job["source"], "r") as f, Shards(job, job["specs"]) as shards:
            state = _frame(f, 0)
            host.restore(state)
            event("warmup", camera=name)
            for _ in range(5):
                group.read(state, warmup=True)
            middle = _frame(f, len(f["action"]) // 2)
            host.restore(middle)
            visibility = presence(host, group, middle, event)
            host.restore(state)
            for _ in range(5):
                group.read(state, warmup=True)
            intrinsic = group.devices[name].get_intrinsics_matrix(device="cpu")
            require(
                np.isfinite(intrinsic).all()
                and intrinsic[0, 0] > 0
                and intrinsic[1, 1] > 0,
                "Invalid calibration",
            )
            start = time.perf_counter()
            n = len(f["action"])
            for k in range(n):
                if k % 20 == 0:
                    event("render", sample=k, total=n)
                try:
                    state = _frame(f, k)
                    host.restore(state)
                    begin = host.stamp()
                    # The native RTX renderer has temporal history. Read repeated, verified
                    # frozen frames for this legacy profile only, then commit the last one.
                    started = time.perf_counter()
                    observations = 0
                    for _ in range(job["readbacks"]):
                        result = group.read(state)
                        observations += result[name]["attempts"]
                    require(
                        host.stamp() == begin,
                        "Frozen legacy accumulation moved physics",
                    )
                    result[name]["attempts"] = observations
                    result[name]["elapsed"] = time.perf_counter() - started
                    if k in (0, n // 2, n - 1):
                        event("visual_probe", sample=k, errors=host.visual_delta())
                        from pxr import UsdGeom, Usd

                        mesh = next(
                            p for p in host.meshes if "/fl_link6/" in str(p.GetPath())
                        )
                        event(
                            "pose_probe",
                            sample=k,
                            pose=result[name]["pose"].tolist(),
                            bounds=str(
                                UsdGeom.BBoxCache(
                                    Usd.TimeCode.Default(), ["default", "render"]
                                )
                                .ComputeWorldBound(mesh)
                                .ComputeAlignedRange()
                            ),
                            visibility=str(UsdGeom.Imageable(mesh).ComputeVisibility()),
                            cube=state["objects"].tolist(),
                            root=state["root"].tolist(),
                        )
                    result[name]["mount"] = state["mounts"][0]
                    result[name]["front16"] = host.snapshot()["q"]
                    shards.append(k, 0, int(f["physics_steps"][k]), result)
                except Exception as exc:
                    raise RuntimeError(f"{name} source row {k}: {exc}") from exc
            event("flush")
            return dict(
                samples=n,
                render_s=time.perf_counter() - start,
                camera=name,
                intrinsics=np.asarray(intrinsic).tolist(),
                mount_from_camera=host.local.tolist(),
                parent=host.parent_name or "robot_root",
                unrecorded_dofs=host.other_names,
                initial_dofs=host.fixed.tolist(),
                warnings=host.warnings,
                visibility_probe=visibility,
                training_products=list(group.products),
                usd_products=[
                    str(p.GetPath())
                    for p in host.stage.Traverse()
                    if p.IsA(UsdRender.Product)
                ],
            )
    finally:
        group.close()


def phase_probe(app, job, event, root):
    """Independent frozen pose vs. archived RGB, then a physics-only command pulse."""
    from ...inspect import decode
    from isaacsim.core.utils.types import ArticulationAction

    host = NativeHost(app, job, event)
    cam = host.camera_name
    group = NativeCamera(host, job["specs"])
    stats = []
    try:
        app.reset_render_settings()
        with (
            h5py.File(job["source"]) as src,
            h5py.File(job["rendered"]) as g,
            h5py.File(job["original"]) as ref,
        ):
            for key in (
                "observations/qpos",
                "action",
                "physics_steps",
                "observations/object_pose",
            ):
                require(
                    np.array_equal(src[key][:], ref[key][:]), "Legacy pair mismatch"
                )
            n = len(src["action"])
            ds = g["streams/" + cam + "/jpeg"]
            old = ref["observations/images/" + cam]
            require(n == len(ds) == len(old), "Length mismatch")
            initial = _frame(src, 0)
            host.restore(initial)
            for _ in range(5):
                group.read(initial, warmup=True)
            warm = _frame(src, n // 2)
            host.restore(warm)
            presence(host, group, warm, event)
            # Select rows by ground-truth state displacements, never by the observed pixels.
            q = src["observations/qpos"][:]
            speed = np.linalg.norm(np.diff(q, axis=0), axis=1)
            ids = np.argsort(-np.minimum(speed[1:], speed[:-1]))[: min(18, n - 2)] + 1
            for i in map(int, ids):
                state = _frame(src, i)
                host.restore(state)
                initial = host.stamp()
                for _ in range(6):
                    held = group.read(state)[cam]["rgb"].astype(np.int16)
                require(
                    host.stamp() == initial, "Physics advanced during control readback"
                )

                def errors(dataset):
                    return [
                        float(
                            np.mean(
                                abs(
                                    held
                                    - decode(dataset[j], (320, 240)).astype(np.int16)
                                )
                            )
                        )
                        for j in range(i - 1, i + 2)
                    ]

                stats.append(dict(row=i, generated=errors(ds), historical=errors(old)))
    finally:
        group.close()
    evidence = {}
    for version in ("generated", "historical"):
        values = np.array([x[version] for x in stats])
        evidence[version] = dict(
            median_mae=np.median(values, axis=0).tolist(),
            nearest_counts=np.bincount(np.argmin(values, axis=1), minlength=3).tolist(),
        )
    event("held", summary=evidence)
    if cam != "cam_high":
        return dict(camera=cam, summary=evidence, held=stats)
    # A separate simulated experiment, no motion of a physical device.
    with h5py.File(job["source"]) as src:
        base = _frame(src, 0)
    host.restore(base)
    u = base["q"].astype(np.float32)
    ticks = []
    rows = []

    def step(dt):
        ticks.append([time.perf_counter_ns(), float(dt)])

    host.world.add_physics_callback("s2h_pulse_count", callback_fn=step)
    event("pulse")
    try:
        for i in range(32):
            before = host.stamp()
            k = len(ticks)
            q0 = host.arm.get_joint_positions()[host.indices[0]]
            target = u.copy()
            if 12 <= i < 16:
                target[0] += 0.07
            submitted = time.perf_counter_ns()
            host.arm.apply_action(
                ArticulationAction(joint_positions=target, joint_indices=host.indices)
            )
            ch = float(host.arm.get_joint_positions()[host.indices[0]])
            app.update()
            measured = time.perf_counter_ns()
            after = host.stamp()
            rows.append(
                dict(
                    loop=i,
                    call_ns=submitted,
                    read_ns=measured,
                    before_tick=before.physics_step,
                    after_tick=after.physics_step,
                    callbacks=len(ticks) - k,
                    before_time=before.sim_time,
                    after_time=after.sim_time,
                    target=float(target[0]),
                    pre=float(q0),
                    at_submit=ch,
                    post=float(host.arm.get_joint_positions()[host.indices[0]]),
                )
            )
    finally:
        host.world.remove_physics_callback("s2h_pulse_count")
    with (root / "pulse.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(
        camera=cam,
        summary=evidence,
        held=stats,
        updates=rows,
        physics_callbacks=ticks,
        limitation="Current Kit configuration and isolated simulation only. Previous controller state and substeps are unavailable.",
    )
    return result
