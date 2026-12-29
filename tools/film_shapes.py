"""Rendering helpers shared by the gallery films. Only edit the visual scene."""

from math import cos, pi, sin

import mujoco as mj
import numpy as np

INK = (0.055, 0.069, 0.092)
SLATE = (0.135, 0.174, 0.227)
STEEL = (0.31, 0.39, 0.49)
WHITE = (0.88, 0.92, 0.97)
ORANGE = (1.0, 0.365, 0.085)
BLUE = (0.135, 0.425, 0.96)
JADE = (0.12, 0.9, 0.69)
EYE = np.eye(3).ravel()


def tint(geom, color):
    # Scene geometry is rebuilt on every frame. Never edit the model or data.
    geom.matid = -1
    if hasattr(geom, "texid"):
        geom.texid = -1
    geom.rgba[:] = [*color, 1]
    geom.reflectance = 0
    geom.specular = 0.19
    geom.shininess = 0.34


def shape(scene, kind, xyz, size, color):
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(
        geom,
        kind,
        np.array(size, dtype=float),
        np.array(xyz, dtype=float),
        EYE,
        np.array([*color, 1], np.float32),
    )
    scene.ngeom += 1
    geom.specular = 0.12
    return geom


def line(scene, a, b, radius, color):
    kind = mj.mjtGeom.mjGEOM_CAPSULE
    geom = shape(scene, kind, a, [radius, 0, 0], color)
    mj.mjv_connector(
        geom, kind, radius, np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    )


def box(scene, xyz, span, color):
    shape(scene, mj.mjtGeom.mjGEOM_BOX, xyz, span, color)


def disk(scene, xyz, radius, height, color):
    shape(scene, mj.mjtGeom.mjGEOM_CYLINDER, xyz, [radius, height, 0], color)


def circle(scene, xyz, radius, width, color):
    for k in range(48):
        a, b = k * pi / 24, (k + 1) * pi / 24
        line(
            scene,
            xyz + [radius * cos(a), radius * sin(a), 0],
            xyz + [radius * cos(b), radius * sin(b), 0],
            width,
            color,
        )
