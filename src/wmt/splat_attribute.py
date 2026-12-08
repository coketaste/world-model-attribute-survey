"""Which Gaussian primitives carry a contact surface, and which carry only color.

3D Gaussian splatting stores geometry and appearance on the same primitive.
Full-waveform inversion has used that primitive for a velocity amplitude, and
it adds finer primitives at zero amplitude so they do not change the current
model. Here the appearance amplitude is the color illumination already
computed by the rasterizer, sum of squared blending weights. A primitive
counts as contact when its depth is within 0.15 export units of the collider
at the pixel it paints. No render is written.
"""
import numpy as np

from .export_surface import collider_depth, collider_path, read_collider
from .raster import covariances, intrinsics, project, render, yaw_camera
from .spz_io import read_spz
from .world_example import DATA, WORLDS, _subset

WIDTH, HEIGHT, FOV = 160, 120, 65.0
CONTACT_TOLERANCE = 0.15


def composite(colors, alphas):
    """Front-to-back alpha blend. Returns the pixel and each primitive's weight.

    The weight is d(image)/d(color). A primitive with alpha 0 drops out of the
    product. A primitive with color 0 and positive alpha still blocks what is
    behind it.
    """
    image = 0.0
    transmittance = 1.0
    weights = []
    for color, alpha in zip(colors, alphas):
        weight = alpha * transmittance
        image += weight * color
        weights.append(weight)
        transmittance *= 1.0 - alpha
    return image, weights


def _fractions(illumination, tested, on_contact):
    tested_illum = float(illumination[tested].sum())
    total = float(illumination.sum()) + 1e-12
    on = float(illumination[on_contact].sum())
    return {
        "color_sensitivity_on_contact": on / (tested_illum + 1e-12),
        "color_sensitivity_off_contact": float(illumination[tested & ~on_contact].sum()) / (tested_illum + 1e-12),
        "color_sensitivity_with_a_collider_sample": tested_illum / total,
    }


def classify_scene(scene, collision, rotation, translation, k, width, height, illumination):
    projection = project(
        scene["centers"], covariances(scene["scales"], scene["quats"]), scene["opacity"],
        rotation, translation, k, width, height,
    )
    u = np.clip(np.rint(projection["u"]).astype(int), 0, width - 1)
    v = np.clip(np.rint(projection["v"]).astype(int), 0, height - 1)
    depth = projection["depth"]
    collider_at = collision[v, u]
    tested = projection["valid"] & (collider_at > 0.05) & (collider_at < 80)
    on_contact = tested & (np.abs(depth - collider_at) < CONTACT_TOLERANCE)
    return on_contact, tested, _fractions(illumination, tested, on_contact)


def measure_primitives(n=40000):
    rotation, translation = yaw_camera(0)
    k = intrinsics(WIDTH, HEIGHT, FOV)
    rows = []
    for name, label in WORLDS:
        spz = DATA / f"{name}_500k.spz"
        if not spz.is_file() or not collider_path(name).is_file():
            continue
        scene = _subset(read_spz(spz), n=n)
        view = render(scene, rotation, translation, k, WIDTH, HEIGHT)
        positions, faces, _mass, _friction = read_collider(collider_path(name))
        collision = collider_depth(positions, faces, rotation, translation, k, WIDTH, HEIGHT, max_triangles=None)
        _on, _tested, fractions = classify_scene(
            scene, collision, rotation, translation, k, WIDTH, HEIGHT, view["illum"],
        )
        rows.append({
            "world": name,
            "label": label,
            "source": "World Labs public Marble example export",
            "splats_used": int(len(scene["centers"])),
            "contact_tolerance": CONTACT_TOLERANCE,
            **{key: float(value) for key, value in fractions.items()},
        })
    return rows
