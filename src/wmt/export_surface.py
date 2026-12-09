"""Physical attributes of a public Marble example export.

Each export is a Gaussian splat, a collider mesh, and sometimes a panorama,
kept in data/marble_examples/ (also fetched by scripts/fetch_data.py). The
picture is a camera measurement. The collider is the surface contact would
use. No render is written. Lengths are in the export's own coordinates:
these files do not carry metric_scale_factor, mass, or friction.
"""
import json
import pathlib
import struct

import numpy as np

from .raster import intrinsics, render, yaw_camera
from .spz_io import read_spz
from .world_example import DATA, SCALE, WORLDS, _change, _scaled, _subset

WIDTH, HEIGHT, FOV = 80, 60, 65.0
MAX_TRIANGLES = 40000


def collider_path(name):
    return DATA / f"{name}_collider.glb"


def pano_path(name):
    return DATA / f"{name}_pano.png"


def exports_available():
    return any(collider_path(name).is_file() and (DATA / f"{name}_500k.spz").is_file() for name, _ in WORLDS)


def read_collider(path):
    """Positions and triangle indices from a GLB. No material, mass, or friction is present."""
    data = pathlib.Path(path).read_bytes()
    offset = 12
    chunks = []
    while offset + 8 <= len(data):
        length, _kind = struct.unpack_from("<II", data, offset)
        offset += 8
        chunks.append(data[offset:offset + length])
        offset += length
    document = json.loads(chunks[0])
    blob = chunks[1]
    views, accessors = document["bufferViews"], document["accessors"]
    primitive = document["meshes"][0]["primitives"][0]
    index_id = primitive["indices"]
    position_id = primitive["attributes"]["POSITION"]

    def array(index, dtype, width):
        item = accessors[index]
        view = views[item["bufferView"]]
        start = view.get("byteOffset", 0)
        count = item["count"] * width
        values = np.frombuffer(blob, dtype=dtype, count=count, offset=start).copy()
        return values.reshape(item["count"], width) if width > 1 else values

    faces = array(index_id, np.uint32, 1).reshape(-1, 3)
    positions = array(position_id, np.float32, 3)
    text = json.dumps(document).lower()
    return positions, faces, ("mass" in text), ("friction" in text)


def _camera_points(points, rotation, translation):
    return points @ rotation.T + translation


def collider_depth(positions, faces, rotation, translation, intrinsics_k, width, height, max_triangles=MAX_TRIANGLES):
    """Nearest collider depth on the image. Triangles behind the camera are dropped.

    max_triangles caps the mesh for a fast depth. None uses every triangle.
    """
    fx, fy, cx, cy = intrinsics_k
    camera = _camera_points(positions, rotation, translation)
    forward = camera[:, 2]
    pixels_u = fx * camera[:, 0] / np.maximum(forward, 1e-4) + cx
    pixels_v = fy * camera[:, 1] / np.maximum(forward, 1e-4) + cy
    if max_triangles is not None and len(faces) > max_triangles:
        choice = np.random.default_rng(0).choice(len(faces), size=max_triangles, replace=False)
        faces = faces[choice]
    tri_u = pixels_u[faces]
    tri_v = pixels_v[faces]
    tri_z = forward[faces]
    facing = np.all(tri_z > 0.05, axis=1)
    tri_u, tri_v, tri_z = tri_u[facing], tri_v[facing], tri_z[facing]
    depth = np.full((height, width), np.inf, np.float32)
    cell = 20
    for top in range(0, height, cell):
        for left in range(0, width, cell):
            bottom, right = min(top + cell, height), min(left + cell, width)
            overlaps = (
                (tri_u.max(1) >= left) & (tri_u.min(1) < right)
                & (tri_v.max(1) >= top) & (tri_v.min(1) < bottom)
            )
            if not np.any(overlaps):
                continue
            us, vs, zs = tri_u[overlaps], tri_v[overlaps], tri_z[overlaps]
            grid_y, grid_x = np.mgrid[top:bottom, left:right]
            px = grid_x.ravel().astype(np.float32) + 0.5
            py = grid_y.ravel().astype(np.float32) + 0.5
            nearest = np.full(px.size, np.inf, np.float32)
            for start in range(0, len(us), 600):
                uu, vv, zz = us[start:start + 600], vs[start:start + 600], zs[start:start + 600]
                x0, x1, x2 = uu[:, 0:1], uu[:, 1:2], uu[:, 2:3]
                y0, y1, y2 = vv[:, 0:1], vv[:, 1:2], vv[:, 2:3]
                denominator = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
                usable = np.abs(denominator) > 1e-6
                denominator = np.where(usable, denominator, 1.0)
                w0 = ((y1 - y2) * (px[None, :] - x2) + (x2 - x1) * (py[None, :] - y2)) / denominator
                w1 = ((y2 - y0) * (px[None, :] - x2) + (x0 - x2) * (py[None, :] - y2)) / denominator
                w2 = 1.0 - w0 - w1
                inside = usable & (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
                inverse = np.where(inside, w0 / zz[:, 0:1] + w1 / zz[:, 1:2] + w2 / zz[:, 2:3], 0.0)
                sampled = np.full(inverse.shape, np.inf, np.float32)
                np.divide(1.0, inverse, out=sampled, where=inside & (inverse > 1e-8))
                nearest = np.minimum(nearest, np.min(sampled, axis=0))
            depth[top:bottom, left:right] = nearest.reshape(bottom - top, right - left)
    return depth


def _gap(view, collision):
    visual = view["depth_median"]
    both = (
        (view["alpha"] > 0.3) & np.isfinite(collision) & np.isfinite(visual)
        & (visual > 0.05) & (visual < 80) & (collision > 0.05) & (collision < 80)
    )
    if int(both.sum()) < 20:
        return {"pixels": int(both.sum()), "visual_depth": None, "collision_depth": None, "gap": None}
    delta = collision[both] - visual[both]
    return {
        "pixels": int(both.sum()),
        "visual_depth": float(np.median(visual[both])),
        "collision_depth": float(np.median(collision[both])),
        "gap": float(np.median(np.abs(delta))),
    }


def _contact_fractions(positions, faces, rotation, translation, intrinsics_k, width, height):
    fx, fy, cx, cy = intrinsics_k
    corners = positions[faces]
    areas = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    areas = np.where(np.isfinite(areas), areas, 0.0)
    centroids = corners.mean(1)
    camera = _camera_points(centroids, rotation, translation)
    forward = camera[:, 2]
    pixels_u = fx * camera[:, 0] / np.maximum(forward, 1e-4) + cx
    pixels_v = fy * camera[:, 1] / np.maximum(forward, 1e-4) + cy
    total = float(areas.sum()) + 1e-12
    in_photo = (forward > 0.05) & (pixels_u >= 0) & (pixels_u < width) & (pixels_v >= 0) & (pixels_v < height)
    behind = forward <= 0.05
    return {
        "contact_seen_by_one_photo": float(areas[in_photo].sum() / total),
        "contact_behind_the_camera": float(areas[behind].sum() / total),
    }


def measure_export(name, label, n=12000):
    """One public export: depths the picture and the collider determine, and the scale they do not."""
    positions, faces, has_mass, has_friction = read_collider(collider_path(name))
    scene = _subset(read_spz(DATA / f"{name}_500k.spz"), n=n)
    rotation, translation = yaw_camera(0)
    k = intrinsics(WIDTH, HEIGHT, FOV)
    origin = render(scene, rotation, translation, k, WIDTH, HEIGHT)
    collision = collider_depth(positions, faces, rotation, translation, k, WIDTH, HEIGHT)
    paired = _gap(origin, collision)
    scaled = render(_scaled(scene), rotation, translation, k, WIDTH, HEIGHT)
    scaled_pair = _gap(scaled, collision)
    side_rotation, side_translation = yaw_camera(90)
    side = render(scene, side_rotation, side_translation, k, WIDTH, HEIGHT)
    side_scaled = render(_scaled(scene), side_rotation, side_translation, k, WIDTH, HEIGHT)
    fractions = _contact_fractions(positions, faces, rotation, translation, k, WIDTH, HEIGHT)
    return {
        "world": name,
        "label": label,
        "source": "World Labs public Marble example export",
        "units": "export coordinates; metric_scale_factor is not in the file",
        "splats_used": int(len(scene["centers"])),
        "triangles": int(len(faces)),
        "has_panorama": pano_path(name).is_file(),
        "mass_in_export": bool(has_mass),
        "friction_in_export": bool(has_friction),
        "pixels_with_both_surfaces": paired["pixels"],
        "visual_depth": paired["visual_depth"],
        "collision_depth": paired["collision_depth"],
        "appearance_to_contact_gap": paired["gap"],
        "picture_change_when_scaled": _change(origin["image"], scaled["image"]),
        "gap_when_appearance_scaled": scaled_pair["gap"],
        "scale_change_from_another_angle_at_the_same_point": _change(side["image"], side_scaled["image"]),
        **fractions,
    }


def measure_exports(n=12000):
    rows = []
    for name, label in WORLDS:
        if collider_path(name).is_file() and (DATA / f"{name}_500k.spz").is_file():
            rows.append(measure_export(name, label, n=n))
    return rows
