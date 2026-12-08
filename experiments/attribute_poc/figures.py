"""Small research figures from the public Marble exports.

Writes PNGs under site/assets/marble-demo/. The source splat, collider, and
panorama files stay in data/ and are not copied. Run from the repo root:

    PYTHONPATH=src python3 experiments/attribute_poc/figures.py
"""
import zlib
import struct
from pathlib import Path

import numpy as np

from wmt.export_surface import collider_depth, collider_path, read_collider
from wmt.raster import intrinsics, render, yaw_camera
from wmt.spz_io import read_spz
from wmt.splat_attribute import classify_scene
from wmt.world_example import DATA, WORLDS, _scaled, _subset

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "site" / "assets" / "marble-demo"
WIDTH, HEIGHT, FOV = 320, 240, 65.0
SPLATS = 500000


def write_png(path, rgb):
    image = np.ascontiguousarray(rgb, dtype=np.uint8)
    height, width, _channels = image.shape
    raw = b"".join(b"\x00" + image[y].tobytes() for y in range(height))

    def chunk(tag, payload):
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def _rgb(image):
    return (np.clip(image, 0, 1) * 255).astype(np.uint8)


def _ramp(values, mask, lo, hi):
    span = max(hi - lo, 1e-6)
    tone = np.clip((values - lo) / span, 0, 1)
    red = 0.15 + 0.85 * tone
    green = 0.25 + 0.55 * tone
    blue = 0.85 - 0.70 * tone
    rgb = np.stack([red, green, blue], axis=-1)
    rgb = np.where(mask[..., None], rgb, 0.93)
    return (rgb * 255).astype(np.uint8)


def _depth_rgb(depth, mask):
    finite = depth[mask]
    if finite.size < 10:
        return np.full((depth.shape[0], depth.shape[1], 3), 237, np.uint8)
    lo, hi = np.percentile(finite, [5, 95])
    return _ramp(depth, mask, float(lo), float(hi))


def _gap_rgb(visual, collision, alpha):
    visual = np.nan_to_num(visual, nan=0.0, posinf=0.0, neginf=0.0)
    collision = np.nan_to_num(collision, nan=0.0, posinf=0.0, neginf=0.0)
    both = (alpha > 0.3) & (visual > 0.05) & (collision > 0.05) & (visual < 80) & (collision < 80)
    gap = np.abs(collision - visual)
    return _ramp(gap, both, 0.0, 1.0)


def _masked(scene, mask):
    count = len(scene["centers"])
    return {
        key: (value[mask] if isinstance(value, np.ndarray) and len(value) == count else value)
        for key, value in scene.items()
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rotation, translation = yaw_camera(0)
    k = intrinsics(WIDTH, HEIGHT, FOV)
    for name, label in WORLDS:
        spz = DATA / f"{name}_500k.spz"
        glb = collider_path(name)
        if not spz.is_file() or not glb.is_file():
            print("skip", name)
            continue
        scene = _subset(read_spz(spz), n=SPLATS)
        view = render(scene, rotation, translation, k, WIDTH, HEIGHT)
        positions, faces, _mass, _friction = read_collider(glb)
        collision = collider_depth(positions, faces, rotation, translation, k, WIDTH, HEIGHT)
        collision_full = collider_depth(positions, faces, rotation, translation, k, WIDTH, HEIGHT, max_triangles=None)
        scaled = render(_scaled(scene), rotation, translation, k, WIDTH, HEIGHT)
        slug = name.replace("_", "-")
        write_png(OUT / f"{slug}-picture.png", _rgb(view["image"]))
        write_png(OUT / f"{slug}-collider.png", _depth_rgb(collision, np.isfinite(collision)))
        write_png(OUT / f"{slug}-gap.png", _gap_rgb(view["depth_median"], collision, view["alpha"]))
        write_png(OUT / f"{slug}-gap-scaled.png", _gap_rgb(scaled["depth_median"], collision, scaled["alpha"]))
        on_contact, tested, _fractions = classify_scene(
            scene, collision_full, rotation, translation, k, WIDTH, HEIGHT, view["illum"],
        )
        blank = np.full_like(view["image"], 0.93)
        contact_image = render(_masked(scene, on_contact), rotation, translation, k, WIDTH, HEIGHT)["image"] if on_contact.any() else blank
        off_image = render(_masked(scene, tested & ~on_contact), rotation, translation, k, WIDTH, HEIGHT)["image"] if (tested & ~on_contact).any() else blank
        write_png(OUT / f"{slug}-on-contact.png", _rgb(contact_image))
        write_png(OUT / f"{slug}-off-contact.png", _rgb(off_image))
        print(label, "->", slug)


if __name__ == "__main__":
    main()
