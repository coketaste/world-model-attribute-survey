"""Which directions a photograph leaves free.

A seismic survey reports this with a point-spread or spike test: change one
piece of the model and see whether the data move. Here the data are a
silhouette. A direction that leaves every angle unchanged is unresolved.
No wave equation is solved.
"""
import numpy as np


def silhouette(depth, size, u, focal=1.0):
    """1 where the object covers the pixel. Angular size is size/depth."""
    half = focal * (0.5 * size) / depth
    return ((u >= -half) & (u <= half)).astype(float)


def _norm(column):
    return float(np.linalg.norm(column))


def spike_test(n=801):
    """Sensitivities of one silhouette, plus a second camera with a baseline.

    Near-zero means the photograph does not determine that direction.
    """
    u = np.linspace(-2.0, 2.0, n)
    eps = 1e-4
    depth, size = 3.0, 0.6

    def ndiff(plus, minus):
        return _norm((plus - minus) / (2 * eps))

    scale = ndiff(
        silhouette(depth * np.exp(eps), size * np.exp(eps), u),
        silhouette(depth * np.exp(-eps), size * np.exp(-eps), u),
    )
    depth_size = ndiff(
        silhouette(depth * np.exp(eps), size * np.exp(eps), u),
        silhouette(depth * np.exp(-eps), size * np.exp(-eps), u),
    )
    # depth_size above is the joint direction. Separate columns show each is visible alone.
    depth_only = ndiff(silhouette(depth + eps, size, u), silhouette(depth - eps, size, u))
    size_only = ndiff(silhouette(depth, size + eps, u), silhouette(depth, size - eps, u))

    front = silhouette(depth, size, u)

    def hidden_at(delta):
        # Keep the farther box's angular size fixed, and inside the front silhouette.
        z = 4.0 + delta
        return np.maximum(front, silhouette(z, 0.4 * z / 4.0, u))

    hidden = ndiff(hidden_at(eps), hidden_at(-eps))
    # A wider background. Its edges stick out, so moving it changes the picture.
    visible = ndiff(
        np.maximum(front, silhouette(depth + 1.0 + eps, size * 3.0, u)),
        np.maximum(front, silhouette(depth + 1.0 - eps, size * 3.0, u)),
    )

    def shift(scale_factor):
        # Second camera, baseline 0.5, looking at a point on the first camera's axis.
        return -0.5 / (scale_factor * depth)

    baseline = abs(shift(np.exp(eps)) - shift(np.exp(-eps))) / (2 * eps)
    return {
        "scale": scale,
        "depth_and_size": depth_size,
        "depth_alone": depth_only,
        "size_alone": size_only,
        "hidden_surface": hidden,
        "visible_surface": visible,
        "second_camera": baseline,
    }
