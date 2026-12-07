"""Which experiment determines mass, and which determines friction.

This is the survey-design question from seismic inversion: one measurement
can leave a trade-off, and a second measurement of a different kind can
remove it. The forward model is rigid-body contact, not a wave equation.
"""
import numpy as np

G = 9.81


def weight(mass, friction):
    return mass * G


def slide(mass, friction, speed=2.0):
    """Distance travelled on a level floor after an initial push, then released."""
    return speed ** 2 / (2.0 * friction * G)


def push(mass, friction, force=10.0):
    """Acceleration while a known force is applied, with kinetic friction."""
    return force / mass - friction * G


def _row(fn, mass, friction, eps=1e-6):
    dm = (fn(mass + eps, friction) - fn(mass - eps, friction)) / (2 * eps)
    df = (fn(mass, friction + eps) - fn(mass, friction - eps)) / (2 * eps)
    return np.array([dm, df], dtype=float)


def survey(mass=2.0, friction=0.4):
    """Jacobian rows of three experiments, and how many parameters each leaves free."""
    rows = {
        "weight": _row(weight, mass, friction),
        "slide": _row(lambda m, f: slide(m, f), mass, friction),
        "push": _row(lambda m, f: push(m, f), mass, friction),
    }

    def free_count(names):
        matrix = np.vstack([rows[name] for name in names])
        singular = np.linalg.svd(matrix, compute_uv=False)
        return int(np.sum(singular > 1e-8 * singular.max())), matrix

    report = {}
    for name, row in rows.items():
        rank, _ = free_count([name])
        report[name] = {"mass": abs(row[0]), "friction": abs(row[1]), "rank": rank, "free": 2 - rank}
    rank, stacked = free_count(["weight", "slide"])
    report["weight_and_slide"] = {"rank": rank, "free": 2 - rank, "off_diagonal": abs(stacked[0] @ stacked[1])}
    return report


def push_family(mass=2.0, friction=0.4, force=10.0, held_out_force=20.0):
    """Every (mass, friction) pair that matches one push, and what a second push does.

    One force leaves a curve, not a point. A second force crosses that curve once.
    The true mass is one of the samples, so the curve passes through the truth.
    """
    observed = push(mass, friction, force)
    mass_hat = force / observed
    masses = np.linspace(mass * 0.5, mass_hat, 7)
    masses[np.argmin(np.abs(masses - mass))] = mass
    friction_on_curve = (force / masses - observed) / G
    held = [push(float(m), float(mu), held_out_force) for m, mu in zip(masses, friction_on_curve)]
    return {
        "force": force,
        "held_out_force": held_out_force,
        "mass": [float(m) for m in masses],
        "friction": [float(mu) for mu in friction_on_curve],
        "held_out_acceleration": held,
        "true_mass": mass,
        "true_friction": friction,
        "true_held_out": push(mass, friction, held_out_force),
    }


def wrong_friction_model(mass=2.0, friction=0.4, force=10.0, held_out_force=20.0):
    """Fit a frictionless push to one force. The fit is exact and the mass is wrong.

    A second force, and the slide distance, are not used in the fit. They show
    the discrepancy. Fitting the same two forces with friction included recovers
    both parameters.
    """
    observed = push(mass, friction, force)
    mass_hat = force / observed  # the frictionless explanation of that one number
    residual = force / mass_hat - observed
    held_out_true = push(mass, friction, held_out_force)
    held_out_predicted = held_out_force / mass_hat
    a1 = push(mass, friction, force)
    a2 = push(mass, friction, held_out_force)
    mass_recovered = (held_out_force - force) / (a2 - a1)
    friction_recovered = (force / mass_recovered - a1) / G
    return {
        "residual": residual,
        "mass_hat": mass_hat,
        "mass_error": abs(mass_hat - mass) / mass,
        "held_out_error": abs(held_out_predicted - held_out_true) / abs(held_out_true),
        "mass_recovered": mass_recovered,
        "friction_recovered": friction_recovered,
    }
