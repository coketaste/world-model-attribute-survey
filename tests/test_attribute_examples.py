from wmt.attribute_survey import push_family, survey, wrong_friction_model
from wmt.resolution import spike_test
from wmt.export_surface import exports_available, measure_exports
from wmt.splat_attribute import composite, measure_primitives
from wmt.world_example import available, measure_all


def test_one_photograph_leaves_scale_and_depth_size_free():
    modes = spike_test()
    assert modes["scale"] == 0.0
    assert modes["depth_and_size"] == 0.0
    assert modes["depth_alone"] > 1.0
    assert modes["size_alone"] > 1.0


def test_a_hidden_surface_is_free_and_a_visible_one_is_not():
    modes = spike_test()
    assert modes["hidden_surface"] == 0.0
    assert modes["visible_surface"] > 1.0


def test_a_second_camera_makes_scale_visible():
    assert spike_test()["second_camera"] > 0.1


def test_weight_sees_mass_and_slide_sees_friction():
    report = survey()
    assert report["weight"]["mass"] > 1.0
    assert report["weight"]["friction"] == 0.0
    assert report["weight"]["free"] == 1
    assert report["slide"]["friction"] > 1.0
    assert report["slide"]["mass"] == 0.0
    assert report["slide"]["free"] == 1


def test_one_push_leaves_a_tradeoff_and_two_experiments_do_not():
    report = survey()
    assert report["push"]["mass"] > 0.0
    assert report["push"]["friction"] > 0.0
    assert report["push"]["free"] == 1
    assert report["weight_and_slide"]["free"] == 0
    assert report["weight_and_slide"]["off_diagonal"] == 0.0


def test_a_perfect_fit_can_still_be_the_wrong_mass():
    fit = wrong_friction_model()
    assert fit["residual"] == 0.0
    assert fit["mass_error"] > 1.0
    assert fit["held_out_error"] > 0.2
    assert abs(fit["mass_recovered"] - 2.0) < 1e-6
    assert abs(fit["friction_recovered"] - 0.4) < 1e-6


def test_one_push_accepts_a_curve_and_a_second_push_cuts_it():
    family = push_family()
    true = min(range(len(family["mass"])), key=lambda i: abs(family["mass"][i] - 2.0))
    end = len(family["mass"]) - 1
    assert abs(family["friction"][true] - 0.4) < 1e-6
    assert family["friction"][end] < 1e-6
    spread = max(family["held_out_acceleration"]) - min(family["held_out_acceleration"])
    assert spread > 1.0
    assert abs(family["held_out_acceleration"][true] - family["true_held_out"]) < 1e-6


def test_public_example_worlds_leave_scale_free_at_the_camera():
    if not available():
        return
    rows = measure_all(n=8000)
    assert rows
    for row in rows:
        assert row["scale_about_camera"] < 1e-5
        assert row["behind_camera"] == 0.0
        assert row["behind_color"] == 0.0
        assert row["sideways_shift"] > 0.5
        assert row["offset_scale"] > 0.5
        assert row["near_depth"] > 0.15
        assert row["near_color"] > 0.15
        assert row["near_depth"] > 8.0 * max(row["near_depth_and_size"], 1e-6)


def test_marble_exports_yield_a_contact_depth_and_leave_scale_free():
    if not exports_available():
        return
    rows = measure_exports(n=8000)
    assert rows
    for row in rows:
        assert row["source"].startswith("World Labs")
        assert row["mass_in_export"] is False
        assert row["friction_in_export"] is False
        assert row["pixels_with_both_surfaces"] > 50
        assert row["appearance_to_contact_gap"] < 0.15
        assert row["picture_change_when_scaled"] < 1e-5
        assert row["gap_when_appearance_scaled"] > 5.0 * row["appearance_to_contact_gap"]
        assert row["scale_change_from_another_angle_at_the_same_point"] < 1e-5
        assert 0.0 < row["contact_seen_by_one_photo"] < 0.6


def test_color_weight_is_the_derivative_and_a_hidden_amplitude_is_not():
    image, weights = composite([0.2, 0.8], [0.5, 0.25])
    # I = 0.5*0.2 + (0.25*0.5)*0.8
    assert abs(image - 0.2) < 1e-12
    assert abs(weights[0] - 0.5) < 1e-12
    assert abs(weights[1] - 0.125) < 1e-12
    # One-pixel Gauss-Newton diagonal for each color is the squared weight.
    assert abs(weights[0] ** 2 - 0.25) < 1e-12
    # Alpha 0 inserts nothing. Color 0 with positive alpha still occludes.
    unchanged, _ = composite([0.2, 0.0, 0.8], [0.5, 0.0, 0.25])
    assert abs(unchanged - image) < 1e-12
    occluded, _ = composite([0.2, 0.0, 0.8], [0.5, 0.5, 0.25])
    assert occluded < image
    # A physical amplitude that is not in the blend has derivative zero.
    def rendered(amplitude):
        return composite([0.2, 0.8], [0.5, 0.25])[0] + 0.0 * amplitude
    assert abs(rendered(1.0) - rendered(0.0)) < 1e-12


def test_color_sensitivity_on_the_exports_mostly_meets_the_collider():
    if not exports_available():
        return
    rows = measure_primitives(n=20000)
    assert rows
    for row in rows:
        assert row["color_sensitivity_on_contact"] > 0.65
        assert row["color_sensitivity_with_a_collider_sample"] > 0.7
