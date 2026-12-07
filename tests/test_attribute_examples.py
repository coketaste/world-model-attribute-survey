from wmt.attribute_survey import survey, wrong_friction_model
from wmt.resolution import spike_test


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
