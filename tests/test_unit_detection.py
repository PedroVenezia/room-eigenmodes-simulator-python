"""Tests for unit-mismatch detection in geometry import.

SketchUp lets a model be authored in any unit (m, mm, cm, in, ft), but
this app's physics assumes metres. An undetected mismatch (most
commonly: a model authored in millimetres) silently produces
eigenfrequencies that are off by orders of magnitude, which previously
surfaced to users as a confusing "0 modes calculated" with no
explanation.
"""
from roommodes.geometry import suggest_unit_scale


def test_plausible_room_size_is_not_flagged():
    # A ~4 x 5 x 2.5 m room: a normal size, already in metres.
    bounds = (0.0, 4.0, 0.0, 5.0, 0.0, 2.5)
    factor, warning = suggest_unit_scale(bounds)
    assert factor == 1.0
    assert warning is None


def test_millimetre_model_is_detected_and_corrected():
    # Same room, but authored in millimetres (as commonly happens with
    # SketchUp exports where the model's unit setting doesn't match
    # what this app assumes).
    bounds = (0.0, 4000.0, 0.0, 5000.0, 0.0, 2500.0)
    factor, warning = suggest_unit_scale(bounds)
    assert factor == 0.001
    assert warning is not None
    assert "milímetros" in warning.lower() or "milimetros" in warning.lower()


def test_implausible_size_with_no_matching_unit_still_warns():
    # A huge model that doesn't correspond to any common unit mistake.
    bounds = (0.0, 500000.0, 0.0, 500000.0, 0.0, 500000.0)
    factor, warning = suggest_unit_scale(bounds)
    assert factor == 1.0  # no safe guess, left unscaled
    assert warning is not None
