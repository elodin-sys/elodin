"""GPU/Elodin-free startup matrix for the merged Package B + E options."""

import pytest
from controls import GuidanceMode
from race_options import race_options_from_env


@pytest.mark.parametrize(
    ("guidance", "course", "camera"),
    [
        ("scripted", "none", "0"),
        ("scripted", "single", "1"),
        ("manual", "none", "0"),
        ("manual", "single", "1"),
        ("truth", "single", "0"),
        ("truth", "single", "1"),
        ("truth", "c1_straight", "0"),
        ("truth", "c1_straight", "1"),
        ("scripted", "c1_straight", "0"),
        ("manual", "c1_straight", "0"),
    ],
)
def test_camera_is_independent_of_command_source_and_course(
    guidance: str, course: str, camera: str
) -> None:
    options = race_options_from_env(
        {"RACE_GUIDANCE": guidance, "RACE_COURSE": course, "RACE_CAMERA": camera}
    )
    assert options.guidance is GuidanceMode(guidance)
    assert options.course.name == course
    assert options.camera_enabled is (camera == "1")
    assert not options.shadow


def test_default_startup_is_scripted_camera_off_without_course() -> None:
    options = race_options_from_env({})
    assert options.guidance is GuidanceMode.SCRIPTED
    assert options.course.name == "none"
    assert not options.camera_enabled
    assert options.record_dir is None
    assert not options.shadow


@pytest.mark.parametrize("camera", ("0", "1"))
def test_truth_without_single_course_fails_with_or_without_camera(camera: str) -> None:
    with pytest.raises(ValueError, match="truth.*requires RACE_COURSE='single'"):
        race_options_from_env({"RACE_GUIDANCE": "truth", "RACE_CAMERA": camera})


def test_vision_single_with_camera_is_accepted() -> None:
    options = race_options_from_env(
        {"RACE_GUIDANCE": "vision", "RACE_COURSE": "single", "RACE_CAMERA": "1"}
    )
    assert options.guidance is GuidanceMode.VISION
    assert options.course.name == "single"
    assert options.camera_enabled
    assert not options.shadow


def test_shadow_observes_only_a_truth_camera_course() -> None:
    options = race_options_from_env(
        {
            "RACE_GUIDANCE": "truth",
            "RACE_COURSE": "single",
            "RACE_CAMERA": "1",
            "RACE_SHADOW": "1",
        }
    )
    assert options.shadow
    disabled = race_options_from_env(
        {
            "RACE_GUIDANCE": "truth",
            "RACE_COURSE": "single",
            "RACE_CAMERA": "1",
            "RACE_SHADOW": "0",
        }
    )
    assert not disabled.shadow
    rejected = [
        {"RACE_GUIDANCE": "truth", "RACE_COURSE": "single", "RACE_CAMERA": "0", "RACE_SHADOW": "1"},
        {
            "RACE_GUIDANCE": "scripted",
            "RACE_COURSE": "single",
            "RACE_CAMERA": "1",
            "RACE_SHADOW": "1",
        },
        {
            "RACE_GUIDANCE": "manual",
            "RACE_COURSE": "single",
            "RACE_CAMERA": "1",
            "RACE_SHADOW": "1",
        },
        {
            "RACE_GUIDANCE": "vision",
            "RACE_COURSE": "single",
            "RACE_CAMERA": "1",
            "RACE_SHADOW": "1",
        },
        {"RACE_SHADOW": "yes"},
    ]
    for env in rejected:
        with pytest.raises(ValueError, match="RACE_SHADOW"):
            race_options_from_env(env)


@pytest.mark.parametrize(
    ("env", "error"),
    [
        (
            {"RACE_GUIDANCE": "vision", "RACE_COURSE": "single", "RACE_CAMERA": "0"},
            "requires RACE_CAMERA=1",
        ),
        (
            {"RACE_GUIDANCE": "vision", "RACE_COURSE": "none", "RACE_CAMERA": "1"},
            "requires RACE_COURSE='single'",
        ),
        (
            {"RACE_GUIDANCE": "vision", "RACE_COURSE": "c1_straight", "RACE_CAMERA": "1"},
            "requires RACE_COURSE='single'",
        ),
        ({"RACE_GUIDANCE": "unknown"}, "unknown RACE_GUIDANCE"),
        ({"RACE_COURSE": "unknown"}, "unknown RACE_COURSE"),
        ({"RACE_CAMERA": "yes"}, "RACE_CAMERA must be '0' or '1'"),
    ],
)
def test_unimplemented_or_unknown_values_fail_at_startup(env: dict[str, str], error: str) -> None:
    with pytest.raises(ValueError, match=error):
        race_options_from_env(env)
