import pytest

from right_reset_atomizer.segment import calibrate_boundary_strengths, segment_tokens


def test_segment_prefers_strong_boundary() -> None:
    spans = segment_tokens(
        token_count=12,
        strength=[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        min_tokens=3,
        max_tokens=8,
        target_tokens=6,
        segment_penalty=0.1,
        length_penalty=0.0,
    )
    assert [(span.start, span.end) for span in spans] == [(0, 6), (6, 12)]


def test_segment_returns_short_document_as_single_span() -> None:
    spans = segment_tokens(
        token_count=5,
        strength=[0.0, 0.0, 0.0, 0.0],
        min_tokens=10,
        max_tokens=10,
        target_tokens=10,
        segment_penalty=0.0,
        length_penalty=0.0,
    )
    assert [(span.start, span.end) for span in spans] == [(0, 5)]


def test_segment_enforces_minimum_length_on_final_span() -> None:
    strength = [0.0] * 11
    strength[-1] = 10.0
    spans = segment_tokens(
        token_count=12,
        strength=strength,
        min_tokens=3,
        max_tokens=8,
        target_tokens=6,
        segment_penalty=0.1,
        length_penalty=0.0,
    )
    assert all(span.token_count >= 3 for span in spans)
    assert all(span.token_count <= 8 for span in spans)
    assert spans[0].start == 0
    assert spans[-1].end == 12


def test_segment_never_selects_invalid_boundary() -> None:
    spans = segment_tokens(
        token_count=12,
        strength=[0.0, 0.0, 0.0, 0.0, 0.0, None, 1.0, 0.0, 0.0, 0.0, 0.0],
        min_tokens=3,
        max_tokens=8,
        target_tokens=6,
        segment_penalty=0.1,
        length_penalty=0.0,
    )
    assert all(span.end != 6 for span in spans[:-1])


def test_segment_rejects_infeasible_constraints() -> None:
    with pytest.raises(ValueError, match="no segmentation satisfies"):
        segment_tokens(
            token_count=11,
            strength=[0.0] * 10,
            min_tokens=6,
            max_tokens=10,
            target_tokens=8,
            segment_penalty=0.1,
            length_penalty=0.0,
        )


def test_percentile_calibration_preserves_invalids_and_averages_ties() -> None:
    values = calibrate_boundary_strengths([3.0, None, 1.0, 3.0, 2.0])
    assert values == [5.0 / 6.0, None, 0.0, 5.0 / 6.0, 1.0 / 3.0]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"min_tokens": 0}, "min_tokens"),
        ({"max_tokens": 2}, "max_tokens"),
        ({"target_tokens": 9}, "target_tokens"),
        ({"segment_penalty": -1.0}, "segment_penalty"),
        ({"length_penalty": -1.0}, "length_penalty"),
    ],
)
def test_segment_rejects_invalid_configuration(kwargs: dict[str, float], message: str) -> None:
    config = {
        "token_count": 8,
        "strength": [0.0] * 7,
        "min_tokens": 3,
        "max_tokens": 6,
        "target_tokens": 4,
        "segment_penalty": 0.1,
        "length_penalty": 0.1,
    }
    config.update(kwargs)
    with pytest.raises(ValueError, match=message):
        segment_tokens(**config)
