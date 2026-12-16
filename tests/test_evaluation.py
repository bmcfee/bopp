import mir_eval  # type: ignore[import-not-found,import-untyped]
import msgspec
import numpy as np
import pytest

import bopp
from bopp.core import create
from bopp.evaluation import (
    _extract_events,
    _extract_intervals,
    _extract_labels,
    _extract_note_pitches_in_hz,
    _spn_to_hz,
    evaluate,
)
from bopp.exceptions import BoppArgumentError, BoppValidationError
from bopp.models.v1.annotation import Annotation
from bopp.models.v1.extent.time import Time
from bopp.models.v1.metadata.human import HumanAnnotationMetadata
from bopp.models.v1.payload.tag import TagPayload
from bopp.models.v1.payload.tempo import TempoPayload


def test_evaluate_onset():
    ref_times = [1.0, 2.0, 3.0]
    est_times = [1.02, 2.01, 3.05]

    expected = mir_eval.onset.evaluate(
        np.asarray(ref_times, dtype=float),
        np.asarray(est_times, dtype=float),
    )

    ref = create(
        media_id="audio:1",
        payload_type="marker",
        extent_type="time",
        time=ref_times,
        description="onset",
    )
    est = create(
        media_id="audio:1",
        payload_type="marker",
        extent_type="time",
        time=est_times,
        description="onset",
    )

    actual = evaluate(ref, est)
    assert actual == expected
    assert actual["F-measure"] == 1.0


def test_evaluate_onset_from_time_interval():
    ref_times = [1.0, 2.0]
    ref_durs = [0.5, 0.5]
    est_times = [1.01, 2.01]

    expected = mir_eval.onset.evaluate(
        np.asarray(ref_times, dtype=float),
        np.asarray(est_times, dtype=float),
    )

    ref = create(
        media_id="audio:1",
        payload_type="marker",
        extent_type="time_interval",
        time=ref_times,
        duration=ref_durs,
        description="onset",
    )
    est = create(
        media_id="onset:1",
        payload_type="marker",
        extent_type="time",
        time=est_times,
        description="onset",
    )
    actual = evaluate(ref, est, task="onset")
    assert actual == expected
    assert actual["F-measure"] == 1.0


def test_evaluate_beat():
    # mir_eval.beat.evaluate trims the first 5 seconds by default (trim=True)
    ref_times = [5.0, 5.5, 6.0, 6.5, 7.0]
    est_times = [5.01, 5.49, 6.02, 6.51, 6.99]

    expected = mir_eval.beat.evaluate(
        np.asarray(ref_times, dtype=float),
        np.asarray(est_times, dtype=float),
    )

    ref = create(
        media_id="audio:1",
        payload_type="beat",
        extent_type="time",
        time=ref_times,
        value=[1, 2, 3, 4, 1],
    )
    est = create(
        media_id="audio:1",
        payload_type="beat",
        extent_type="time",
        time=est_times,
        value=[1, 2, 3, 4, 1],
    )

    actual = evaluate(ref, est)
    assert actual == expected
    assert actual["F-measure"] > 0.9


def test_evaluate_tempo():
    ref_tempi = [120.0, 60.0]
    est_tempi = [120.0, 60.0]
    ref_weight = 1.0

    expected = mir_eval.tempo.evaluate(
        np.asarray(ref_tempi, dtype=float),
        ref_weight,
        np.asarray(est_tempi, dtype=float),
    )

    metadata = HumanAnnotationMetadata(annotator_id="u1", tool="manual")
    ref = Annotation(
        media_id="audio:1",
        bopp_version="1.0",
        metadata=metadata,
        extent=msgspec.UNSET,
        payload=TempoPayload(value=ref_tempi),
    )
    est = Annotation(
        media_id="audio:1",
        bopp_version="1.0",
        metadata=metadata,
        extent=msgspec.UNSET,
        payload=TempoPayload(value=est_tempi),
    )
    bopp.ensure_annotation_id(ref)
    bopp.ensure_annotation_id(est)

    actual = evaluate(ref, est)
    assert actual == expected
    assert actual["P-score"] == 1.0


def test_evaluate_chord():
    ref_intervals = np.array([[0.0, 2.0], [2.0, 4.0]])
    ref_labels = ["C:maj", "G:maj"]
    est_intervals = np.array([[0.0, 2.0], [2.0, 4.0]])
    est_labels = ["C:maj", "G:maj"]

    expected = mir_eval.chord.evaluate(
        ref_intervals,
        ref_labels,
        est_intervals,
        est_labels,
    )

    ref = create(
        media_id="audio:1",
        payload_type="chord",
        extent_type="time_interval",
        time=[0.0, 2.0],
        duration=[2.0, 2.0],
        value=ref_labels,
        disjoint=True,
    )
    est = create(
        media_id="audio:1",
        payload_type="chord",
        extent_type="time_interval",
        time=[0.0, 2.0],
        duration=[2.0, 2.0],
        value=est_labels,
        disjoint=True,
    )

    actual = evaluate(ref, est)
    assert actual == expected
    assert actual["mirex"] == 1.0


def test_evaluate_chord_from_point_times():
    # Consecutive point events infer intervals: [0.0, 2.0] -> 'C:maj', [2.0, 4.0] -> 'G:maj'
    ref = create(
        media_id="audio:1",
        payload_type="chord",
        extent_type="time",
        time=[0.0, 2.0, 4.0],
        value=["C:maj", "G:maj", "C:maj"],
        disjoint=True,
    )
    est = create(
        media_id="audio:1",
        payload_type="chord",
        extent_type="time_interval",
        time=[0.0, 2.0],
        duration=[2.0, 2.0],
        value=["C:maj", "G:maj"],
        disjoint=True,
    )

    expected = mir_eval.chord.evaluate(
        np.array([[0.0, 2.0], [2.0, 4.0]]),
        ["C:maj", "G:maj"],
        np.array([[0.0, 2.0], [2.0, 4.0]]),
        ["C:maj", "G:maj"],
    )

    actual = evaluate(ref, est)
    assert actual == expected
    assert actual["mirex"] == 1.0


def test_evaluate_chord_unicode_accidentals():
    # Verify that chords with Unicode accidentals (♯, ♭, 𝄪, 𝄫, ♮) normalize correctly for mir_eval
    ref = create(
        media_id="audio:1",
        payload_type="chord",
        extent_type="time_interval",
        time=[0.0, 2.0, 4.0],
        duration=[2.0, 2.0, 2.0],
        value=["C♯:maj", "D♭:min", "F𝄪:7"],
        disjoint=True,
    )
    est = create(
        media_id="audio:1",
        payload_type="chord",
        extent_type="time_interval",
        time=[0.0, 2.0, 4.0],
        duration=[2.0, 2.0, 2.0],
        value=["C#:maj", "Db:min", "F##:7"],
        disjoint=True,
    )

    expected = mir_eval.chord.evaluate(
        np.array([[0.0, 2.0], [2.0, 4.0], [4.0, 6.0]]),
        ["C#:maj", "Db:min", "F##:7"],
        np.array([[0.0, 2.0], [2.0, 4.0], [4.0, 6.0]]),
        ["C#:maj", "Db:min", "F##:7"],
    )

    actual = evaluate(ref, est)
    assert actual == expected
    assert actual["mirex"] == 1.0


def test_evaluate_chord_validation_errors():
    valid_chord = create(
        media_id="audio:1",
        payload_type="chord",
        extent_type="time_interval",
        time=[0.0, 2.0],
        duration=[2.0, 2.0],
        value=["C:maj", "G:maj"],
        disjoint=True,
    )

    # 1. Non-chord payload
    bad_payload = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time_interval",
        time=[0.0, 2.0],
        duration=[2.0, 2.0],
        value=["C:maj", "G:maj"],
        disjoint=True,
    )
    with pytest.raises(BoppArgumentError, match="requires 'chord' payload"):
        evaluate(bad_payload, valid_chord, task="chord")

    # 2. Non-temporal extent
    bad_extent = create(
        media_id="txt:1",
        payload_type="chord",
        extent_type="text",
        offset=[0, 5],
        value=["C:maj", "G:maj"],
        disjoint=True,
    )
    with pytest.raises(BoppArgumentError, match="requires temporal extent"):
        evaluate(bad_extent, valid_chord, task="chord")

    # 3. disjoint=False
    non_disjoint = create(
        media_id="audio:1",
        payload_type="chord",
        extent_type="time_interval",
        time=[0.0, 2.0],
        duration=[2.0, 2.0],
        value=["C:maj", "G:maj"],
        disjoint=False,
    )
    with pytest.raises(BoppArgumentError, match="requires extent disjoint=True"):
        evaluate(non_disjoint, valid_chord, task="chord")
    with pytest.raises(BoppArgumentError, match="requires extent disjoint=True"):
        evaluate(valid_chord, non_disjoint, task="chord")

    # 4. Empty intervals
    empty_chord = create(
        media_id="audio:1",
        payload_type="chord",
        extent_type="time_interval",
        time=[],
        duration=[],
        value=[],
        disjoint=True,
    )
    with pytest.raises(BoppArgumentError, match="requires non-empty intervals"):
        evaluate(empty_chord, valid_chord, task="chord")


def test_evaluate_segment():
    ref_intervals = np.array([[0.0, 4.0], [4.0, 10.0]])
    ref_labels = ["verse", "chorus"]
    est_intervals = np.array([[0.0, 4.0], [4.0, 10.0]])
    est_labels = ["verse", "chorus"]

    expected = mir_eval.segment.evaluate(
        ref_intervals,
        ref_labels,
        est_intervals,
        est_labels,
    )

    ref = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time_interval",
        time=[0.0, 4.0],
        duration=[4.0, 6.0],
        value=ref_labels,
        disjoint=True,
        exhaustive=True,
    )
    est = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time_interval",
        time=[0.0, 4.0],
        duration=[4.0, 6.0],
        value=est_labels,
        disjoint=True,
        exhaustive=True,
    )

    actual = evaluate(ref, est)
    assert actual == expected
    assert actual["Pairwise F-measure"] == 1.0

    actual_explicit = evaluate(ref, est, task="segment")
    assert actual_explicit == expected

    actual_alias = evaluate(ref, est, task="segmentation")
    assert actual_alias == expected


def test_evaluate_segment_validation_errors():
    valid_ann = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time_interval",
        time=[0.0, 5.0],
        duration=[5.0, 5.0],
        value=["a", "b"],
        disjoint=True,
        exhaustive=True,
    )

    # 1. Non-tag payload
    bad_payload = create(
        media_id="audio:1",
        payload_type="chord",
        extent_type="time_interval",
        time=[0.0, 5.0],
        duration=[5.0, 5.0],
        value=["C:maj", "G:maj"],
        disjoint=True,
        exhaustive=True,
    )
    with pytest.raises(BoppArgumentError, match="requires 'tag' payload"):
        evaluate(bad_payload, valid_ann, task="segment")
    with pytest.raises(BoppArgumentError, match="requires 'tag' payload"):
        evaluate(valid_ann, bad_payload, task="segment")

    # 2. Non-time_interval extent
    bad_extent = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time",
        time=[0.0, 5.0],
        value=["a", "b"],
        disjoint=True,
        exhaustive=False,
    )
    with pytest.raises(BoppArgumentError, match="requires 'time_interval' extent"):
        evaluate(bad_extent, valid_ann, task="segment")

    # 3. disjoint=False
    non_disjoint = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time_interval",
        time=[0.0, 4.0],
        duration=[5.0, 5.0],
        value=["a", "b"],
        disjoint=False,
        exhaustive=True,
    )
    with pytest.raises(BoppArgumentError, match="requires extent disjoint=True"):
        evaluate(non_disjoint, valid_ann, task="segment")

    # 4. exhaustive=False
    non_exhaustive = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time_interval",
        time=[0.0, 6.0],
        duration=[4.0, 4.0],
        value=["a", "b"],
        disjoint=True,
        exhaustive=False,
    )
    with pytest.raises(BoppArgumentError, match="requires extent exhaustive=True"):
        evaluate(non_exhaustive, valid_ann, task="segment")

    # 5. Empty intervals
    empty_ann = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time_interval",
        time=[],
        duration=[],
        value=[],
        disjoint=True,
        exhaustive=True,
        min_time=0.0,
        max_time=0.0,
    )
    with pytest.raises(BoppArgumentError, match="requires non-empty intervals"):
        evaluate(empty_ann, empty_ann, task="segment")


def test_evaluate_transcription():
    ref_intervals = np.array([[1.0, 1.5], [2.0, 2.5]])
    ref_pitches = np.array([440.0, 880.0])
    est_intervals = np.array([[1.01, 1.5], [2.01, 2.5]])
    est_pitches = np.array([440.0, 880.0])

    expected = mir_eval.transcription.evaluate(
        ref_intervals,
        ref_pitches,
        est_intervals,
        est_pitches,
    )

    ref = create(
        media_id="audio:1",
        payload_type="frequency_hz",
        extent_type="time_interval",
        time=[1.0, 2.0],
        duration=[0.5, 0.5],
        value=[440.0, 880.0],
    )
    est = create(
        media_id="audio:1",
        payload_type="frequency_hz",
        extent_type="time_interval",
        time=[1.01, 2.01],
        duration=[0.49, 0.49],
        value=[440.0, 880.0],
    )

    actual = evaluate(ref, est)
    assert actual == expected
    assert actual["Precision"] == 1.0


def test_evaluate_transcription_midi_notes():
    # 69 is A4 (440 Hz)
    ref_intervals = np.array([[1.0, 2.0]])
    ref_pitches = np.array([440.0])
    est_intervals = np.array([[1.01, 2.0]])
    est_pitches = np.array([440.0])

    expected = mir_eval.transcription.evaluate(
        ref_intervals,
        ref_pitches,
        est_intervals,
        est_pitches,
    )

    ref = create(
        media_id="audio:1",
        payload_type="note_midi",
        extent_type="time_interval",
        time=[1.0],
        duration=[1.0],
        value=[69.0],
    )
    est = create(
        media_id="audio:1",
        payload_type="frequency_hz",
        extent_type="time_interval",
        time=[1.01],
        duration=[0.99],
        value=[440.0],
    )

    actual = evaluate(ref, est, task="transcription")
    assert actual == expected
    assert actual["Precision"] == 1.0


def test_evaluate_transcription_spn_notes():
    ref_intervals = np.array([[1.0, 2.0]])
    ref_pitches = np.array([440.0])
    est_intervals = np.array([[1.01, 2.0]])
    est_pitches = np.array([440.0])

    expected = mir_eval.transcription.evaluate(
        ref_intervals,
        ref_pitches,
        est_intervals,
        est_pitches,
    )

    ref = create(
        media_id="audio:1",
        payload_type="note",
        extent_type="time_interval",
        time=[1.0],
        duration=[1.0],
        value=["A4"],
    )
    est = create(
        media_id="audio:1",
        payload_type="note",
        extent_type="time_interval",
        time=[1.01],
        duration=[0.99],
        value=["A4"],
    )

    actual = evaluate(ref, est)
    assert actual == expected
    assert actual["Precision"] == 1.0


# Note: Melody and hierarchy evaluation tasks are temporarily disabled pending
# reimplementation using group identifiers to encode contour number or hierarchy
# level once grouping schema extensions are implemented.
#
# def test_evaluate_melody():
#     times = np.array([0.0, 0.1, 0.2])
#     ref_freqs = np.array([440.0, 440.0, 0.0])
#     est_freqs = np.array([440.0, 440.0, 0.0])
#
#     expected = mir_eval.melody.evaluate(
#         times,
#         ref_freqs,
#         times,
#         est_freqs,
#     )
#
#     metadata = HumanAnnotationMetadata(annotator_id="u1", tool="manual")
#     ref = Annotation(
#         media_id="audio:1",
#         bopp_version="1.0",
#         metadata=metadata,
#         extent=Time(time=[0.0, 0.1, 0.2]),
#         payload=PitchContourPayload(
#             value=[
#                 {"frequency": 440.0, "voicing": True},
#                 {"frequency": 440.0, "voicing": True},
#                 {"frequency": 0.0, "voicing": False},
#             ]
#         ),
#     )
#     est = Annotation(
#         media_id="audio:1",
#         bopp_version="1.0",
#         metadata=metadata,
#         extent=Time(time=[0.0, 0.1, 0.2]),
#         payload=PitchContourPayload(
#             value=[
#                 {"frequency": 440.0, "voicing": True},
#                 {"frequency": 440.0, "voicing": True},
#                 {"frequency": 0.0, "voicing": False},
#             ]
#         ),
#     )
#     bopp.ensure_annotation_id(ref)
#     bopp.ensure_annotation_id(est)
#
#     actual = evaluate(ref, est)
#     assert actual == expected
#     assert actual["Overall Accuracy"] == 1.0
#
#
def test_evaluate_hierarchy_valid_multilevel():
    ref_i = [
        np.array([[0.0, 30.0], [30.0, 60.0]]),
        np.array([[0.0, 15.0], [15.0, 30.0], [30.0, 45.0], [45.0, 60.0]]),
    ]
    ref_l = [["A", "B"], ["a", "b", "a", "c"]]

    est_i = [
        np.array([[0.0, 45.0], [45.0, 60.0]]),
        np.array([[0.0, 15.0], [15.0, 30.0], [30.0, 45.0], [45.0, 60.0]]),
    ]
    est_l = [["A", "B"], ["a", "a", "b", "b"]]

    expected = mir_eval.hierarchy.evaluate(ref_i, ref_l, est_i, est_l, frame_size=1)

    ref = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time_interval",
        time=[0.0, 30.0, 0.0, 15.0, 30.0, 45.0],
        duration=[30.0, 30.0, 15.0, 15.0, 15.0, 15.0],
        value=["A", "B", "a", "b", "a", "c"],
        disjoint=False,
        exhaustive=False,
        groupings=[
            {
                "name": "hierarchy",
                "ids": [0, 0, 1, 1, 1, 1],
                "disjoint": True,
                "exhaustive": True,
            }
        ],
    )

    est = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time_interval",
        time=[0.0, 45.0, 0.0, 15.0, 30.0, 45.0],
        duration=[45.0, 15.0, 15.0, 15.0, 15.0, 15.0],
        value=["A", "B", "a", "a", "b", "b"],
        disjoint=False,
        exhaustive=False,
        groupings=[
            {
                "name": "hierarchy",
                "ids": [0, 0, 1, 1, 1, 1],
                "disjoint": True,
                "exhaustive": True,
            }
        ],
    )

    actual_explicit = evaluate(ref, est, task="hierarchy", frame_size=1)
    assert actual_explicit == expected
    assert actual_explicit["T-Measure full"] > 0.9

    # Inferred task: extent is non-disjoint, but single grouping is disjoint+exhaustive
    actual_inferred = evaluate(ref, est, frame_size=1)
    assert actual_inferred == expected


def test_evaluate_hierarchy_upcast_single_level():
    ref_i = [
        np.array([[0.0, 30.0], [30.0, 60.0]]),
        np.array([[0.0, 15.0], [15.0, 30.0], [30.0, 45.0], [45.0, 60.0]]),
    ]
    ref_l = [["A", "B"], ["a", "b", "a", "c"]]
    est_i = [np.array([[0.0, 30.0], [30.0, 60.0]])]
    est_l = [["A", "B"]]

    expected = mir_eval.hierarchy.evaluate(ref_i, ref_l, est_i, est_l, frame_size=1)

    ref = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time_interval",
        time=[0.0, 30.0, 0.0, 15.0, 30.0, 45.0],
        duration=[30.0, 30.0, 15.0, 15.0, 15.0, 15.0],
        value=["A", "B", "a", "b", "a", "c"],
        disjoint=False,
        exhaustive=False,
        groupings=[
            {
                "name": "hierarchy",
                "ids": [0, 0, 1, 1, 1, 1],
                "disjoint": True,
                "exhaustive": True,
            }
        ],
    )

    # Estimate has NO groupings, but is disjoint & exhaustive flat segmentation
    est = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time_interval",
        time=[0.0, 30.0],
        duration=[30.0, 30.0],
        value=["A", "B"],
        disjoint=True,
        exhaustive=True,
    )

    actual = evaluate(ref, est, task="hierarchy", frame_size=1)
    assert actual == expected


def test_evaluate_hierarchy_both_single_level():
    ref = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time_interval",
        time=[0.0, 30.0],
        duration=[30.0, 30.0],
        value=["A", "B"],
        disjoint=True,
        exhaustive=True,
    )
    est = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time_interval",
        time=[0.0, 30.0],
        duration=[30.0, 30.0],
        value=["A", "B"],
        disjoint=True,
        exhaustive=True,
    )
    actual = evaluate(ref, est, task="hierarchy", frame_size=1)
    assert "T-Measure full" in actual
    assert actual["T-Measure full"] == 1.0


def test_evaluate_hierarchy_validation_errors():
    valid_hier = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time_interval",
        time=[0.0, 30.0, 0.0, 30.0],
        duration=[30.0, 30.0, 30.0, 30.0],
        value=["A", "B", "a", "b"],
        disjoint=False,
        exhaustive=False,
        groupings=[
            {
                "name": "hierarchy",
                "ids": [0, 0, 1, 1],
                "disjoint": True,
                "exhaustive": True,
            }
        ],
    )

    # 1. Non-tag payload
    bad_payload = create(
        media_id="audio:1",
        payload_type="chord",
        extent_type="time_interval",
        time=[0.0, 30.0],
        duration=[30.0, 30.0],
        value=["C:maj", "G:maj"],
        disjoint=True,
        exhaustive=True,
    )
    with pytest.raises(BoppArgumentError, match="requires 'tag' payload"):
        evaluate(bad_payload, valid_hier, task="hierarchy")

    # 2. Non-time_interval extent
    bad_extent = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time",
        time=[0.0, 30.0],
        value=["A", "B"],
        disjoint=True,
        exhaustive=False,
    )
    with pytest.raises(BoppArgumentError, match="requires 'time_interval' extent"):
        evaluate(bad_extent, valid_hier, task="hierarchy")

    # 3. No groupings and non-disjoint/non-exhaustive extent
    bad_single_level = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time_interval",
        time=[0.0, 30.0],
        duration=[30.0, 30.0],
        value=["A", "B"],
        disjoint=False,
        exhaustive=True,
    )
    with pytest.raises(
        BoppArgumentError,
        match="Hierarchy evaluation without groupings requires extent disjoint=True",
    ):
        evaluate(bad_single_level, valid_hier, task="hierarchy")

    bad_single_level_exh = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time_interval",
        time=[0.0, 30.0],
        duration=[30.0, 20.0],
        value=["A", "B"],
        disjoint=True,
        exhaustive=False,
    )
    with pytest.raises(
        BoppArgumentError,
        match="Hierarchy evaluation without groupings requires extent exhaustive=True",
    ):
        evaluate(bad_single_level_exh, valid_hier, task="hierarchy")

    # 4. More than one grouping
    multi_groupings = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time_interval",
        time=[0.0, 30.0],
        duration=[30.0, 30.0],
        value=["A", "B"],
        disjoint=True,
        exhaustive=True,
        groupings=[
            {"name": "g1", "ids": [0, 0], "disjoint": True, "exhaustive": True},
            {"name": "g2", "ids": [1, 1], "disjoint": True, "exhaustive": True},
        ],
    )
    with pytest.raises(
        BoppArgumentError,
        match="Hierarchy evaluation requires at most one grouping",
    ):
        evaluate(multi_groupings, valid_hier, task="hierarchy")

    # 5. Grouping with disjoint=False
    g_non_disjoint = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time_interval",
        time=[0.0, 30.0],
        duration=[30.0, 30.0],
        value=["A", "B"],
        disjoint=True,
        exhaustive=True,
        groupings=[{"name": "h", "ids": [0, 0], "disjoint": False, "exhaustive": True}],
    )
    with pytest.raises(BoppArgumentError, match="requires grouping disjoint=True"):
        evaluate(g_non_disjoint, valid_hier, task="hierarchy")

    # 6. Grouping with exhaustive=False
    g_non_exhaustive = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time_interval",
        time=[0.0, 30.0],
        duration=[30.0, 30.0],
        value=["A", "B"],
        disjoint=True,
        exhaustive=True,
        groupings=[{"name": "h", "ids": [0, 0], "disjoint": True, "exhaustive": False}],
    )
    with pytest.raises(BoppArgumentError, match="requires grouping exhaustive=True"):
        evaluate(g_non_exhaustive, valid_hier, task="hierarchy")

    # 7. Grouping with non-zero group IDs (e.g. levels 5 and 10 without 0) is valid and sorted numerically
    g_nonzero_levels = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time_interval",
        time=[0.0, 0.0, 30.0],
        duration=[60.0, 30.0, 30.0],
        value=["Root", "SubA", "SubB"],
        disjoint=False,
        exhaustive=False,
        groupings=[
            {"name": "h", "ids": [5, 10, 10], "disjoint": True, "exhaustive": True}
        ],
    )
    res_nonzero = evaluate(g_nonzero_levels, valid_hier, task="hierarchy")
    assert "T-Measure full" in res_nonzero
    assert res_nonzero["T-Measure full"] == 1.0

    # 8. Grouping with only negative IDs (e.g. unassigned) rejected by validation
    with pytest.raises(BoppValidationError):
        create(
            media_id="audio:1",
            payload_type="tag",
            extent_type="time_interval",
            time=[0.0, 30.0],
            duration=[30.0, 30.0],
            value=["A", "B"],
            disjoint=True,
            exhaustive=True,
            groupings=[
                {"name": "h", "ids": [-1, -1], "disjoint": True, "exhaustive": True}
            ],
        )

    # 9. Empty intervals for hierarchy (without groupings and with groupings)
    empty_hier = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time_interval",
        time=[],
        duration=[],
        value=[],
        disjoint=True,
        exhaustive=True,
        min_time=0.0,
        max_time=0.0,
    )
    with pytest.raises(BoppArgumentError, match="requires non-empty intervals"):
        evaluate(empty_hier, valid_hier, task="hierarchy")

    empty_hier_with_grouping = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time_interval",
        time=[],
        duration=[],
        value=[],
        disjoint=True,
        exhaustive=True,
        min_time=0.0,
        max_time=0.0,
        groupings=[{"name": "h", "ids": [], "disjoint": True, "exhaustive": True}],
    )
    with pytest.raises(BoppArgumentError, match="requires non-empty intervals"):
        evaluate(empty_hier_with_grouping, valid_hier, task="hierarchy")

    # 10. Grouping with only negative IDs bypassed to evaluation
    import copy

    bad_hier_neg = copy.deepcopy(valid_hier)
    object.__setattr__(bad_hier_neg.groupings[0], "ids", [-1, -1])
    with pytest.raises(BoppArgumentError, match="contains no non-negative group IDs"):
        evaluate(bad_hier_neg, valid_hier, task="hierarchy")


def test_extract_helpers_validation_errors():
    metadata = HumanAnnotationMetadata(annotator_id="u1", tool="manual")

    # Missing extent for _extract_events
    ann_no_extent = Annotation(
        media_id="audio:1",
        bopp_version="1.0",
        metadata=metadata,
        extent=msgspec.UNSET,
        payload=TagPayload(value=["a"]),
    )
    with pytest.raises(
        BoppArgumentError, match="requires an extent to extract event timestamps"
    ):
        _extract_events(ann_no_extent)

    # Missing extent for _extract_intervals
    with pytest.raises(
        BoppArgumentError, match="requires an extent to extract intervals"
    ):
        _extract_intervals(ann_no_extent)

    # Missing payload for _extract_labels
    ann_no_payload = Annotation(
        media_id="audio:1",
        bopp_version="1.0",
        metadata=metadata,
        extent=Time(time=[1.0], disjoint=True, exhaustive=False),
        payload=msgspec.UNSET,  # type: ignore[arg-type]
    )
    with pytest.raises(BoppArgumentError, match="requires a payload to extract labels"):
        _extract_labels(ann_no_payload)

    # Invalid payload for _extract_note_pitches_in_hz
    with pytest.raises(BoppArgumentError, match="Unsupported payload tag"):
        _extract_note_pitches_in_hz(ann_no_extent)


def test_evaluate_unknown_task_and_no_inferred_task():
    metadata = HumanAnnotationMetadata(annotator_id="u1", tool="manual")
    ann = Annotation(
        media_id="audio:1",
        bopp_version="1.0",
        metadata=metadata,
        extent=msgspec.UNSET,
        payload=TagPayload(value=["test"]),
    )
    bopp.ensure_annotation_id(ann)

    with pytest.raises(
        BoppArgumentError, match="Unsupported evaluation task 'unknown'"
    ):
        evaluate(ann, ann, task="unknown")

    # Annotation with untagged/unknown payload tag
    class UntaggedPayload(msgspec.Struct):
        value: list[int]

    ann_untagged = Annotation(
        media_id="audio:1",
        bopp_version="1.0",
        metadata=metadata,
        extent=msgspec.UNSET,
        payload=UntaggedPayload(value=[1]),  # type: ignore[arg-type]
    )
    with pytest.raises(BoppArgumentError, match="Could not infer task from reference"):
        evaluate(ann_untagged, ann_untagged)

    # Valid payload tag but no registered evaluation task (e.g. 'object')
    ann_obj = create(
        media_id="audio:1",
        payload_type="object",
        extent_type="time",
        time=[0.0],
        value=[{"test": 1}],
    )
    with pytest.raises(
        BoppArgumentError,
        match="No default evaluation task registered for payload tag 'object'",
    ):
        evaluate(ann_obj, ann_obj)


def test_spn_to_hz_accidentals_and_errors():
    assert np.isclose(_spn_to_hz("A4"), 440.0)
    assert np.isclose(_spn_to_hz("C4"), 261.625565)
    assert np.isclose(_spn_to_hz("C♯4"), _spn_to_hz("C#4"))
    assert np.isclose(_spn_to_hz("E♭4"), _spn_to_hz("Eb4"))
    assert np.isclose(_spn_to_hz("D♮4"), _spn_to_hz("D4"))
    assert np.isclose(_spn_to_hz("F𝄪4"), _spn_to_hz("G4"))
    assert np.isclose(_spn_to_hz("B𝄫4"), _spn_to_hz("A4"))

    with pytest.raises(BoppArgumentError, match="Invalid scientific pitch notation"):
        _spn_to_hz("H4")
    with pytest.raises(BoppArgumentError, match="Invalid scientific pitch notation"):
        _spn_to_hz("invalid")


def test_evaluate_melody_basic_and_voicing():
    ref_times = np.array([0.0, 0.1, 0.2, 0.3])
    ref_freqs = np.array([440.0, 440.0, 0.0, 0.0])
    ref_voicing = np.array([1.0, 1.0, 0.0, 0.0])

    est_times = np.array([0.0, 0.1, 0.2, 0.3])
    est_freqs = np.array([440.0, 440.0, 440.0, 0.0])
    est_voicing = np.array([1.0, 1.0, 1.0, 0.0])

    expected = mir_eval.melody.evaluate(
        ref_times,
        ref_freqs,
        est_times,
        est_freqs,
        est_voicing=est_voicing,
        ref_reward=ref_voicing,
    )

    ref = create(
        media_id="audio:1",
        payload_type="frequency_hz",
        extent_type="time",
        time=[0.0, 0.1, 0.2, 0.3],
        value=[440.0, 440.0, 0.0, 0.0],
        voiced=[True, True, False, False],
        disjoint=True,
    )
    est = create(
        media_id="audio:1",
        payload_type="frequency_hz",
        extent_type="time",
        time=[0.0, 0.1, 0.2, 0.3],
        value=[440.0, 440.0, 440.0, 0.0],
        voiced=[True, True, True, False],
        disjoint=True,
    )

    # Explicit task
    actual = evaluate(ref, est, task="melody")
    for k in expected:
        assert np.isclose(actual[k], expected[k])

    # Inferred task: frequency_hz with disjoint=True and no groupings infers melody
    actual_inferred = evaluate(ref, est)
    for k in expected:
        assert np.isclose(actual_inferred[k], expected[k])


def test_evaluate_melody_default_voicing_and_time_uniform():
    # If voiced is omitted, all observations are assumed voiced
    ref = create(
        media_id="audio:1",
        payload_type="frequency_hz",
        extent_type="time_uniform",
        start_time=0.0,
        sampling_period=0.01,
        value=[440.0, 442.0, 440.0],
        disjoint=True,
    )
    est = create(
        media_id="audio:1",
        payload_type="frequency_hz",
        extent_type="time_uniform",
        start_time=0.0,
        sampling_period=0.01,
        value=[440.0, 440.0, 440.0],
        disjoint=True,
    )

    t = np.array([0.0, 0.01, 0.02])
    rf = np.array([440.0, 442.0, 440.0])
    ef = np.array([440.0, 440.0, 440.0])
    expected = mir_eval.melody.evaluate(
        t, rf, t, ef, est_voicing=np.ones(3), ref_reward=np.ones(3)
    )

    actual = evaluate(ref, est, task="melody")
    for k in expected:
        assert np.isclose(actual[k], expected[k])


def test_evaluate_melody_with_grouping_contours():
    # Multi-contour annotation where groupings define contours:
    # Contour 0: vocal lead at t=0.0, 0.1, 0.2
    # Contour 1: bassline at t=0.0, 0.1, 0.2
    ref = create(
        media_id="audio:1",
        payload_type="frequency_hz",
        extent_type="time",
        time=[0.0, 0.0, 0.1, 0.1, 0.2, 0.2],
        value=[440.0, 110.0, 440.0, 110.0, 440.0, 110.0],
        disjoint=False,
        groupings=[
            {
                "name": "contours",
                "ids": [0, 1, 0, 1, 0, 1],
                "disjoint": True,
                "exhaustive": False,
            }
        ],
    )
    est = create(
        media_id="audio:1",
        payload_type="frequency_hz",
        extent_type="time",
        time=[0.0, 0.1, 0.2],
        value=[440.0, 440.0, 440.0],
        disjoint=True,
    )

    # By default, contour 0 is selected
    actual_c0 = evaluate(ref, est, task="melody")
    assert np.isclose(actual_c0["Raw Pitch Accuracy"], 1.0)

    # Selecting contour 1 from reference (bassline vs single-contour vocal estimate fails pitch accuracy)
    actual_c1 = evaluate(ref, est, task="melody", ref_contour=1)
    assert actual_c1["Raw Pitch Accuracy"] < 0.1


def test_evaluate_melody_validation_errors():
    valid_mel = create(
        media_id="audio:1",
        payload_type="frequency_hz",
        extent_type="time",
        time=[0.0, 0.1],
        value=[440.0, 440.0],
        disjoint=True,
    )

    # 1. Non-frequency_hz payload
    bad_payload = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time_interval",
        time=[0.0, 1.0],
        duration=[1.0, 1.0],
        value=["a", "b"],
        disjoint=True,
        exhaustive=True,
    )
    with pytest.raises(BoppArgumentError, match="requires 'frequency_hz' payload"):
        evaluate(bad_payload, valid_mel, task="melody")

    # 2. Non-temporal extent
    bad_extent = create(
        media_id="txt:1",
        payload_type="frequency_hz",
        extent_type="text",
        offset=[0, 1],
        value=[440.0, 440.0],
        disjoint=True,
    )
    with pytest.raises(BoppArgumentError, match="requires temporal extent"):
        evaluate(bad_extent, valid_mel, task="melody")

    # 3. Non-disjoint extent when no groupings
    non_disjoint = create(
        media_id="audio:1",
        payload_type="frequency_hz",
        extent_type="time",
        time=[0.0, 0.0],
        value=[440.0, 880.0],
        disjoint=False,
    )
    with pytest.raises(
        BoppArgumentError,
        match="Melody evaluation without groupings requires extent disjoint=True",
    ):
        evaluate(non_disjoint, valid_mel, task="melody")

    # 4. Contour requested when no groupings
    with pytest.raises(BoppArgumentError, match="Contour '1' requested"):
        evaluate(valid_mel, valid_mel, task="melody", contour=1)

    # 5. Multiple groupings
    multi_groupings = create(
        media_id="audio:1",
        payload_type="frequency_hz",
        extent_type="time",
        time=[0.0, 0.1],
        value=[440.0, 440.0],
        disjoint=True,
        groupings=[
            {"name": "g1", "ids": [0, 0], "disjoint": True, "exhaustive": False},
            {"name": "g2", "ids": [1, 1], "disjoint": True, "exhaustive": False},
        ],
    )
    with pytest.raises(BoppArgumentError, match="requires at most one grouping"):
        evaluate(multi_groupings, valid_mel, task="melody")

    # 6. Grouping missing requested contour
    g_contour = create(
        media_id="audio:1",
        payload_type="frequency_hz",
        extent_type="time",
        time=[0.0, 0.1],
        value=[440.0, 440.0],
        disjoint=True,
        groupings=[{"name": "g", "ids": [0, 0], "disjoint": True, "exhaustive": False}],
    )
    with pytest.raises(BoppArgumentError, match="Contour '5' not found"):
        evaluate(g_contour, valid_mel, task="melody", contour=5)

    # 7. Empty observations
    empty_mel = create(
        media_id="audio:1",
        payload_type="frequency_hz",
        extent_type="time",
        time=[],
        value=[],
        disjoint=True,
    )
    with pytest.raises(BoppArgumentError, match="requires non-empty observations"):
        evaluate(empty_mel, valid_mel, task="melody")

    # 8. Non-disjoint timestamps within a grouping contour
    import copy

    bad_contour_ts = copy.deepcopy(g_contour)
    bad_contour_ts.extent.time = [0.0, 0.0]  # Duplicate times for contour 0
    with pytest.raises(BoppArgumentError, match="contains duplicate timestamps"):
        evaluate(bad_contour_ts, valid_mel, task="melody")

    # 9. Grouping with only negative IDs
    bad_contour_neg = copy.deepcopy(g_contour)
    object.__setattr__(bad_contour_neg.groupings[0], "ids", [-1, -1])
    with pytest.raises(BoppArgumentError, match="contains no non-negative group IDs"):
        evaluate(bad_contour_neg, valid_mel, task="melody")

    # 10. Mismatched array lengths
    bad_lens = copy.deepcopy(valid_mel)
    bad_lens.payload.value = [440.0]
    with pytest.raises(
        BoppArgumentError, match="times length .* does not match frequencies length"
    ):
        evaluate(bad_lens, valid_mel, task="melody")

    bad_voicing_len = copy.deepcopy(valid_mel)
    bad_voicing_len.payload.voiced = [True]
    with pytest.raises(
        BoppArgumentError, match="Voicing array length .* does not match"
    ):
        evaluate(bad_voicing_len, valid_mel, task="melody")


def test_evaluate_multipitch_basic_and_grouping():
    # Reference has 2 contours (polyphonic at t=0.0, 0.1):
    # t=0.0: [440.0, 880.0]
    # t=0.1: [440.0] (contour 1 unvoiced)
    # t=0.2: [] (both unvoiced)
    ref = create(
        media_id="audio:1",
        payload_type="frequency_hz",
        extent_type="time",
        time=[0.0, 0.0, 0.1, 0.1, 0.2, 0.2],
        value=[440.0, 880.0, 440.0, 0.0, 0.0, 0.0],
        voiced=[True, True, True, False, False, False],
        disjoint=False,
        groupings=[
            {
                "name": "contours",
                "ids": [0, 1, 0, 1, 0, 1],
                "disjoint": True,
                "exhaustive": False,
            }
        ],
    )
    est = create(
        media_id="audio:1",
        payload_type="frequency_hz",
        extent_type="time",
        time=[0.0, 0.0, 0.1, 0.2],
        value=[440.0, 880.0, 440.0, 0.0],
        voiced=[True, True, True, False],
        disjoint=False,
    )

    expected_ref_t = np.array([0.0, 0.1, 0.2])
    expected_ref_f = [
        np.array([440.0, 880.0]),
        np.array([440.0]),
        np.empty(0, dtype=np.float64),
    ]
    expected_est_t = np.array([0.0, 0.1, 0.2])
    expected_est_f = [
        np.array([440.0, 880.0]),
        np.array([440.0]),
        np.empty(0, dtype=np.float64),
    ]

    expected = mir_eval.multipitch.evaluate(
        expected_ref_t, expected_ref_f, expected_est_t, expected_est_f
    )

    # Explicit task
    actual = evaluate(ref, est, task="multipitch")
    for k in expected:
        assert np.isclose(actual[k], expected[k])
    assert actual["Accuracy"] == 1.0

    # multi_pitch is not an alias; task='multi_pitch' is rejected
    with pytest.raises(
        BoppArgumentError, match="Unsupported evaluation task 'multi_pitch'"
    ):
        evaluate(ref, est, task="multi_pitch")

    # Inferred task: ref has multiple contours, so task infers multipitch
    actual_inferred = evaluate(ref, est)
    for k in expected:
        assert np.isclose(actual_inferred[k], expected[k])


def test_evaluate_multipitch_resampling_and_validation_errors():
    valid_mp = create(
        media_id="audio:1",
        payload_type="frequency_hz",
        extent_type="time",
        time=[0.0, 0.1],
        value=[440.0, 880.0],
        disjoint=True,
    )

    # 1. Non-frequency_hz payload
    bad_payload = create(
        media_id="audio:1",
        payload_type="tag",
        extent_type="time_interval",
        time=[0.0, 1.0],
        duration=[1.0, 1.0],
        value=["a", "b"],
        disjoint=True,
        exhaustive=True,
    )
    with pytest.raises(BoppArgumentError, match="requires 'frequency_hz' payload"):
        evaluate(bad_payload, valid_mp, task="multipitch")

    # 2. Non-temporal extent
    bad_extent = create(
        media_id="txt:1",
        payload_type="frequency_hz",
        extent_type="text",
        offset=[0, 1],
        value=[440.0, 440.0],
        disjoint=True,
    )
    with pytest.raises(BoppArgumentError, match="requires temporal extent"):
        evaluate(bad_extent, valid_mp, task="multipitch")

    # 3. Empty observations
    empty_mp = create(
        media_id="audio:1",
        payload_type="frequency_hz",
        extent_type="time",
        time=[],
        value=[],
        disjoint=True,
    )
    with pytest.raises(BoppArgumentError, match="requires non-empty observations"):
        evaluate(empty_mp, valid_mp, task="multipitch")

    # 4. Groupings on annotation do not restrict multipitch evaluation
    multi_groupings = create(
        media_id="audio:1",
        payload_type="frequency_hz",
        extent_type="time",
        time=[0.0, 0.1],
        value=[440.0, 440.0],
        disjoint=True,
        groupings=[
            {"name": "g1", "ids": [0, 0], "disjoint": True, "exhaustive": False},
            {"name": "g2", "ids": [1, 1], "disjoint": True, "exhaustive": False},
        ],
    )
    res_grouped = evaluate(multi_groupings, multi_groupings, task="multipitch")
    assert "Accuracy" in res_grouped
    assert res_grouped["Accuracy"] == 1.0

    # 5. Mismatched array lengths
    import copy

    bad_lens = copy.deepcopy(valid_mp)
    bad_lens.payload.value = [440.0]
    with pytest.raises(
        BoppArgumentError, match="times length .* does not match frequencies length"
    ):
        evaluate(bad_lens, valid_mp, task="multipitch")

    bad_voicing_len = copy.deepcopy(valid_mp)
    bad_voicing_len.payload.voiced = [True]
    with pytest.raises(
        BoppArgumentError, match="Voicing array length .* does not match"
    ):
        evaluate(bad_voicing_len, valid_mp, task="multipitch")


def test_evaluate_010_fixes():
    # 1. evaluate(..., task="melody", contour=1) filters BOTH ref and est to contour 1
    ref_both = create(
        media_id="audio:1",
        payload_type="frequency_hz",
        extent_type="time",
        time=[0.0, 0.0, 0.1, 0.1],
        value=[440.0, 220.0, 440.0, 220.0],
        disjoint=False,
        groupings=[{"name": "contours", "ids": [0, 1, 0, 1]}],
    )
    est_both = create(
        media_id="audio:1",
        payload_type="frequency_hz",
        extent_type="time",
        time=[0.0, 0.0, 0.1, 0.1],
        value=[880.0, 220.0, 880.0, 220.0],
        disjoint=False,
        groupings=[{"name": "contours", "ids": [0, 1, 0, 1]}],
    )
    scores_c1 = evaluate(ref_both, est_both, task="melody", contour=1)
    assert np.isclose(scores_c1["Overall Accuracy"], 1.0)
    scores_c0 = evaluate(ref_both, est_both, task="melody", contour=0)
    assert np.isclose(scores_c0["Overall Accuracy"], 0.0)

    # 2. Unvoiced frame (voiced=False) with positive estimated frequency preserves value for est_voicing
    ref_uv = create(
        media_id="audio:1",
        payload_type="frequency_hz",
        extent_type="time",
        time=[0.0, 0.1],
        value=[440.0, 0.0],
        voiced=[True, False],
        disjoint=True,
    )
    est_uv = create(
        media_id="audio:1",
        payload_type="frequency_hz",
        extent_type="time",
        time=[0.0, 0.1],
        value=[440.0, 440.0],
        voiced=[True, False],
        disjoint=True,
    )
    scores_uv = evaluate(ref_uv, est_uv, task="melody")
    assert np.isclose(scores_uv["Voicing False Alarm"], 0.0)
    assert np.isclose(scores_uv["Overall Accuracy"], 1.0)

    # 3. Key evaluation with Greek modes, N, Unicode accidentals
    ref_key = create(
        media_id="audio:key",
        payload_type="key_mode",
        value=["C♯:minor"],
    )
    est_key = create(
        media_id="audio:key",
        payload_type="key_mode",
        value=["C#:minor"],
    )
    key_scores = evaluate(ref_key, est_key)
    assert np.isclose(key_scores["Weighted Score"], 1.0)
    assert np.isclose(
        evaluate(
            create(media_id="audio:key", payload_type="key_mode", value=["N"]),
            create(media_id="audio:key", payload_type="key_mode", value=["N"]),
            task="key",
        )["Weighted Score"],
        1.0,
    )
    assert np.isclose(
        evaluate(
            create(media_id="audio:key", payload_type="key_mode", value=["N"]),
            create(media_id="audio:key", payload_type="key_mode", value=["C:major"]),
            task="key",
        )["Weighted Score"],
        0.0,
    )
    with pytest.raises(BoppArgumentError, match="unsupported mode 'dorian'"):
        evaluate(
            create(media_id="audio:key", payload_type="key_mode", value=["D♭:dorian"]),
            create(media_id="audio:key", payload_type="key_mode", value=["C#:dorian"]),
            task="key",
        )

    # 4. Unsorted onset / beat / transcription events sorted chronologically
    ref_onset_sorted = create(
        media_id="audio:onset",
        payload_type="marker",
        description="onset",
        extent_type="time",
        time=[0.5, 1.5, 2.5],
    )
    est_onset_unsorted = create(
        media_id="audio:onset",
        payload_type="marker",
        description="onset",
        extent_type="time",
        time=[2.5, 0.5, 1.5],
    )
    onset_scores = evaluate(ref_onset_sorted, est_onset_unsorted, task="onset")
    assert np.isclose(onset_scores["F-measure"], 1.0)

    ref_beat_sorted = create(
        media_id="audio:beat",
        payload_type="beat",
        extent_type="time",
        time=[5.5, 6.0, 6.5],
        value=[1, 2, 3],
    )
    est_beat_unsorted = create(
        media_id="audio:beat",
        payload_type="beat",
        extent_type="time",
        time=[6.5, 5.5, 6.0],
        value=[3, 1, 2],
    )
    beat_scores = evaluate(ref_beat_sorted, est_beat_unsorted, task="beat")
    assert np.isclose(beat_scores["F-measure"], 1.0)

    ref_tx_sorted = create(
        media_id="audio:tx",
        payload_type="note_midi",
        extent_type="time_interval",
        time=[0.0, 1.0],
        duration=[0.5, 0.5],
        value=[60.0, 64.0],
    )
    est_tx_unsorted = create(
        media_id="audio:tx",
        payload_type="note_midi",
        extent_type="time_interval",
        time=[1.0, 0.0],
        duration=[0.5, 0.5],
        value=[64.0, 60.0],
    )
    tx_scores = evaluate(ref_tx_sorted, est_tx_unsorted, task="transcription")
    assert np.isclose(tx_scores["F-measure"], 1.0)

    # 5. Tempo ref_weight from ref.confidence when not explicitly overridden
    ref_tempo = create(
        media_id="audio:tempo",
        payload_type="tempo",
        value=[120.0, 60.0],
        confidence_type="likelihood",
        confidence=[0.8, 0.2],
    )
    est_tempo = create(
        media_id="audio:tempo",
        payload_type="tempo",
        value=[120.0, 60.0],
    )
    tempo_scores = evaluate(ref_tempo, est_tempo, task="tempo")
    assert np.isclose(tempo_scores["P-score"], 1.0)

    # explicit ref_weight override, normalized >=2 weights, single weight, zero-sum fallback, and empty validation
    tempo_override = evaluate(ref_tempo, est_tempo, task="tempo", ref_weight=0.5)
    assert "P-score" in tempo_override
    ref_tempo_unnorm = create(
        media_id="audio:tempo",
        payload_type="tempo",
        value=[120.0, 60.0],
        confidence_type="likelihood",
        confidence=[0.4, 0.4],
    )
    assert np.isclose(
        evaluate(
            ref_tempo_unnorm,
            create(media_id="audio:tempo", payload_type="tempo", value=[120.0, 0.0]),
            task="tempo",
        )["P-score"],
        0.5,
    )
    ref_tempo_zero = create(
        media_id="audio:tempo",
        payload_type="tempo",
        value=[120.0, 60.0],
        confidence_type="likelihood",
        confidence=[0.0, 0.0],
    )
    assert np.isclose(
        evaluate(ref_tempo_zero, est_tempo, task="tempo")["P-score"], 1.0
    )
    empty_tempo = create(media_id="audio:tempo", payload_type="tempo", value=[])
    with pytest.raises(BoppArgumentError, match="non-empty tempo values"):
        evaluate(empty_tempo, est_tempo, task="tempo")

    # 6. _normalize_key_label bare/major/ionian & _require_payload_tag / _eval_key errors
    from bopp.evaluation import _normalize_key_label

    assert _normalize_key_label("C") == "C major"
    assert _normalize_key_label("C:major") == "C major"
    assert _normalize_key_label("C:ionian") == "C major"
    with pytest.raises(BoppArgumentError, match="requires 'key_mode' payload"):
        evaluate(ref_tempo, est_key, task="key")
    bad_key_len = create(
        media_id="audio:key", payload_type="key_mode", value=["C:major", "G:major"]
    )
    with pytest.raises(BoppArgumentError, match="single key value for reference"):
        evaluate(bad_key_len, est_key, task="key")
    with pytest.raises(BoppArgumentError, match="single key value for estimate"):
        evaluate(ref_key, bad_key_len, task="key")


def test_audit_evaluation_fixes():
    from bopp.evaluation import _extract_events, _extract_intervals, _extract_labels

    # 1. Unsorted point extent for chord evaluation sorts chronologically before forming intervals
    ref_chord = create(
        media_id="audio:chord_pt",
        payload_type="chord",
        extent_type="time",
        time=[0.0, 1.0, 2.0],
        value=["G:maj", "F:maj", "C:maj"],
        disjoint=True,
    )
    est_chord_unsorted = create(
        media_id="audio:chord_pt",
        payload_type="chord",
        extent_type="time",
        time=[2.0, 0.0, 1.0],
        value=["C:maj", "G:maj", "F:maj"],
        disjoint=True,
    )
    chord_scores = evaluate(ref_chord, est_chord_unsorted, task="chord")
    assert np.isclose(chord_scores["majmin"], 1.0)

    # 2. _extract_labels and _extract_intervals handle <2 observations and unsupported extents/fields
    one_pt = create(
        media_id="audio:one",
        payload_type="tag",
        extent_type="time",
        time=[0.5],
        value=["a"],
    )
    assert _extract_labels(one_pt) == []
    assert _extract_intervals(one_pt).shape == (0, 2)
    with pytest.raises(BoppArgumentError, match="has no field 'missing'"):
        _extract_labels(one_pt, field_name="missing")

    one_tu = create(
        media_id="audio:one_tu",
        payload_type="tag",
        extent_type="time_uniform",
        start_time=0.0,
        sampling_period=0.5,
        value=["a"],
    )
    assert _extract_labels(one_tu) == []
    assert _extract_intervals(one_tu).shape == (0, 2)

    non_temporal = create(
        media_id="doc:nt",
        payload_type="tag",
        extent_type="text",
        offset=[0, 5],
        value=["a", "b"],
    )
    with pytest.raises(BoppArgumentError, match="Cannot extract event timestamps"):
        _extract_events(non_temporal)
    with pytest.raises(BoppArgumentError, match="Cannot extract intervals"):
        _extract_intervals(non_temporal)

    # 3. Transcription requires temporal interval extents (rejects point extents)
    tx_point = create(
        media_id="audio:tx_pt",
        payload_type="note_midi",
        extent_type="time",
        time=[0.0, 1.0],
        value=[60.0, 64.0],
    )
    with pytest.raises(BoppArgumentError, match="requires a temporal interval extent"):
        evaluate(tx_point, tx_point, task="transcription")

    # 4. _extract_events and _extract_intervals handle time_uniform with MarkerPayload + grouping
    tu_marker = create(
        media_id="audio:tu_mk",
        payload_type="marker",
        description="frame",
        extent_type="time_uniform",
        start_time=0.0,
        sampling_period=0.5,
        groupings=[{"name": "g", "ids": [0, 0, 0]}],
    )
    assert np.allclose(_extract_events(tu_marker), [0.0, 0.5, 1.0])
    assert np.allclose(_extract_intervals(tu_marker), [[0.0, 0.5], [0.5, 1.0]])

    # 5. Optimized multipitch handles unsorted times, duplicate freqs, and unvoiced frames
    mp_ref = create(
        media_id="audio:mp",
        payload_type="frequency_hz",
        extent_type="time",
        time=[0.2, 0.0, 0.0, 0.1, 0.0],
        value=[0.0, 440.0, 220.0, 330.0, 440.0],
        voiced=[False, True, True, True, True],
        disjoint=False,
    )
    mp_scores = evaluate(mp_ref, mp_ref, task="multipitch")
    assert np.isclose(mp_scores["Accuracy"], 1.0)



