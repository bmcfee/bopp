import base64
import uuid
import warnings
from typing import Any

import msgspec
import pytest

from bopp.base import BoppBase, GroupingBase
from bopp.core import (
    BOPP_NAMESPACE,
    _extract_kwargs,
    create,
    ensure_annotation_id,
    validate,
    validate_annotation_id,
)
from bopp.exceptions import (
    BoppArgumentError,
    BoppArrayError,
    BoppRegistryError,
    BoppValidationError,
)
from bopp.models.v1.annotation import Annotation
from bopp.models.v1.grouping import Grouping
from bopp.models.v1.metadata.human import HumanAnnotationMetadata
from bopp.models.v1.payload.beat import BeatPositionPayload
from bopp.models.v1.payload.marker import MarkerPayload


class DummyStruct(msgspec.Struct):
    foo: str
    bar: int = 0


def test_extract_kwargs():
    kwargs = {"foo": "test", "bar": 10, "extra": "ignore"}
    extracted = _extract_kwargs(DummyStruct, kwargs)
    assert extracted == {"foo": "test", "bar": 10}
    assert kwargs == {"extra": "ignore"}


def test_create_minimal():
    ann = create(
        bopp_version="1.0",
        media_id="audio:123",
        payload_type="marker",
        extent_type="time",
        time=[0.1, 0.5],
        description="onset",
    )
    assert isinstance(ann, Annotation)
    assert ann.media_id == "audio:123"
    assert ann.payload.__struct_config__.tag == "marker"
    assert ann.payload.description == "onset"
    assert getattr(ann, "id", None) is not None
    val = uuid.UUID(ann.id)
    assert val.version == 5


def test_create_generate_id_false():
    ann = create(
        bopp_version="1.0",
        media_id="audio:123",
        payload_type="marker",
        extent_type="time",
        time=[0.1, 0.5],
        description="onset",
        generate_id=False,
    )
    assert getattr(ann, "id", msgspec.UNSET) is msgspec.UNSET


def test_create_full():
    ann = create(
        bopp_version="1.0",
        media_id="audio:456",
        payload_type="marker",
        extent_type="time",
        confidence_type="likelihood",
        time=[0.1, 0.5],
        description="onset",
        confidence=[0.9, 0.95],
        sandbox={"custom_key": "custom_value", "notes": [1, 2, 3]},
    )
    assert ann.extent is not None
    assert ann.extent.__struct_config__.tag == "time"
    assert ann.confidence is not None
    assert ann.confidence.__struct_config__.tag == "likelihood"
    assert getattr(ann, "sandbox", None) == {
        "custom_key": "custom_value",
        "notes": [1, 2, 3],
    }


def test_uuid5_idempotence_and_mutation():
    ann = create(
        bopp_version="1.0",
        media_id="audio:123",
        payload_type="marker",
        extent_type="time",
        time=[0.1, 0.5],
        description="onset",
    )
    initial_id = ann.id

    # Verify idempotency
    assert ensure_annotation_id(ann) == initial_id
    assert validate_annotation_id(ann) is True

    # Mutate payload and verify failure when validate_annotation_id checks the existing ID
    ann.payload.description = "modified_onset"
    with pytest.raises(BoppValidationError, match="Annotation ID mismatch"):
        validate_annotation_id(ann)


def test_validate_annotation_id_missing():
    ann = create(
        bopp_version="1.0",
        media_id="audio:123",
        payload_type="marker",
        extent_type="time",
        time=[0.1, 0.5],
        description="onset",
        generate_id=False,
    )
    assert validate_annotation_id(ann) is False


def test_create_with_parents():
    parent_id = str(uuid.uuid5(BOPP_NAMESPACE, "parent"))
    ann = create(
        bopp_version="1.0",
        media_id="audio:123",
        payload_type="marker",
        extent_type="time",
        time=[0.1],
        description="onset",
        parents=[parent_id],
    )
    assert getattr(ann, "parents", None) == [parent_id]


def test_create_invalid_payload_type():
    with pytest.raises(BoppRegistryError, match="Unrecognized payload type"):
        create(
            bopp_version="1.0", media_id="audio:123", payload_type="non_existent_type"
        )


def test_create_invalid_extent_type():
    with pytest.raises(BoppRegistryError, match="Unrecognized extent type"):
        create(
            bopp_version="1.0",
            media_id="audio:123",
            payload_type="marker",
            extent_type="non_existent_extent",
            time=[0.1],
            description="onset",
        )


def test_create_invalid_confidence_type():
    with pytest.raises(BoppRegistryError, match="Unrecognized confidence type"):
        create(
            bopp_version="1.0",
            media_id="audio:123",
            payload_type="marker",
            confidence_type="non_existent_conf",
            description="onset",
        )


def test_create_unconsumed_kwargs():
    with pytest.raises(BoppArgumentError, match="Unconsumed keyword arguments"):
        create(
            bopp_version="1.0",
            media_id="audio:123",
            payload_type="marker",
            description="onset",
            unused_param="invalid",
        )


def test_create_mismatched_array_lengths():
    with pytest.raises(BoppArrayError, match="Length mismatch"):
        create(
            bopp_version="1.0",
            media_id="audio:123",
            payload_type="beat",
            extent_type="time",
            time=[0.1, 0.5],
            value=[1],
        )


def test_validate_struct():
    ann = create(
        bopp_version="1.0",
        media_id="audio:123",
        payload_type="marker",
        extent_type="time",
        time=[0.1],
        description="onset",
        sandbox={"experiment_id": "exp-42"},
    )
    assert validate(ann) is True


def test_validate_dict():
    data = {
        "bopp_version": "1.0",
        "media_id": "audio:123",
        "payload": {"payload_type": "marker", "description": "onset"},
        "sandbox": {"experiment_id": "exp-42"},
    }
    assert validate(data, target_type=Annotation) is True


def test_validate_missing_target_type():
    with pytest.raises(BoppArgumentError, match="target_type must be provided"):
        validate({"media_id": "123"})


def test_validate_invalid_data():
    invalid_data = {
        "bopp_version": "v1",
        "media_id": "audio:123",
        "payload": {"payload_type": "marker", "description": 123},
    }
    with pytest.raises(BoppValidationError, match="Validation failed"):
        validate(invalid_data, target_type=Annotation)


def test_repr_mimebundle():
    ann = create(
        bopp_version="1.0",
        media_id="audio:repr_test",
        payload_type="marker",
        extent_type="time",
        time=[0.25, 0.75],
        description="onset",
    )

    bundle = ann._repr_mimebundle_()
    assert isinstance(bundle, dict)
    mime_type = "application/vnd.bopp+msgpack"
    assert mime_type in bundle

    encoded_str = bundle[mime_type]
    assert isinstance(encoded_str, str)

    raw_bytes = base64.b64decode(encoded_str.encode("ascii"))
    decoded_ann = msgspec.msgpack.decode(raw_bytes, type=Annotation)
    assert decoded_ann == ann

    # Check that invocation with include and exclude succeeds
    bundle_filtered = ann._repr_mimebundle_(include=["text/plain"], exclude=[mime_type])
    assert "text/plain" in bundle_filtered
    assert mime_type not in bundle_filtered


def test_grouping_without_labels():
    grouping = Grouping(
        name="sections", ids=[0, 1, 0, 1, 2], disjoint=False, exhaustive=False
    )
    assert grouping.name == "sections"
    assert grouping.ids == [0, 1, 0, 1, 2]
    assert grouping.labels is msgspec.UNSET


def test_grouping_valid_bijective_labels():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        grouping = Grouping(
            name="sections",
            ids=[0, 1, 0, 2],
            labels={"verse": 0, "chorus": 1, "bridge": 2},
            disjoint=False,
            exhaustive=False,
        )
    assert grouping.labels == {"verse": 0, "chorus": 1, "bridge": 2}


def test_grouping_negative_ids_allowed_unmapped():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        grouping = Grouping(
            name="sections",
            ids=[-1, 0, -1, 1],
            labels={"verse": 0, "chorus": 1},
            disjoint=False,
            exhaustive=False,
        )
    assert grouping.ids == [-1, 0, -1, 1]


def test_grouping_warns_unmapped_non_negative_ids():
    with pytest.warns(
        UserWarning,
        match="contains non-negative group IDs not included in label mapping: \\[2\\]",
    ):
        Grouping(
            name="sections",
            ids=[0, 1, 2],
            labels={"verse": 0, "chorus": 1},
            disjoint=False,
            exhaustive=False,
        )


def test_grouping_duplicate_id_values_raises():
    with pytest.raises(
        BoppValidationError,
        match="Grouping assigns two or more labels to the same group identifier",
    ):
        Grouping(
            name="sections",
            ids=[0, 0],
            labels={"verse": 0, "chorus": 0},
            disjoint=False,
            exhaustive=False,
        )


def test_grouping_non_list_ids_ignored_in_root_lengths():
    class CustomGrouping(msgspec.Struct):
        name: str
        ids: Any = None

    class CustomAnnotation(BoppBase):
        media_id: str
        payload: BeatPositionPayload
        groupings: list[Any]

    ann = CustomAnnotation(
        media_id="audio:1",
        payload=BeatPositionPayload(value=[1, 2]),
        groupings=[CustomGrouping(name="test", ids=None)],
    )
    assert ann.media_id == "audio:1"


def test_grouping_with_labels_and_none_or_unset_ids():
    class GroupingWithoutIds(GroupingBase):
        name: str
        labels: dict[str, int]
        ids: Any = None

    g_none = GroupingWithoutIds(name="test", labels={"a": 0}, ids=None)
    assert g_none.labels == {"a": 0}

    g_unset = GroupingWithoutIds(name="test", labels={"a": 0}, ids=msgspec.UNSET)
    assert g_unset.labels == {"a": 0}


def test_duplicate_grouping_names_raises():
    with pytest.raises(
        BoppValidationError,
        match="Annotation contains multiple groupings with the same name: 'sections'",
    ):
        Annotation(
            media_id="audio:1",
            bopp_version="1.0",
            metadata=HumanAnnotationMetadata(annotator_id="user_1", tool="manual"),
            payload=MarkerPayload(description="test"),
            groupings=[
                Grouping(name="sections", ids=[0, 1], disjoint=False, exhaustive=False),
                Grouping(name="sections", ids=[1, 0], disjoint=False, exhaustive=False),
            ],
        )


def test_create_with_metadata_and_groupings():
    # 1. metadata_type + kwargs
    ann1 = create(
        media_id="audio:1",
        payload_type="marker",
        metadata_type="human",
        annotator_id="user_1",
        tool="sonic-visualiser",
        description="beats",
        groupings=[
            Grouping(name="beats", ids=[0, 1], disjoint=False, exhaustive=False)
        ],
    )
    assert isinstance(ann1.metadata, HumanAnnotationMetadata)
    assert ann1.metadata.annotator_id == "user_1"
    assert ann1.metadata.tool == "sonic-visualiser"
    assert len(ann1.groupings) == 1
    assert ann1.groupings[0].name == "beats"

    # 2. metadata as dict + groupings as list of dicts
    ann2 = create(
        media_id="audio:1",
        payload_type="marker",
        metadata={
            "metadata_type": "human",
            "annotator_id": "user_2",
            "tool": "audacity",
        },
        groupings=[{"name": "sections", "ids": [0, 1], "labels": {"a": 0, "b": 1}}],
        description="sections",
    )
    assert isinstance(ann2.metadata, HumanAnnotationMetadata)
    assert ann2.metadata.annotator_id == "user_2"
    assert isinstance(ann2.groupings[0], Grouping)
    assert ann2.groupings[0].name == "sections"

    # 3. metadata as struct instance
    ann3 = create(
        media_id="audio:1",
        payload_type="marker",
        metadata=HumanAnnotationMetadata(annotator_id="user_3", tool="manual"),
        description="manual",
    )
    assert ann3.metadata.annotator_id == "user_3"


def test_create_metadata_errors():
    with pytest.raises(
        BoppArgumentError, match="Cannot specify both 'metadata' and 'metadata_type'"
    ):
        create(
            media_id="audio:1",
            payload_type="marker",
            metadata_type="human",
            metadata=HumanAnnotationMetadata(annotator_id="user_1", tool="manual"),
            description="test",
        )

    with pytest.raises(
        BoppRegistryError, match="Unrecognized metadata type: 'nonexistent'"
    ):
        create(
            media_id="audio:1",
            payload_type="marker",
            metadata_type="nonexistent",
            description="test",
        )

    with pytest.raises(
        BoppRegistryError, match="Unrecognized metadata type: 'bad_type'"
    ):
        create(
            media_id="audio:1",
            payload_type="marker",
            metadata={"metadata_type": "bad_type"},
            description="test",
        )


def test_create_marker_payload_without_extent():
    ann = create(
        bopp_version="1.0",
        media_id="audio:global_marker",
        payload_type="marker",
        description="global_event",
    )
    assert ann.payload.description == "global_event"
    assert ann.extent is msgspec.UNSET
    assert validate(ann) is True


def test_create_chord_unicode_accidentals():
    ann = create(
        media_id="audio:chord_unicode",
        payload_type="chord",
        extent_type="time_interval",
        time=[0.0, 1.0, 2.0, 3.0, 4.0],
        duration=[1.0, 1.0, 1.0, 1.0, 1.0],
        value=["C♯:maj", "D♭:min", "F𝄪:maj7", "B𝄫:dim", "A:min(♮7)"],
    )
    assert validate(ann) is True

    # Invalid chord should raise validation error
    chord_kwargs = {
        "media_id": "audio:chord_invalid",
        "payload_type": "chord",
        "extent_type": "time_interval",
        "time": [0.0],
        "duration": [1.0],
        "value": ["H:invalid"],
    }
    with pytest.raises(BoppValidationError):
        create(**chord_kwargs)
    bad_chord = create(validate=False, **chord_kwargs)
    with pytest.raises(BoppValidationError):
        validate(bad_chord)


def test_create_key_mode_unicode_accidentals():
    ann = create(
        media_id="audio:key_unicode",
        payload_type="key_mode",
        extent_type="time_interval",
        time=[0.0, 1.0, 2.0, 3.0],
        duration=[1.0, 1.0, 1.0, 1.0],
        value=["C♯:minor", "D♭:dorian", "F𝄪:lydian", "B𝄫:mixolydian"],
    )
    assert validate(ann) is True

    # Invalid key mode
    key_kwargs = {
        "media_id": "audio:key_invalid",
        "payload_type": "key_mode",
        "extent_type": "time_interval",
        "time": [0.0],
        "duration": [1.0],
        "value": ["InvalidKey"],
    }
    with pytest.raises(BoppValidationError):
        create(**key_kwargs)
    bad_key = create(validate=False, **key_kwargs)
    with pytest.raises(BoppValidationError):
        validate(bad_key)


def test_create_note_payload():
    ann = create(
        media_id="audio:note_spn",
        payload_type="note",
        extent_type="time",
        time=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        value=["C4", "A4", "C♯4", "E♭3", "F𝄪5", "B𝄫2", "D♮4", "C-1"],
    )
    assert validate(ann) is True

    # Invalid SPN notes
    note1_kwargs = {
        "media_id": "audio:note_invalid",
        "payload_type": "note",
        "extent_type": "time",
        "time": [0.0],
        "value": ["H4"],
    }
    with pytest.raises(BoppValidationError):
        create(**note1_kwargs)
    bad_note1 = create(validate=False, **note1_kwargs)
    with pytest.raises(BoppValidationError):
        validate(bad_note1)

    note2_kwargs = {
        "media_id": "audio:note_invalid",
        "payload_type": "note",
        "extent_type": "time",
        "time": [0.0],
        "value": ["C"],  # missing octave
    }
    with pytest.raises(BoppValidationError):
        create(**note2_kwargs)
    bad_note2 = create(validate=False, **note2_kwargs)
    with pytest.raises(BoppValidationError):
        validate(bad_note2)


def test_create_lyrics_payload():
    # Valid BCP 47 language tags
    for lang in ("en", "en-US", "es-419", "zh-Hans", "und"):
        ann = create(
            media_id="audio:lyrics",
            payload_type="lyrics",
            extent_type="time",
            time=[0.1],
            value=["hello"],
            language=lang,
        )
        assert ann.payload.language == lang
        assert validate(ann) is True

    # Missing mandatory language
    with pytest.raises(BoppArgumentError):
        create(
            media_id="audio:lyrics",
            payload_type="lyrics",
            extent_type="time",
            time=[0.1],
            value=["hello"],
        )

    # Invalid BCP 47 tags
    for invalid_lang in ("123", "en_US", "e"):
        lyrics_kwargs = {
            "media_id": "audio:lyrics",
            "payload_type": "lyrics",
            "extent_type": "time",
            "time": [0.1],
            "value": ["hello"],
            "language": invalid_lang,
        }
        with pytest.raises(BoppValidationError):
            create(**lyrics_kwargs)
        bad_lyrics = create(validate=False, **lyrics_kwargs)
        with pytest.raises(BoppValidationError):
            validate(bad_lyrics)


def test_create_frequency_hz_payload():
    # Frequency with value alone
    ann = create(
        media_id="audio:freq",
        payload_type="frequency_hz",
        extent_type="time",
        time=[0.1, 0.2],
        value=[440.0, 880.0],
    )
    assert ann.payload.voiced is msgspec.UNSET
    assert validate(ann) is True

    # Frequency with voiced boolean vector
    ann_voiced = create(
        media_id="audio:freq_voiced",
        payload_type="frequency_hz",
        extent_type="time",
        time=[0.1, 0.2],
        value=[440.0, 0.0],
        voiced=[True, False],
    )
    assert ann_voiced.payload.voiced == [True, False]
    assert validate(ann_voiced) is True

    # Mismatched voiced length raises BoppArrayError
    with pytest.raises(BoppArrayError):
        create(
            media_id="audio:freq_mismatch",
            payload_type="frequency_hz",
            extent_type="time",
            time=[0.1, 0.2],
            value=[440.0, 880.0],
            voiced=[True],
        )


def test_create_object_payload_with_optional_description():
    # Without description
    ann = create(
        media_id="audio:obj",
        payload_type="object",
        extent_type="time",
        time=[0.1],
        value=[{"feature": 1}],
    )
    assert ann.payload.description is msgspec.UNSET
    assert validate(ann) is True

    # With description
    ann_desc = create(
        media_id="audio:obj_desc",
        payload_type="object",
        extent_type="time",
        time=[0.1],
        value=[{"feature": 1}],
        description="spectral features",
    )
    assert ann_desc.payload.description == "spectral features"
    assert validate(ann_desc) is True


def test_create_tag_payload():
    ann = create(
        media_id="audio:tag",
        payload_type="tag",
        extent_type="time",
        time=[0.1, 0.5],
        value=["rock", "guitar"],
    )
    assert ann.payload.value == ["rock", "guitar"]
    assert validate(ann) is True


def test_create_agreement_confidence():
    ann = create(
        media_id="audio:agreement",
        payload_type="tag",
        extent_type="time",
        time=[0.1, 0.5],
        value=["vocal", "speech"],
        confidence_type="agreement",
        confidence=[0.8, 1.0],
        num_annotators=[5, 5],
        num_annotators_common=5,
    )
    assert ann.confidence is not None
    assert ann.confidence.__struct_config__.tag == "agreement"
    assert ann.confidence.confidence == [0.8, 1.0]
    assert ann.confidence.num_annotators == [5, 5]
    assert ann.confidence.num_annotators_common == 5
    assert validate(ann) is True

    # Array length mismatch between confidence and num_annotators
    with pytest.raises(BoppArrayError):
        create(
            media_id="audio:agreement_err",
            payload_type="tag",
            extent_type="time",
            time=[0.1, 0.5],
            value=["vocal", "speech"],
            confidence_type="agreement",
            confidence=[0.8, 1.0],
            num_annotators=[5],
        )


def test_create_relation_payload():
    ann = create(
        media_id="audio:relation",
        payload_type="relation",
        performance_id="perf:100",
        value=["work:1", "work:2"],
        relation=["cover", "quote"],
        extent_type="time",
        time=[0.0, 10.0],
    )
    assert ann.payload.__struct_config__.tag == "relation"
    assert ann.payload.performance_id == "perf:100"
    assert ann.payload.value == ["work:1", "work:2"]
    assert ann.payload.relation == ["cover", "quote"]
    assert validate(ann) is True

    # Array length mismatch between value and relation
    with pytest.raises(BoppArrayError):
        create(
            media_id="audio:relation_err",
            payload_type="relation",
            performance_id="perf:100",
            value=["work:1", "work:2"],
            relation=["cover"],
            extent_type="time",
            time=[0.0, 10.0],
        )


def test_create_with_types():
    ann = create(
        media_id="audio:types",
        payload_type="tag",
        value=["rock"],
        extent_type="time",
        time=[1.0],
        confidence_type="likelihood",
        confidence=[0.95],
        metadata_type="human",
        annotator_id="h1",
        tool="manual",
    )
    assert ann.payload.__struct_config__.tag == "tag"
    assert ann.extent.__struct_config__.tag == "time"
    assert ann.confidence.__struct_config__.tag == "likelihood"
    assert ann.metadata.__struct_config__.tag == "human"
    assert validate(ann) is True


def test_create_missing_payload_type():
    with pytest.raises(TypeError, match="payload_type"):
        create(media_id="audio:missing")  # type: ignore[call-arg]


def test_010_strictness_and_invariants():
    import bopp
    from bopp.models.v1.payload.tag import TagPayload

    # 1. Top-level API exports
    for attr in (
        "AnnotationDataFrame",
        "to_dataframe",
        "from_dataframe",
        "load_bopp_json",
        "save_bopp_json",
        "load_bopp_csv",
        "save_bopp_csv",
        "load_bopp_msgpack",
        "save_bopp_msgpack",
    ):
        assert hasattr(bopp, attr)

    # 2. additionalProperties / forbid_unknown_fields across structs
    with pytest.raises(msgspec.ValidationError):
        msgspec.json.decode(
            b'{"payload_type": "tag", "value": ["a"], "unknown_key": 1}',
            type=TagPayload,
        )
    with pytest.raises(BoppValidationError):
        validate(
            {
                "media_id": "audio:1",
                "bopp_version": "1.0",
                "payload": {"payload_type": "tag", "value": ["a"]},
                "extra": 123,
            },
            Annotation,
        )

    # 3. parents must be valid UUIDv5
    with pytest.raises(BoppValidationError):
        create(
            media_id="audio:1",
            payload_type="tag",
            value=["a"],
            parents=[str(uuid.uuid4())],
        )

    # 4. Pickup beats (0) are valid
    pickup = create(
        media_id="audio:beats",
        payload_type="beat",
        extent_type="time",
        time=[0.2, 0.7, 1.2],
        value=[0, 1, 2],
    )
    assert pickup.payload.value == [0, 1, 2]
    assert validate(pickup) is True

    # 5. Invariant bounds: freq_min > freq_max and min_* > max_*
    with pytest.raises(BoppValidationError):
        create(
            media_id="audio:tf",
            payload_type="tag",
            extent_type="time_frequency_box",
            time=[0.0],
            duration=[1.0],
            freq_min=[500.0],
            freq_max=[100.0],
            value=["x"],
        )
    with pytest.raises(BoppValidationError):
        create(
            media_id="audio:bounds",
            payload_type="tag",
            extent_type="time",
            time=[1.0],
            min_time=5.0,
            max_time=1.0,
            value=["x"],
        )

    # 6. marker + time_uniform (no columnar fields) is rejected
    with pytest.raises((BoppValidationError, ValueError)):
        create(
            media_id="audio:marker_tu",
            payload_type="marker",
            description="cue",
            extent_type="time_uniform",
            start_time=0.0,
            sampling_period=0.1,
        )

    # 7. __len__ across columnar, marker+extent, and extentless
    assert len(pickup) == 3
    ann_marker_time = create(
        media_id="audio:m",
        payload_type="marker",
        description="cue",
        extent_type="time",
        time=[1.0, 2.0],
    )
    assert len(ann_marker_time) == 2
    ann_marker_only = create(
        media_id="audio:m_only",
        payload_type="marker",
        description="cue",
    )
    assert len(ann_marker_only) == 0
    ann_tag_only = create(
        media_id="audio:tag_only",
        payload_type="tag",
        value=["a", "b"],
    )
    assert len(ann_tag_only) == 2

    # 8. ext.json is open (forbid_unknown_fields=False), object.json is closed
    from bopp.models.v1.payload.ext import ExtensionPayload
    from bopp.models.v1.payload.object import ObjectPayload

    ext_decoded = msgspec.json.decode(
        b'{"payload_type": "ext", "ext_schema": "https://example.com/x", "value": [1], "extra_meta": 42}',
        type=ExtensionPayload,
    )
    assert ext_decoded.ext_schema == "https://example.com/x"
    with pytest.raises(msgspec.ValidationError):
        msgspec.json.decode(
            b'{"payload_type": "object", "value": [{"free_key": 1}], "extra": 2}',
            type=ObjectPayload,
        )
    obj_valid = msgspec.json.decode(
        b'{"payload_type": "object", "value": [{"free_key": 1}]}',
        type=ObjectPayload,
    )
    assert obj_valid.value == [{"free_key": 1}]

    # 9. __len__ groupings fallback when payload/extent/confidence have no columns
    ann_marker_grp = Annotation(
        media_id="audio:mg",
        bopp_version="1.0",
        payload=MarkerPayload(description="cue"),
        groupings=[Grouping(name="g", ids=[0, 1], disjoint=False, exhaustive=False)],
    )
    assert len(ann_marker_grp) == 2
    ann_empty_grps = Annotation(
        media_id="audio:eg",
        bopp_version="1.0",
        payload=MarkerPayload(description="cue"),
        groupings=[],
    )
    assert len(ann_empty_grps) == 0

    # 10. _repr_mimebundle_ excluding text/plain
    bundle_no_text = pickup._repr_mimebundle_(exclude=["text/plain"])
    assert "text/plain" not in bundle_no_text
    assert "application/vnd.bopp+msgpack" in bundle_no_text

    # 11. Malformed bound / freq types with validate=False do not crash __post_init__
    bad_bounds = create(
        media_id="audio:bad_bounds",
        payload_type="tag",
        extent_type="time",
        time=[1.0],
        min_time="bad",
        max_time=1.0,
        value=["x"],
        validate=False,
    )
    with pytest.raises(BoppValidationError):
        validate(bad_bounds)

    bad_freq_types = create(
        media_id="audio:bad_tf",
        payload_type="tag",
        extent_type="time_frequency_box",
        time=[0.0],
        duration=[1.0],
        freq_min=["bad"],
        freq_max=[100.0],
        value=["x"],
        validate=False,
    )
    with pytest.raises(BoppValidationError):
        validate(bad_freq_types)


def test_audit_core_and_readme_fixes():
    import re
    from pathlib import Path

    import bopp

    # 1. Non-finite floats rejected globally (extent, payload, metadata, sandbox, tuples, dicts)
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(BoppValidationError, match="Non-finite float"):
            create(
                media_id="track:nf",
                payload_type="tag",
                extent_type="time",
                time=[bad],
                value=["a"],
            )
        with pytest.raises(BoppValidationError, match="Non-finite float"):
            create(
                media_id="track:nf",
                payload_type="mood_thayer",
                valence=[bad],
                arousal=[0.0],
            )
        with pytest.raises(BoppValidationError, match="Non-finite float"):
            bopp.create_sandbox(x=bad)
        with pytest.raises(BoppValidationError, match="Non-finite float"):
            bopp.create_metadata(
                "algorithm", algorithm_id="a", version="1", parameters={"k": [1, bad]}
            )
        with pytest.raises(BoppValidationError, match="Non-finite float"):
            validate(
                {"time": [bad], "disjoint": False, "exhaustive": False},
                bopp.get_extent_class("time"),
            )

    # Huge finite floats whose sum overflows to inf still pass finite check; adding real inf fails
    huge_ok = create(
        media_id="track:huge",
        payload_type="tag",
        extent_type="time",
        time=[1e308, 1e308],
        value=["a", "b"],
    )
    assert validate(huge_ok) is True
    with pytest.raises(BoppValidationError, match="Non-finite float"):
        create(
            media_id="track:huge_inf",
            payload_type="tag",
            extent_type="time",
            time=[1e308, 1e308, float("inf")],
            value=["a", "b", "c"],
        )

    # Nested tuple and mixed list with non-finite float inside sandbox
    with pytest.raises(BoppValidationError, match="Non-finite float"):
        bopp.create_sandbox(nested=(1, float("nan")))
    with pytest.raises(BoppValidationError, match="Non-finite float"):
        bopp.create_sandbox(mixed=[1, {"bad": float("nan")}])

    # 2. create_grouping enforces msgspec schema validation
    with pytest.raises(BoppValidationError, match="Failed to create Grouping"):
        bopp.create_grouping("bad", ids=[0], labels={"a": "not_an_int"})  # type: ignore[dict-item]

    # 3. append(inplace=True, validate=False) does not mutate grouping labels on error
    a_mut = create(
        media_id="track:mut",
        payload_type="tag",
        extent_type="time",
        time=[0.0],
        value=["a"],
        grouping=bopp.create_grouping("sec", ids=[0], labels={"intro": 0}),
        min_time=0.0,
        max_time=10.0,
    )
    with pytest.raises(TypeError):
        a_mut.append(time="bad", value="b", sec="new_label", inplace=True)
    assert a_mut.groupings[0].labels == {"intro": 0}
    assert a_mut.groupings[0].ids == [0]

    # 4. extend on MarkerPayload updates bounds, records count, and accepts DataFrames
    m1 = create(
        media_id="track:mk",
        payload_type="marker",
        description="onset",
        extent_type="time",
        time=[1.0],
        max_time=1.5,
    )
    m2 = create(
        media_id="track:mk",
        payload_type="marker",
        description="onset",
        extent_type="time",
        time=[5.0],
    )
    m3 = bopp.extend(m1, m2, update_bounds=True, validate=True)
    assert m3.extent.time == [1.0, 5.0]
    assert m3.extent.max_time == 5.0
    assert m3.metadata.parameters == {"count": 1}

    m3_seq = bopp.extend(m1, [{"time": 2.0}], validate=True)
    assert m3_seq.extent.time == [1.0, 2.0]

    df2 = bopp.to_dataframe(m2).df
    m4 = bopp.extend(m1, df2, update_bounds=True)
    assert m4.extent.time == [1.0, 5.0]
    assert m4.extent.max_time == 5.0

    # 5. extend(ann, ann) deduplicates parent IDs and warns when extending with ID-less annotation
    a_dup = create(
        media_id="track:dup",
        payload_type="tag",
        extent_type="time",
        time=[1.0],
        value=["a"],
    )
    a_dup2 = bopp.extend(a_dup, a_dup)
    assert a_dup2.parents == [a_dup.id]

    a_noid = create(
        media_id="track:dup",
        payload_type="tag",
        extent_type="time",
        time=[2.0],
        value=["b"],
        generate_id=False,
    )
    with pytest.warns(UserWarning, match="Extending with an annotation with no ID"):
        a_ext_noid = bopp.extend(a_dup, a_noid)
    assert a_ext_noid.parents == [a_dup.id]

    # 6. All JSON examples in README.md are valid BOPP annotations
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(
        encoding="utf-8"
    )
    json_blocks = list(re.finditer(r"```json\n(.*?)\n```", readme, re.DOTALL))
    assert len(json_blocks) >= 6
    for match in json_blocks:
        loaded = bopp.load_bopp_json(match.group(1).encode("utf-8"))
        assert validate(loaded) is True
