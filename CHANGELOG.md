# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

### Added
- Initial `0.1.0` release of `bopp` implementing BOPP Schema `1.0`.
- Strongly typed `msgspec.Struct` models and registries generated from JSON Schema 2020-12 definitions across 20 extent types, 14 payload types, 3 confidence types, 6 metadata types, and grouping layers.
- High-level authoring API (`create`, `create_metadata`, `create_grouping`, `create_sandbox`, `append`, `extend`, `validate`) with deterministic UUIDv5 annotation IDs and parent lineage tracking.
- Serialization and deserialization for MessagePack, JSON, and structured CSV with TOML frontmatter (`load_bopp_*`, `save_bopp_*`), plus DataFrame conversions (`to_dataframe`, `from_dataframe`) for Polars and Pandas/PyArrow.
- Functional annotation transforms (`trim`, `filter_by`, `sort`, `shift`, `union`, `to_times`, `to_uniform_times`, `to_pixels`, and rational/float score conversions).
- Evaluation adapter (`evaluate`) dispatching to `mir_eval` across onset, beat, tempo, key, chord, segmentation, hierarchy, transcription, melody, and multipitch tasks.
- Entry-point-based lazy extension schema registry (`bopp.extensions`).
