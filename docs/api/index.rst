API
===

Core
----

.. automodule:: bopp.core
    :no-members:
.. currentmodule:: bopp.core
.. autosummary::
    :toctree: generated/
    :nosignatures:

    append
    compute_annotation_id
    create
    create_grouping
    create_metadata
    create_sandbox
    ensure_annotation_id
    extend
    validate
    validate_annotation_id

Input / Output
--------------

.. automodule:: bopp.io
   :no-members:
.. currentmodule:: bopp.io
.. autosummary::
   :toctree: generated/
   :nosignatures:

    load_bopp_json
    save_bopp_json
    load_bopp_msgpack
    save_bopp_msgpack
    load_bopp_csv
    save_bopp_csv

Transforms
----------

.. automodule:: bopp.transforms
    :no-members:
.. currentmodule:: bopp.transforms
.. autosummary::
    :toctree: generated/
    :nosignatures:

    filter_by
    shift
    sort
    to_pixels
    to_score_interval
    to_score_interval_float
    to_score_quarter
    to_score_quarter_float
    to_times
    to_uniform_times
    trim
    union

Evaluation
----------

.. automodule:: bopp.evaluation
    :no-members:
.. currentmodule:: bopp.evaluation
.. autosummary::
    :toctree: generated/
    :nosignatures:

    evaluate

Utilities
---------

.. automodule:: bopp.util
    :no-members:
.. currentmodule:: bopp.util
.. autosummary::
    :toctree: generated/
    :nosignatures:

    AnnotationDataFrame
    to_dataframe
    from_dataframe
    get_extent_bounds
    infer_extent_bounds
    is_disjoint
    is_exhaustive

Extensions
----------

.. automodule:: bopp.extensions
    :no-members:
.. currentmodule:: bopp.extensions
.. autosummary::
    :toctree: generated/
    :nosignatures:

    ExtensionRegistry
    get_extensions
    reset_extensions
    resolve_extensions
    update_extensions

Versioning & Base Classes
-------------------------

.. automodule:: bopp._version
    :no-members:
.. currentmodule:: bopp._version
.. autosummary::
    :toctree: generated/
    :nosignatures:

    get_current_schema_version
    get_registry_version

.. automodule:: bopp.base
    :no-members:
.. currentmodule:: bopp.base
.. autosummary::
    :toctree: generated/
    :nosignatures:

    BoppStruct
    BoppBase
    GroupingBase

Exceptions
----------

.. automodule:: bopp.exceptions
    :no-members:
.. currentmodule:: bopp.exceptions
.. autosummary::
    :toctree: generated/
    :nosignatures:

    BoppError
    BoppValidationError
    BoppArrayError
    BoppRegistryError
    BoppArgumentError
    BoppIOError

Registries
----------

.. automodule:: bopp.registries
    :no-members:
.. currentmodule:: bopp.registries
.. autosummary::
    :toctree: generated/
    :nosignatures:

    get_registry
    get_payload_class
    get_extent_class
    get_confidence_class
    get_metadata_class
    get_grouping_class
    get_annotation_class


Schema-generated objects
------------------------
.. automodule:: bopp.models
.. currentmodule:: bopp.models
.. autosummary::
   :toctree: generated/
   :nosignatures:
   :recursive:

   v1
