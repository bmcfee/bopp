from __future__ import annotations

import importlib
import importlib.metadata
import types
import warnings
from collections.abc import Iterator, MutableMapping
from typing import TYPE_CHECKING, Any, cast, get_origin

import msgspec

from ._version import get_current_schema_version
from .exceptions import BoppRegistryError
from .registries import get_registry

if TYPE_CHECKING:
    from .base import BoppBase

__all__ = [
    "ExtensionRegistry",
    "get_extensions",
    "reset_extensions",
    "resolve_extensions",
    "update_extensions",
]


class ExtensionRegistry(MutableMapping[str, type[Any]]):
    """
    Registry for BOPP extension payload schemas with lazy on-demand loading.

    Stores entry point representations and resolves the underlying schema types
    only when accessed.

    Notes
    -----
    Target Type Guidelines & Recommendations:

    Target types registered for extension payloads should be either standard Python
    built-in types (e.g., primitives, dictionaries, tuples) or `msgspec.Struct` subclasses.
    Using `msgspec.Struct` is strongly recommended for several key reasons:

    1. Serialization Equivalence:
       Annotation IDs are deterministic UUIDv5 hashes computed from canonical byte
       serialization. Both validation and serialization pipelines convert instances
       back and forth between target types and built-in primitives. Using `msgspec.Struct`
       ensures that the serialized representation is identical whether the extension
       schema is registered and resolved in the current environment, or remains as raw
       built-in dicts/primitives.

    2. Strict Conversion and Canonical Numeric Equivalence:
       Extension conversion runs with `strict=True` to prevent implicit coercions
       (such as string-to-numeric or float-to-int truncation). However, `msgspec`
       permits lossless integer-to-float promotion even under strict mode (e.g.,
       `42` is converted to `42.0`). Because integer and floating-point encodings
       produce different serialized bytes, authors must ensure that numeric values
       in serialized payload data strictly adhere to the expected canonical schema
       types (e.g., using floats where float fields are defined) to maintain identical
       hash calculation across environments.

    3. Unknown Fields Handling:
       Extension authors are recommended to configure structs with `forbid_unknown_fields=True`
       (e.g., `class MyObservation(msgspec.Struct, forbid_unknown_fields=True): ...`).
       This ensures unexpected fields trigger immediate validation errors rather than
       being silently discarded, which would corrupt the payload and produce hash mismatches.

    4. Default Values Considerations:
       Default values on extension struct fields should be used carefully. If an optional
       field has a default value on the struct, missing fields in serialized data will be
       populated upon conversion. Unless designed intentionally, this can introduce values
       that change the canonical re-serialized byte output. Authors should ensure payload
       data on the wire either fully specifies fields or that structs are configured to
       preserve exact wire semantics (e.g. using `omit_defaults=True`).
    """

    def __init__(self) -> None:
        self._raw_entries: dict[str, Any] = {}
        self._resolved: dict[str, type[Any]] = {}
        self._conflicts: dict[str, list[Any]] = {}

    def register_entry(self, name: str, entry: Any) -> None:
        """
        Register an entry point or loader for an extension schema name.

        Parameters
        ----------
        name : str
            Extension schema identifier URI or name.
        entry : Any
            The importlib metadata entry point or lazy loader spec.
        """
        self._raw_entries[name] = entry
        self._resolved.pop(name, None)
        self._conflicts.pop(name, None)

    def mark_conflict(self, name: str, conflicting_entry: Any) -> None:
        """
        Mark an extension schema name as having conflicting registrations.

        Parameters
        ----------
        name : str
            Extension schema identifier URI or name.
        conflicting_entry : Any
            The conflicting entry point or loader spec.
        """
        if name not in self._conflicts:
            initial_entry = self._raw_entries.get(name)
            self._conflicts[name] = [initial_entry] if initial_entry is not None else []
        new_val = getattr(conflicting_entry, "value", conflicting_entry)
        existing_vals = [getattr(e, "value", e) for e in self._conflicts[name]]
        if new_val not in existing_vals:
            self._conflicts[name].append(conflicting_entry)

    def __getitem__(self, key: str) -> type[Any]:
        if key in self._conflicts:
            entries = self._conflicts[key]
            entry_strs = [getattr(e, "value", str(e)) for e in entries]
            raise BoppRegistryError(
                f"Conflicting extension registrations detected for schema '{key}': {entry_strs}. "
                "Resolve the conflict by specifying a single implementation."
            )

        if key in self._resolved:
            return self._resolved[key]

        if key not in self._raw_entries:
            raise KeyError(key)

        entry = self._raw_entries[key]
        resolved_obj: Any
        if isinstance(entry, (type, types.UnionType)) or get_origin(entry) is not None:
            resolved_obj = entry
        elif hasattr(entry, "load") and callable(entry.load):
            resolved_obj = entry.load()
        elif isinstance(entry, str):
            if ":" in entry:
                mod_name, attr_name = entry.split(":", 1)
                mod = importlib.import_module(mod_name)
                resolved_obj = getattr(mod, attr_name)
            else:
                resolved_obj = importlib.import_module(entry)
        else:
            resolved_obj = entry

        if not (
            isinstance(resolved_obj, (type, types.UnionType))
            or get_origin(resolved_obj) is not None
        ):
            raise TypeError(
                f"Resolved extension for '{key}' must be a type, got {type(resolved_obj).__name__}"
            )

        resolved_type = cast(type[Any], resolved_obj)
        self._resolved[key] = resolved_type
        return resolved_type

    def __setitem__(self, key: str, value: type[Any]) -> None:
        if not (
            isinstance(value, (type, types.UnionType))
            or get_origin(value) is not None
        ):
            raise TypeError(
                f"Extension for '{key}' must be a type, got {type(value).__name__}"
            )
        self._raw_entries[key] = value
        self._resolved[key] = value
        self._conflicts.pop(key, None)

    def __delitem__(self, key: str) -> None:
        del self._raw_entries[key]
        self._resolved.pop(key, None)
        self._conflicts.pop(key, None)

    def __contains__(self, key: object) -> bool:
        return key in self._raw_entries

    def __iter__(self) -> Iterator[str]:
        return iter(self._raw_entries)

    def __len__(self) -> int:
        return len(self._raw_entries)

    def clear(self) -> None:
        """Clear all registered, resolved, and conflicting extension entries."""
        self._raw_entries.clear()
        self._resolved.clear()
        self._conflicts.clear()


REGISTRY = ExtensionRegistry()
_INITIALIZED: bool = False


def update_extensions() -> None:
    """
    Discover and register installed entry points under group 'bopp_extension'.

    Warns if multiple installed packages register conflicting extension schemas
    under the same identifier.
    """
    global _INITIALIZED
    eps = importlib.metadata.entry_points(group="bopp_extension")
    for ep in eps:
        if ep.name in REGISTRY:
            existing = REGISTRY._raw_entries[ep.name]
            existing_val = getattr(existing, "value", existing)
            new_val = getattr(ep, "value", ep)
            if existing_val != new_val:
                REGISTRY.mark_conflict(ep.name, ep)
                warnings.warn(
                    f"Conflict for extension '{ep.name}': already registered as "
                    f"'{existing_val}', ignoring conflicting registration '{new_val}'.",
                    UserWarning,
                    stacklevel=2,
                )
            continue
        REGISTRY.register_entry(ep.name, ep)
    _INITIALIZED = True


def reset_extensions() -> None:
    """Clear all registered extensions and re-run entry point discovery."""
    global _INITIALIZED
    REGISTRY.clear()
    _INITIALIZED = False
    update_extensions()


def get_extensions() -> ExtensionRegistry:
    """
    Retrieve the global extension registry, discovering extensions if needed.

    Returns
    -------
    ExtensionRegistry
        Mutable mapping of schema identifiers to extension types.
    """
    if not _INITIALIZED:
        update_extensions()
    return REGISTRY


def resolve_extensions(
    ann: BoppBase,
    *,
    allow_missing: bool = True,
) -> None:
    """
    Apply registered schema extensions to the payload of an annotation.

    Converts raw payload item mappings or primitives into their registered target types
    (typically `msgspec.Struct` models) using strict validation (`strict=True`).

    Parameters
    ----------
    ann : BoppBase
        The Annotation struct instance containing an extension payload.
    allow_missing : bool, default True
        If True, issues a warning when an extension schema identifier is not
        found in the registry. If False, raises `BoppRegistryError`.

    Raises
    ------
    BoppRegistryError
        If `allow_missing` is False and the payload schema is not registered.
    msgspec.ValidationError
        If payload values fail validation against the extension schema.

    Notes
    -----
    Deterministic IDs and Round-Trip Validation:

    BOPP annotation IDs are deterministic UUIDv5 hashes of the serialized annotation
    content. Because saving and validation convert extension types back to canonical
    representations (built-in mappings/lists/scalars), validation before or after extension
    resolution is equivalent as long as the extension type's serialization and deserialization
    are strictly lossless and well-defined.

    Enforcing ``strict=True`` ensures that:

    1. Many implicit type coercions (such as string to float) are rejected. Lossless
       integer-to-float promotion remains permitted, so canonical wire types are still required.
    2. Data types remain predictable across environments that possess the extension schema
       and environments that leave payload items as raw dictionaries or primitives.
    """
    payload = getattr(ann, "payload", None)
    if payload is None or payload is msgspec.UNSET:
        return

    bopp_version = getattr(ann, "bopp_version", get_current_schema_version())
    extension_cls = get_registry(bopp_version)["PAYLOAD_TYPE_REGISTRY"]["ext"]
    if not isinstance(payload, extension_cls):
        return

    ext_schema = getattr(payload, "ext_schema", None)
    extensions = get_extensions()
    if not isinstance(ext_schema, str) or ext_schema not in extensions:
        if allow_missing:
            warnings.warn(
                f"No extension registered for schema '{ext_schema}'. Skipping validation.",
                UserWarning,
                stacklevel=2,
            )
            return
        raise BoppRegistryError(
            f"Extension schema '{ext_schema}' not found in registry."
        )

    extension_type = extensions[ext_schema]
    payload.value = msgspec.convert(payload.value, list[extension_type], strict=True)  # type: ignore[valid-type]
