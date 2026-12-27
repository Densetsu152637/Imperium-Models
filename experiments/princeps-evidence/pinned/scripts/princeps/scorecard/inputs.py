"""Read versioned evaluation records without coercing invalid JSON values."""

import hashlib
import json
import re
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

MAX_JSON_INTEGER = (1 << 64) - 1
MAX_JSON_INTEGER_DIGITS = len(str(MAX_JSON_INTEGER))


class InvalidEvidence(ValueError):
    """An evaluation record violates the frozen protocol."""


def require(condition: bool, message: str) -> None:
    """Raise a protocol error when a required invariant is absent."""
    if not condition:
        raise InvalidEvidence(message)


def object_fields(
    value: object, fields: str, label: str
) -> dict[str, Any]:
    """Check the exact field set of a JSON record."""
    require(isinstance(value, dict), f"{label} must be an object")
    require(value.keys() == set(fields.split()), f"invalid fields in {label}")
    return value


def mapping(value: object, label: str) -> dict[str, Any]:
    """Read a JSON map with nonempty string keys."""
    require(isinstance(value, dict), f"{label} must be an object")
    for key in value:
        string(key, label)
    return value


def array(value: object, label: str) -> list[Any]:
    """Read a JSON array."""
    require(isinstance(value, list), f"{label} must be an array")
    return value


def string(value: object, label: str) -> str:
    """Read a nonempty JSON string."""
    require(isinstance(value, str) and bool(value.strip()), f"missing {label}")
    return value


def strings(value: object, label: str) -> tuple[str, ...]:
    """Read distinct ordered nonempty strings."""
    result = tuple(string(item, label) for item in array(value, label))
    require(len(result) == len(set(result)), f"duplicate {label}")
    return result


def integer(value: object, label: str, minimum: int = 0) -> int:
    """Read an integer that is at least the specified minimum."""
    require(type(value) is int and value >= minimum, f"invalid {label}")
    return value


def digest(value: object, label: str) -> str:
    """Read a lowercase SHA-256 fingerprint."""
    result = string(value, label)
    require(re.fullmatch(r"[0-9a-f]{64}", result) is not None, f"invalid {label}")
    return result


def timestamp(value: object, label: str) -> datetime:
    """Read a UTC timestamp with a Z suffix."""
    result = string(value, label)
    require(
        re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?Z", result)
        is not None,
        f"invalid UTC {label}",
    )
    try:
        return datetime.fromisoformat(result.replace("Z", "+00:00"))
    except ValueError as error:
        raise InvalidEvidence(f"invalid UTC {label}") from error


def money(value: object, label: str) -> Fraction:
    """Read nonnegative USD decimal strings as exact numbers."""
    result = string(value, label)
    require(
        re.fullmatch(r"[0-9]{1,18}(?:\.[0-9]{1,12})?", result) is not None,
        f"invalid {label}",
    )
    return Fraction(result)


def fingerprint(data: bytes) -> str:
    """Fingerprint the exact bytes of a sealed record."""
    return hashlib.sha256(data).hexdigest()


def commitment(record: object) -> str:
    """Fingerprint a source record using compact, sorted-key ASCII JSON."""
    encoded = json.dumps(
        record, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")
    return fingerprint(encoded)


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON object key")
    return result


def _reject_constant(value: str) -> None:
    raise InvalidEvidence(f"invalid JSON constant {value}")


def _reject_float(_token: str) -> None:
    raise InvalidEvidence("JSON floating-point numbers are invalid in scorecard evidence")


def _parse_int(token: str) -> int:
    magnitude = token.removeprefix("-")
    require(len(magnitude) <= MAX_JSON_INTEGER_DIGITS, "JSON integer exceeds 64-bit magnitude")
    value = int(token)
    require(abs(value) <= MAX_JSON_INTEGER, "JSON integer exceeds 64-bit magnitude")
    return value


def load_record(path: Path) -> tuple[object, str]:
    """Load a UTF-8 JSON record and fingerprint its original bytes."""
    data = path.read_bytes()
    return (
        json.loads(
            data,
            object_pairs_hook=_unique_fields,
            parse_float=_reject_float,
            parse_int=_parse_int,
            parse_constant=_reject_constant,
        ),
        fingerprint(data),
    )
