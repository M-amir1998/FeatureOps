"""Entity identity: ordered, typed key fields with an unambiguous encoding.

Canonical encoding (used as online-store key and in lineage):

    <type-code><byte-length>:<value> joined by '|'

e.g. ``("cust_1", 42)`` with key types ``(string, int64)`` encodes to
``s6:cust_1|i2:42``. The explicit length prefix makes field boundaries
unambiguous even if a value contains ``|`` or ``:``; the type code
distinguishes the string ``"42"`` from the integer ``42``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from featureops.errors import InvalidInputError
from featureops.paths import validate_identifier

KeyType = Literal["string", "int64"]
_TYPE_CODE = {"string": "s", "int64": "i"}
_CODE_TYPE = {v: k for k, v in _TYPE_CODE.items()}
MAX_KEY_STRING = 128
INT64_MIN, INT64_MAX = -(2**63), 2**63 - 1

KeyValue = str | int


class KeyField(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    dtype: KeyType = "string"

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        return validate_identifier(v, kind="entity key field")


class EntityDef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    keys: tuple[KeyField, ...] = Field(min_length=1, max_length=4)
    description: str = ""

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        return validate_identifier(v, kind="entity name")

    @model_validator(mode="after")
    def _unique(self) -> EntityDef:
        names = [k.name for k in self.keys]
        if len(set(names)) != len(names):
            raise ValueError("duplicate entity key field")
        return self

    @property
    def key_names(self) -> tuple[str, ...]:
        return tuple(k.name for k in self.keys)

    def validate_key(self, values: Sequence[object]) -> tuple[KeyValue, ...]:
        if len(values) != len(self.keys):
            raise InvalidInputError(
                f"entity {self.name} expects {len(self.keys)} key values, got {len(values)}"
            )
        out: list[KeyValue] = []
        for field, value in zip(self.keys, values, strict=True):
            out.append(_check_value(field, value))
        return tuple(out)

    def encode(self, values: Sequence[object]) -> str:
        return encode_entity_key(self, values)


def _check_value(field: KeyField, value: object) -> KeyValue:
    if value is None:
        raise InvalidInputError(f"entity key {field.name} must not be null")
    if field.dtype == "string":
        if not isinstance(value, str):
            raise InvalidInputError(f"entity key {field.name} must be a string")
        if not 1 <= len(value) <= MAX_KEY_STRING or not value.isprintable():
            raise InvalidInputError(f"entity key {field.name} must be 1..128 printable chars")
        return value
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidInputError(f"entity key {field.name} must be an int64")
    if not INT64_MIN <= value <= INT64_MAX:
        raise InvalidInputError(f"entity key {field.name} out of int64 range")
    return value


def encode_entity_key(entity: EntityDef, values: Sequence[object]) -> str:
    checked = entity.validate_key(values)
    parts = []
    for field, value in zip(entity.keys, checked, strict=True):
        text = str(value)
        parts.append(f"{_TYPE_CODE[field.dtype]}{len(text.encode('utf-8'))}:{text}")
    return "|".join(parts)


def decode_entity_key(entity: EntityDef, encoded: str) -> tuple[KeyValue, ...]:
    values: list[KeyValue] = []
    pos = 0
    raw = encoded.encode("utf-8")
    for idx, field in enumerate(entity.keys):
        if idx > 0:
            if raw[pos : pos + 1] != b"|":
                raise InvalidInputError("malformed entity key encoding")
            pos += 1
        code = raw[pos : pos + 1].decode()
        if _CODE_TYPE.get(code) != field.dtype:
            raise InvalidInputError("entity key type code mismatch")
        colon = raw.index(b":", pos)
        length = int(raw[pos + 1 : colon])
        text = raw[colon + 1 : colon + 1 + length].decode("utf-8")
        pos = colon + 1 + length
        values.append(text if field.dtype == "string" else int(text))
    if pos != len(raw):
        raise InvalidInputError("trailing data in entity key encoding")
    return entity.validate_key(values)
