"""The one YAML loader: bounded size, ``safe_load`` only, no anchors/aliases.

* files above ``max_bytes`` are refused before parsing;
* anchors and aliases are refused (an alias can make a small document
  expand into a very large structure once validated);
* tags that construct Python objects (``!!python/...``) are refused by
  ``safe_load``;
* every failure is an :class:`InvalidInputError` naming the file and line
  only (PyYAML's own messages embed the absolute path).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from featureops.errors import InvalidInputError


def _where(path: Path, mark: Any) -> str:
    return f"{path.name} line {mark.line + 1}" if mark is not None else path.name


def load_yaml_file(path: Path, *, max_bytes: int) -> Any:
    if path.stat().st_size > max_bytes:
        raise InvalidInputError(f"{path.name} exceeds {max_bytes} bytes")
    text = path.read_text(encoding="utf-8")
    try:
        for token in yaml.scan(text, Loader=yaml.SafeLoader):
            if isinstance(token, yaml.AnchorToken | yaml.AliasToken):
                raise InvalidInputError(
                    f"{_where(path, token.start_mark)}: YAML anchors/aliases are not allowed"
                )
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        where = _where(path, getattr(exc, "problem_mark", None))
        raise InvalidInputError(f"{where}: invalid or unsafe YAML") from None
