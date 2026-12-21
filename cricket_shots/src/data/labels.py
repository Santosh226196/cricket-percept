"""Canonical cricket shot label registry.

The registry resolves every original taxonomy name to exactly one canonical id.
Duplicate names stay as aliases so that no source label is silently dropped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import yaml


def _key(value: str) -> str:
    """Normalise a label for case/punctuation-insensitive lookup."""
    text = re.sub(r"[^a-z0-9]+", " ", str(value).strip().lower())
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class LabelInfo:
    """One canonical shot class and all aliases that resolve to it."""

    id: str
    family: str
    display: str
    aliases: Sequence[str] = field(default_factory=tuple)
    also_families: Sequence[str] = field(default_factory=tuple)

    @property
    def families(self) -> tuple[str, ...]:
        """All families this label may legitimately belong to."""
        return tuple(dict.fromkeys([self.family, *self.also_families]))


class LabelRegistry:
    """Load and query ``configs/labels.yaml``."""

    def __init__(
        self,
        canonical: Sequence[LabelInfo],
        families: Sequence[str],
        exact_duplicates: Sequence[dict],
        near_synonyms: Sequence[dict],
        source: Optional[Path] = None,
    ) -> None:
        self.canonical: tuple[LabelInfo, ...] = tuple(canonical)
        self.families: tuple[str, ...] = tuple(families)
        self.exact_duplicates: tuple[dict, ...] = tuple(exact_duplicates)
        self.near_synonyms: tuple[dict, ...] = tuple(near_synonyms)
        self.source = source
        self._by_id: Dict[str, LabelInfo] = {item.id: item for item in self.canonical}
        self._by_alias: Dict[str, LabelInfo] = {}
        for item in self.canonical:
            for alias in [*item.aliases, item.display]:
                key = _key(alias)
                if key in self._by_alias and self._by_alias[key].id != item.id:
                    raise ValueError(
                        f"Alias {alias!r} maps to both {self._by_alias[key].id} and {item.id}"
                    )
                self._by_alias[key] = item

    @classmethod
    def from_yaml(cls, path: str | Path) -> "LabelRegistry":
        """Build a registry from a labels YAML file."""
        source = Path(path)
        data = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
        canonical = [
            LabelInfo(
                id=str(row["id"]),
                family=str(row["family"]),
                display=str(row.get("display") or row["id"]),
                aliases=tuple(str(a) for a in row.get("aliases", [])),
                also_families=tuple(str(f) for f in row.get("also_families", [])),
            )
            for row in data.get("canonical", [])
        ]
        return cls(
            canonical=canonical,
            families=tuple(str(f) for f in data.get("families", [])),
            exact_duplicates=tuple(data.get("exact_duplicates", [])),
            near_synonyms=tuple(data.get("near_synonyms", [])),
            source=source,
        )

    @property
    def ids(self) -> tuple[str, ...]:
        """All canonical ids in file order."""
        return tuple(item.id for item in self.canonical)

    @property
    def displays(self) -> tuple[str, ...]:
        """All canonical display names in file order."""
        return tuple(item.display for item in self.canonical)

    def resolve(self, name: str) -> Optional[LabelInfo]:
        """Resolve any alias or canonical id, returning ``None`` when unknown."""
        key = _key(name)
        return self._by_alias.get(key) or self._by_id.get(key)

    def require(self, name: str) -> LabelInfo:
        """Resolve a label or raise a helpful error."""
        found = self.resolve(name)
        if found is None:
            raise KeyError(f"Unknown shot label {name!r}")
        return found

    def all_source_labels(self) -> set[str]:
        """Return every original taxonomy name represented in the registry."""
        names = {alias for item in self.canonical for alias in item.aliases}
        names.update(str(row.get("label", "")) for row in self.exact_duplicates)
        for row in self.near_synonyms:
            names.update(str(name) for name in row.get("group", []))
        names.discard("")
        return names

    def merge_report(self) -> str:
        """Return a human-readable report of every merge and near-synonym decision."""
        lines: List[str] = []
        lines.append(f"Label registry: {self.source or 'in-memory'}")
        lines.append(f"Canonical classes: {len(self.canonical)}")
        lines.append(f"Families: {', '.join(self.families)}")
        lines.append("")
        lines.append("Exact duplicates merged (nothing dropped):")
        for row in self.exact_duplicates:
            label = str(row.get("label", ""))
            canonical = str(row.get("canonical", ""))
            occurrences = ", ".join(str(o) for o in row.get("occurrences", []))
            info = self.resolve(label)
            aliases = ", ".join(info.aliases) if info else "(missing)"
            lines.append(f"  - {label} -> {canonical} [{occurrences}] aliases={aliases}")
        lines.append("")
        lines.append("Near synonyms reviewed:")
        for row in self.near_synonyms:
            group = ", ".join(str(g) for g in row.get("group", []))
            decision = str(row.get("decision", "keep")).upper()
            canonical = str(row.get("canonical", ""))
            rationale = str(row.get("rationale", ""))
            lines.append(f"  - {group}: {decision} -> {canonical}. {rationale}")
        lines.append("")
        lines.append("All duplicate aliases retained:")
        seen = {_key(row.get("label", "")): row for row in self.exact_duplicates}
        for key, row in seen.items():
            info = self.resolve(str(row.get("label", "")))
            if info:
                lines.append(f"  - {row.get('label')} resolves to {info.id} ({info.family})")
        return "\n".join(lines)

    def to_index(self) -> Dict[str, int]:
        """Return a stable canonical-id to integer index mapping."""
        return {shot_id: index for index, shot_id in enumerate(self.ids)}


def load_default_labels() -> LabelRegistry:
    """Load the packaged labels.yaml."""
    from ..utils import config_path

    return LabelRegistry.from_yaml(config_path("labels.yaml"))
