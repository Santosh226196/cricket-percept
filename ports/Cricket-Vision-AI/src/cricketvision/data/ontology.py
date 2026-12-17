"""Class ontology and cross-dataset label mapping (spec sections 8 and 9.3).

The two source datasets disagree: the FAST NUCES set has ``ball / batsman /
bowler / scorecard``, the secondary set has seven classes with different
spellings and casing. Merging them naively would silently map "Wicket Keeper"
onto whatever integer happened to sit at that index in the other dataset.

This module makes the mapping explicit and auditable: every source label is
normalised, looked up against a table of aliases, and either mapped to a
unified class ID or *deliberately* dropped. Anything that matches neither is
reported as an error rather than guessed at.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from cricketvision.config import Config, load_config
from cricketvision.constants import CLASS_NAMES, CLASS_TO_ID
from cricketvision.logging_utils import get_logger

log = get_logger(__name__)

_NORMALISE_RE = re.compile(r"[^a-z0-9]+")


def normalise_label(label: str) -> str:
    """Lower-case and strip all non-alphanumerics.

    ``"Wicket Keeper"``, ``"wicket-keeper"`` and ``"wicketKeeper"`` all become
    ``"wicketkeeper"``, so alias tables stay short and typo-tolerant.
    """
    return _NORMALISE_RE.sub("", label.strip().lower())


@dataclass
class MappingResult:
    """Outcome of mapping one source dataset's class list onto the ontology."""

    #: source class index -> unified class index
    index_map: dict[int, int] = field(default_factory=dict)
    #: source class indices that are intentionally dropped (e.g. scorecard)
    dropped: dict[int, str] = field(default_factory=dict)
    #: source class names we could not map or drop — these need human attention
    unknown: dict[int, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.unknown

    def describe(self) -> str:
        lines = []
        for src, dst in sorted(self.index_map.items()):
            lines.append(f"  {src:>2} -> {dst:>2} ({CLASS_NAMES[dst]})")
        for src, name in sorted(self.dropped.items()):
            lines.append(f"  {src:>2} -> DROP ({name})")
        for src, name in sorted(self.unknown.items()):
            lines.append(f"  {src:>2} -> UNKNOWN ({name})  <-- needs an alias")
        return "\n".join(lines)


class Ontology:
    """The unified cricket class ontology, loaded from ``configs/detection.yaml``."""

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or load_config("detection")
        self._alias_to_id: dict[str, int] = {}
        self._dropped: set[str] = set()
        self._load()

    def _load(self) -> None:
        classes = self.cfg.get("classes", {})
        raw = classes.to_dict() if isinstance(classes, Config) else dict(classes)

        for class_id, spec in raw.items():
            cid = int(class_id)
            name = spec["name"]
            if cid >= len(CLASS_NAMES) or CLASS_NAMES[cid] != name:
                raise ValueError(
                    f"configs/detection.yaml class {cid}={name!r} disagrees with the "
                    f"canonical ontology in constants.py ({CLASS_NAMES}). These must "
                    f"match or trained weights will be mislabelled at inference time."
                )
            # The class's own name is always an alias for itself.
            for alias in [name, *spec.get("aliases", [])]:
                key = normalise_label(str(alias))
                previous = self._alias_to_id.get(key)
                if previous is not None and previous != cid:
                    raise ValueError(
                        f"Alias {alias!r} is claimed by both {CLASS_NAMES[previous]!r} "
                        f"and {name!r}; aliases must be unambiguous."
                    )
                self._alias_to_id[key] = cid

        for alias in self.cfg.get("dropped_aliases", []) or []:
            self._dropped.add(normalise_label(str(alias)))

    # --- Lookup -------------------------------------------------------------
    def class_id(self, label: str) -> int | None:
        """Unified class ID for a source label, or None if unmapped/dropped."""
        return self._alias_to_id.get(normalise_label(label))

    def is_dropped(self, label: str) -> bool:
        return normalise_label(label) in self._dropped

    def class_name(self, class_id: int) -> str:
        return CLASS_NAMES[class_id]

    def colour(self, class_id_or_name: int | str) -> tuple[int, int, int]:
        name = (
            class_id_or_name
            if isinstance(class_id_or_name, str)
            else CLASS_NAMES[class_id_or_name]
        )
        cid = CLASS_TO_ID.get(name)
        if cid is None:
            return (180, 180, 180)
        colour = self.cfg.get(f"classes.{cid}.colour")
        return tuple(colour) if colour else (180, 180, 180)  # type: ignore[return-value]

    def min_box_area(self, class_id: int) -> float:
        return float(self.cfg.get(f"classes.{class_id}.min_box_area", 0.0) or 0.0)

    # --- Dataset-level mapping ---------------------------------------------
    def map_dataset(self, source_names: list[str] | dict[int, str]) -> MappingResult:
        """Map a source dataset's ordered class list onto the ontology.

        ``source_names`` is the ``names:`` list from that dataset's data.yaml.
        """
        items = (
            list(enumerate(source_names))
            if isinstance(source_names, list)
            else sorted(source_names.items())
        )
        result = MappingResult()
        for src_idx, src_name in items:
            if self.is_dropped(src_name):
                result.dropped[src_idx] = src_name
                continue
            mapped = self.class_id(src_name)
            if mapped is None:
                result.unknown[src_idx] = src_name
            else:
                result.index_map[src_idx] = mapped
        return result

    def coco_mapping(self) -> dict[str, str | None]:
        """COCO class name -> unified class name (or None to drop).

        Used by the pretrained fallback detector so the pipeline is runnable
        before a custom model has been trained.
        """
        node = self.cfg.get("coco_fallback.mapping", {})
        return node.to_dict() if isinstance(node, Config) else dict(node or {})

    @property
    def coco_fallback_enabled(self) -> bool:
        return bool(self.cfg.get("coco_fallback.enabled", True))

    def yaml_names(self) -> dict[int, str]:
        """The ``names:`` block for a generated Ultralytics dataset YAML."""
        return dict(enumerate(CLASS_NAMES))


_DEFAULT: Ontology | None = None


def get_ontology() -> Ontology:
    """Process-wide ontology singleton."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Ontology()
    return _DEFAULT
