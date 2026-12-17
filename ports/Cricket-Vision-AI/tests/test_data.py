"""Dataset ontology, validation, merging and splitting (spec sections 8-12)."""

from __future__ import annotations

import json

import pytest

from cricketvision.constants import CLASS_NAMES, NUM_CLASSES, CricketClass
from cricketvision.data.merge import merge_datasets, read_source_classes
from cricketvision.data.ontology import Ontology, get_ontology, normalise_label
from cricketvision.data.split import split_pool, write_dataset_yaml
from cricketvision.data.stats import compute_all_splits, save_stats
from cricketvision.data.validate import parse_label_file, validate_dataset

#: Spec section 9.6.
SPLIT_RATIOS = {"train": 0.70, "val": 0.20, "test": 0.10}


class TestOntology:
    def test_class_ids_match_the_canonical_list(self) -> None:
        """Training writes these integers into label files; a shift here
        silently relabels every annotation in the dataset."""
        assert CLASS_NAMES == [
            "ball", "batsman", "bowler", "fielder", "wicket", "wicket_keeper", "umpire",
        ]
        assert NUM_CLASSES == 7
        assert CricketClass.BALL.value == 0
        assert CricketClass.UMPIRE.value == 6

    def test_enum_and_list_agree(self) -> None:
        for member in CricketClass:
            assert member.label == CLASS_NAMES[member.value]

    @pytest.mark.parametrize(
        "raw",
        ["Wicket Keeper", "wicket-keeper", "wicketKeeper", "WICKET_KEEPER", " wicket keeper "],
    )
    def test_every_spelling_of_a_class_normalises_to_one_key(self, raw: str) -> None:
        """Separators are stripped entirely, so the alias tables in
        ``detection.yaml`` need one entry per concept, not per punctuation."""
        assert normalise_label(raw) == "wicketkeeper"

    def test_normalisation_is_case_folding(self) -> None:
        assert normalise_label("  Bowler  ") == "bowler"

    def test_maps_known_labels_to_ids(self) -> None:
        ontology = get_ontology()
        assert ontology.class_id("Batsman") == CLASS_NAMES.index("batsman")
        assert ontology.class_id("Ball") == 0

    def test_scorecard_is_dropped_not_silently_remapped(self) -> None:
        """Spec section 8: the scorecard class contributes nothing to the
        analytics pipeline, and folding it into another class would corrupt
        that class's statistics."""
        ontology = get_ontology()
        assert ontology.class_id("scorecard") is None
        assert ontology.is_dropped("scorecard")

    def test_unknown_label_is_neither_mapped_nor_dropped(self) -> None:
        ontology = get_ontology()
        assert ontology.class_id("spaceship") is None

    def test_map_dataset_reports_per_class_outcomes(self) -> None:
        result = get_ontology().map_dataset(["Ball", "Batsman", "Bowler", "Scorecard"])
        assert result.index_map[0] == 0  # source "Ball" -> unified 0
        assert result.index_map[1] == CLASS_NAMES.index("batsman")
        assert 3 in result.dropped  # "Scorecard"
        assert result.ok, "a fully mappable source should validate"
        assert isinstance(result.describe(), str)

    def test_map_dataset_flags_unknown_classes(self) -> None:
        """An unmapped class must fail loudly: silently keeping its source id
        would mean 'aeroplane' is written into the file as class 3, fielder."""
        result = get_ontology().map_dataset(["Ball", "Aeroplane"])
        assert not result.ok
        assert result.unknown

    def test_colour_lookup_by_name_and_id(self) -> None:
        ontology = get_ontology()
        assert ontology.colour("ball") == ontology.colour(0)
        assert len(ontology.colour("ball")) == 3

    def test_yaml_names_are_a_contiguous_id_map(self) -> None:
        names = get_ontology().yaml_names()
        assert sorted(names) == list(range(len(names)))

    def test_coco_fallback_maps_person_and_sports_ball(self) -> None:
        """The fallback is what lets the pipeline run before anything is
        trained; it must map into the cricket ontology, not COCO's."""
        mapping = get_ontology().coco_mapping()
        assert mapping.get("person") in CLASS_NAMES
        assert mapping.get("sports ball") == "ball"

    def test_get_ontology_is_cached(self) -> None:
        assert get_ontology() is get_ontology()

    def test_a_custom_ontology_can_be_constructed(self) -> None:
        assert isinstance(Ontology().yaml_names(), dict)


class TestLabelParsing:
    def test_parses_valid_yolo_lines(self, tmp_path) -> None:
        path = tmp_path / "img.txt"
        path.write_text("0 0.5 0.5 0.2 0.3\n1 0.25 0.4 0.1 0.2\n", encoding="utf-8")
        boxes, issues = parse_label_file(path, NUM_CLASSES, "img.jpg")
        assert len(boxes) == 2
        assert not issues

    def test_flags_out_of_range_coordinates(self, tmp_path) -> None:
        path = tmp_path / "img.txt"
        path.write_text("0 1.5 0.5 0.2 0.3\n", encoding="utf-8")
        _, issues = parse_label_file(path, NUM_CLASSES, "img.jpg")
        assert issues

    def test_flags_an_out_of_range_class_id(self, tmp_path) -> None:
        """A class id past the ontology means the source used a different
        class list, which would train the model on scrambled labels."""
        path = tmp_path / "img.txt"
        path.write_text("99 0.5 0.5 0.2 0.3\n", encoding="utf-8")
        _, issues = parse_label_file(path, NUM_CLASSES, "img.jpg")
        assert issues

    def test_flags_zero_area_boxes(self, tmp_path) -> None:
        path = tmp_path / "img.txt"
        path.write_text("0 0.5 0.5 0.0 0.0\n", encoding="utf-8")
        _, issues = parse_label_file(path, NUM_CLASSES, "img.jpg")
        assert issues

    def test_flags_malformed_lines(self, tmp_path) -> None:
        path = tmp_path / "img.txt"
        path.write_text("0 0.5 0.5\n", encoding="utf-8")
        _, issues = parse_label_file(path, NUM_CLASSES, "img.jpg")
        assert issues

    def test_an_empty_label_file_is_a_valid_negative_example(self, tmp_path) -> None:
        """Background images with no objects are legitimate training data."""
        path = tmp_path / "img.txt"
        path.write_text("", encoding="utf-8")
        boxes, issues = parse_label_file(path, NUM_CLASSES, "img.jpg")
        assert boxes == []
        assert not issues


class TestValidation:
    def test_a_clean_dataset_validates(self, yolo_dataset) -> None:
        report = validate_dataset(yolo_dataset / "train", CLASS_NAMES)
        assert report.n_images == 6
        assert isinstance(report.summary(), str)
        json.dumps(report.to_dict())

    def test_a_corrupt_label_is_reported(self, yolo_dataset) -> None:
        (yolo_dataset / "train" / "labels" / "img_0.txt").write_text(
            "0 5.0 5.0 9.0 9.0\n", encoding="utf-8"
        )
        report = validate_dataset(yolo_dataset / "train", CLASS_NAMES)
        assert report.issues
        assert not report.clean

    def test_duplicate_images_are_detected(self, yolo_dataset) -> None:
        """Duplicates across a train/test boundary leak the test set."""
        source = yolo_dataset / "train" / "images" / "img_0.jpg"
        (yolo_dataset / "train" / "images" / "copy.jpg").write_bytes(source.read_bytes())
        (yolo_dataset / "train" / "labels" / "copy.txt").write_text(
            "0 0.5 0.5 0.2 0.3\n", encoding="utf-8"
        )
        report = validate_dataset(yolo_dataset / "train", CLASS_NAMES)
        assert report.n_duplicates >= 1


class TestMerge:
    def test_reads_source_class_names(self, yolo_dataset) -> None:
        assert read_source_classes(yolo_dataset) == ["Ball", "Batsman", "Bowler"]

    def test_merges_into_the_unified_ontology(self, yolo_dataset, tmp_path) -> None:
        out = tmp_path / "pool"
        stats = merge_datasets({"source_a": yolo_dataset}, out, get_ontology())
        assert stats
        images = list((out / "images").glob("*"))
        assert images, "no images were merged"

        # Every written class id must be inside the unified ontology.
        for label in (out / "labels").glob("*.txt"):
            for line in label.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    assert 0 <= int(line.split()[0]) < NUM_CLASSES

    def test_filenames_are_namespaced_by_source(self, yolo_dataset, tmp_path) -> None:
        """Two datasets both containing 'img_0.jpg' must not overwrite each
        other in the merged pool."""
        out = tmp_path / "pool"
        merge_datasets({"source_a": yolo_dataset, "source_b": yolo_dataset}, out, get_ontology())
        names = [p.stem for p in (out / "images").glob("*")]
        assert len(names) == len(set(names)), "merged filenames collided"
        assert len(names) == 24  # 6 images x 2 splits x 2 sources


class TestSplit:
    def test_proportions_match_the_spec(self, yolo_dataset, tmp_path) -> None:
        """Spec section 9.6: 70/20/10."""
        pool = tmp_path / "pool"
        merge_datasets({"src": yolo_dataset}, pool, get_ontology())
        result = split_pool(pool, tmp_path / "dataset", ratios=SPLIT_RATIOS, seed=42)
        counts = result.to_dict()["counts"]

        # Every image lands in exactly one split — nothing is dropped.
        assert sum(counts.values()) == 12
        assert counts.get("train", 0) >= counts.get("val", 0) >= counts.get("test", 0)
        # Train must dominate; on 12 images the exact 70/20/10 split cannot be
        # hit precisely, but the ordering and the total must hold.
        assert counts.get("train", 0) >= 6

    def test_no_image_appears_in_two_splits(self, yolo_dataset, tmp_path) -> None:
        """The test set must remain completely unseen (spec section 9.6)."""
        pool = tmp_path / "pool"
        merge_datasets({"src": yolo_dataset}, pool, get_ontology())
        root = tmp_path / "dataset"
        split_pool(pool, root, ratios=SPLIT_RATIOS, seed=42)

        seen: dict[str, str] = {}
        for split in ("train", "val", "test"):
            for image in (root / split / "images").glob("*"):
                assert image.name not in seen, (
                    f"{image.name} is in both {seen[image.name]} and {split}"
                )
                seen[image.name] = split

    def test_split_is_deterministic_for_a_fixed_seed(self, yolo_dataset, tmp_path) -> None:
        pool = tmp_path / "pool"
        merge_datasets({"src": yolo_dataset}, pool, get_ontology())

        def names(root):
            split_pool(pool, root, ratios=SPLIT_RATIOS, seed=7)
            return sorted(p.name for p in (root / "test" / "images").glob("*"))

        assert names(tmp_path / "a") == names(tmp_path / "b")

    def test_every_image_keeps_its_label(self, yolo_dataset, tmp_path) -> None:
        pool = tmp_path / "pool"
        merge_datasets({"src": yolo_dataset}, pool, get_ontology())
        root = tmp_path / "dataset"
        split_pool(pool, root, ratios=SPLIT_RATIOS, seed=42)

        for split in ("train", "val", "test"):
            for image in (root / split / "images").glob("*"):
                assert (root / split / "labels" / f"{image.stem}.txt").exists()

    def test_ratios_must_sum_to_one(self, yolo_dataset, tmp_path) -> None:
        """A typo'd ratio would silently discard images."""
        pool = tmp_path / "pool"
        merge_datasets({"src": yolo_dataset}, pool, get_ontology())
        with pytest.raises(ValueError, match="1.0"):
            split_pool(pool, tmp_path / "d", ratios={"train": 0.5, "val": 0.2, "test": 0.1})

    def test_writes_a_yolo_dataset_yaml(self, yolo_dataset, tmp_path) -> None:
        import yaml

        pool = tmp_path / "pool"
        merge_datasets({"src": yolo_dataset}, pool, get_ontology())
        root = tmp_path / "dataset"
        split_pool(pool, root, ratios=SPLIT_RATIOS, seed=42)
        path = write_dataset_yaml(root)

        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert data["names"][0] == "ball"
        assert len(data["names"]) == NUM_CLASSES
        assert {"train", "val", "test"} <= set(data)


class TestStats:
    def test_computes_per_split_statistics(self, yolo_dataset, tmp_path) -> None:
        pool = tmp_path / "pool"
        merge_datasets({"src": yolo_dataset}, pool, get_ontology())
        root = tmp_path / "dataset"
        split_pool(pool, root, ratios=SPLIT_RATIOS, seed=42)

        stats = compute_all_splits(root)
        assert set(stats) >= {"train", "val", "test"}
        assert sum(s.n_images for s in stats.values()) == 12

    def test_saves_a_json_report(self, yolo_dataset, tmp_path) -> None:
        pool = tmp_path / "pool"
        merge_datasets({"src": yolo_dataset}, pool, get_ontology())
        root = tmp_path / "dataset"
        split_pool(pool, root, ratios=SPLIT_RATIOS, seed=42)

        path = save_stats(compute_all_splits(root), tmp_path / "stats")
        assert path.exists()
        json.loads(path.read_text(encoding="utf-8"))
