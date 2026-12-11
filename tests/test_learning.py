import json

import numpy as np
from PIL import Image

from bioacoustics.learning import grouped_train_val_test_split, train_embedding_probe


def test_grouped_split_is_deterministic_and_has_no_source_leakage():
    labels = ["click", "whistle", "click", "whistle", "buzz", "whistle", "buzz", "click"]
    groups = ["file-a", "file-a", "file-b", "file-b", "file-c", "file-c", "file-d", "file-d"]

    first = grouped_train_val_test_split(labels, groups, val_ratio=0.2, test_ratio=0.2, seed=7)
    second = grouped_train_val_test_split(labels, groups, val_ratio=0.2, test_ratio=0.2, seed=7)
    assert first == second

    owners = {}
    for split, indexes in first.items():
        for index in indexes:
            owners.setdefault(groups[index], set()).add(split)
    assert set(owners) == set(groups)
    assert all(len(splits) == 1 for splits in owners.values())


def test_few_shot_probe_writes_metrics_and_confusion_matrix(tmp_path, monkeypatch):
    train_dir = tmp_path / "dataset" / "train"
    test_dir = tmp_path / "dataset" / "test"
    for label, color in (("click", (35, 40, 45)), ("whistle", (220, 225, 230))):
        (train_dir / label).mkdir(parents=True)
        (test_dir / label).mkdir(parents=True)
        for index in range(2):
            Image.new("RGB", (48, 48), color=color).save(train_dir / label / f"{index}.png")
        Image.new("RGB", (48, 48), color=color).save(test_dir / label / "test.png")

    monkeypatch.delenv("BIOSUITE_ALLOW_WEIGHT_DOWNLOAD", raising=False)
    result = train_embedding_probe(str(tmp_path / "dataset"), str(tmp_path / "out"), seed=19)

    assert result["seed"] == 19
    assert result["evaluation_split"] == "test"
    assert len(result["per_class"]) == 2
    assert result["macro_pr_auc"] is not None
    assert (tmp_path / "out" / "few_shot_probe.joblib").is_file()
    assert (tmp_path / "out" / "few_shot_probe.joblib.run_manifest.json").is_file()
    assert (tmp_path / "out" / "metrics.json.run_manifest.json").is_file()
    assert (tmp_path / "out" / "confusion_matrix.png.run_manifest.json").is_file()
    assert (tmp_path / "out" / "confusion_matrix.png").is_file()
    saved_metrics = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert saved_metrics["seed"] == 19
    assert saved_metrics["embedding_count"] == 4


def test_grouped_split_keeps_single_file_classes_in_training():
    split = grouped_train_val_test_split(
        ["click", "whistle", "whistle"],
        ["only-click-file", "whistle-1", "whistle-2"],
        val_ratio=0.25,
        test_ratio=0.25,
        seed=3,
    )
    assert 0 in split["train"]
    assert not (set(split["train"]) & set(split["val"]))
    assert not (set(split["train"]) & set(split["test"]))
