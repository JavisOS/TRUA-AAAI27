import csv
import json

from trua.datasets.clutrr.protocol import audit_clutrr_splits


def _row(identifier):
    row = [""] * 15
    row[0] = str(identifier)
    row[2] = f"story-{identifier}"
    row[3] = f"query-{identifier}"
    row[5] = f"label-{identifier}"
    row[13] = f"edges-{identifier}"
    return row


def _write_csv(path, identifiers):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "", "story"])
        writer.writerows(_row(identifier) for identifier in identifiers)


def _write_config(root, name):
    (root / "config.json").write_text(
        json.dumps({"name": name}),
        encoding="utf-8",
    )


def test_clutrr_audit_accepts_disjoint_splits_and_reports_duplicates(tmp_path):
    formal = tmp_path / "formal"
    development = tmp_path / "development"
    formal.mkdir()
    development.mkdir()
    _write_config(formal, "formal")
    _write_config(development, "development")
    _write_csv(formal / "1.2,1.3_train.csv", [1, 2, 2])
    _write_csv(formal / "1.2_test.csv", [3, 4])
    _write_csv(development / "1.4_test.csv", [5, 6])

    report = audit_clutrr_splits(
        formal,
        development,
        expected_formal_train_rows=3,
        expected_formal_test_rows=2,
        expected_development_test_rows=2,
    )

    assert report["pass"] is True
    assert report["groups"]["formal_train"]["duplicates"] == 1
    assert not any(report["overlaps"].values())


def test_clutrr_audit_rejects_cross_split_overlap(tmp_path):
    formal = tmp_path / "formal"
    development = tmp_path / "development"
    formal.mkdir()
    development.mkdir()
    _write_config(formal, "formal")
    _write_config(development, "development")
    _write_csv(formal / "1.2,1.3_train.csv", [1])
    _write_csv(formal / "1.2_test.csv", [2])
    _write_csv(development / "1.4_test.csv", [1])

    report = audit_clutrr_splits(
        formal,
        development,
        expected_formal_train_rows=1,
        expected_formal_test_rows=1,
        expected_development_test_rows=1,
    )

    assert report["pass"] is False
    assert report["overlaps"]["formal_train|development_test"] == 1
