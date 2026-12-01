from pathlib import Path

import pytest

from trua.adapters.proposition_evidence.pipeline import parse_training_args


@pytest.mark.parametrize(
    ("filename", "dataset", "core_type", "train_depths", "test_depths"),
    [
        (
            "proofwriter_encoder.yaml",
            "proofwriter",
            "encoder",
            "0,1,2",
            "3,5",
        ),
        (
            "proofwriter_trua.yaml",
            "proofwriter",
            "trua",
            "0,1,2",
            "3,5",
        ),
        (
            "ruletaker_encoder.yaml",
            "ruletaker_raw",
            "encoder",
            "1,2",
            "1,2,3,5",
        ),
        (
            "ruletaker_trua.yaml",
            "ruletaker_raw",
            "trua",
            "1,2",
            "1,2,3,5",
        ),
    ],
)
def test_paper_proposition_configs(
    filename, dataset, core_type, train_depths, test_depths
):
    repo_root = Path(__file__).resolve().parents[2]
    config = repo_root / "configs" / "proposition_evidence" / filename

    args = parse_training_args(["--config", str(config)])

    assert args.dataset == dataset
    assert args.core_type == core_type
    assert args.train_depths == train_depths
    assert args.test_depths == test_depths
    assert args.limit_train == 0
    assert args.limit_test == 0
    assert args.epochs == 10
    assert args.batch_size == 16
    assert args.lr == pytest.approx(2e-5)
    assert args.max_sents == 32
    assert args.max_len == 512
    assert args.validation_fraction == pytest.approx(0.1)
    assert args.validation_seed == 2027


def test_proposition_yaml_config_with_cli_override(tmp_path: Path):
    config = tmp_path / "proofwriter.yaml"
    config.write_text(
        "\n".join(
            [
                "dataset: proofwriter",
                "root: data/proofwriter",
                "core_type: trua",
                "epochs: 10",
                "seed: 42",
                "out: outputs/from_config.json",
            ]
        ),
        encoding="utf-8",
    )

    args = parse_training_args(
        [
            "--config",
            str(config),
            "--epochs",
            "2",
            "--seed",
            "7",
            "--out",
            "outputs/from_cli.json",
        ]
    )

    assert args.dataset == "proofwriter"
    assert args.root == "data/proofwriter"
    assert args.core_type == "trua"
    assert args.epochs == 2
    assert args.seed == 7
    assert args.out == "outputs/from_cli.json"


def test_proposition_yaml_rejects_unknown_keys(tmp_path: Path):
    config = tmp_path / "invalid.yaml"
    config.write_text(
        "\n".join(
            [
                "dataset: proofwriter",
                "root: data/proofwriter",
                "out: outputs/result.json",
                "unknown_setting: true",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unknown_setting"):
        parse_training_args(["--config", str(config)])
