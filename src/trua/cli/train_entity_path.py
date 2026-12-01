"""Train the TRUA entity-path adapter on CLUTRR."""

from trua.experiments.train_entity_path import build_arg_parser, run_training

__all__ = ["build_arg_parser", "main"]


def main() -> None:
    run_training()


if __name__ == "__main__":
    main()
