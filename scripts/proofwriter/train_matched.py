from pathlib import Path

from trua.experiments.paper_runs import train


if __name__ == '__main__':
    train('proofwriter', Path(__file__).resolve().parents[2])
