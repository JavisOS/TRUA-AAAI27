"""Optional checkpoint export and progress reporting for experiment runs."""

import json
import os
import time
from pathlib import Path

import torch


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


class Progress:
    def __init__(self, args, kind, batches, splits=None):
        self.directory = os.environ.get("TRUA_CHECKPOINT_DIR")
        self.args = args
        self.kind = kind
        self.batches = batches
        self.started = time.time()
        self.measure_started = None
        self.completed = 0
        self.benchmark_steps = int(os.environ.get("TRUA_BENCH_STEPS", "0"))
        if self.directory:
            Path(self.directory).mkdir(parents=True, exist_ok=True)
            write_json(Path(self.directory) / "config.json", vars(args))
            if splits is not None:
                write_json(Path(self.directory) / "split_records.json", splits)
                if os.environ.get("TRUA_ENFORCE_PAPER_SPLITS") == "1":
                    expected = {"train": 209598, "validation": 30352} if kind == "proposition" else {"train": 10094, "validation": 1045, "test": 1146}
                    for key, count in expected.items():
                        if splits[key]["examples"] != count:
                            raise ValueError(f"Unexpected {key} size: {splits[key]['examples']} != {count}")
                    if kind == "proposition":
                        for key, count in (("depth-3", 20346), ("depth-5", 20030)):
                            if splits["tests"][key]["examples"] != count:
                                raise ValueError(f"Unexpected {key} test size")

    def step(self, epoch, loss):
        if not self.directory:
            return
        self.completed += 1
        if self.completed == 10:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.measure_started = time.time()
        if self.completed % 100 and self.completed != 10 and self.completed != self.benchmark_steps:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        now = time.time()
        value = {
            "pid": os.getpid(), "kind": self.kind, "epoch": epoch + 1,
            "completed_batches": self.completed,
            "total_batches": self.batches * self.args.epochs,
            "loss": float(loss), "started_at": self.started, "updated_at": now,
            "measured_batches": max(0, self.completed - 10),
            "measured_seconds": now - self.measure_started if self.measure_started else None,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0,
        }
        if self.measure_started and self.completed > 10:
            value["seconds_per_batch"] = value["measured_seconds"] / value["measured_batches"]
        write_json(Path(self.directory) / "progress.json", value)
        print("PROGRESS " + json.dumps(value), flush=True)
        if self.benchmark_steps and self.completed >= self.benchmark_steps:
            write_json(Path(self.directory) / "benchmark.json", value)
            raise SystemExit(0)

    def selected(self, model, epoch, splits):
        if not self.directory:
            return
        state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        payload = {
            "format_version": 1, "kind": self.kind,
            "args": vars(self.args), "selected_epoch": epoch, "split_records": splits,
            "state_dict": state,
        }
        target = Path(self.directory) / "selected.pt"
        temporary = target.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(target)
        print(f"CHECKPOINT {target} epoch={epoch}", flush=True)
