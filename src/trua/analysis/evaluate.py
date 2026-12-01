"""Reload a selected checkpoint and export paired and complete-support metrics."""

import argparse
import gzip
import hashlib
import inspect
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

from trua.analysis.runtime import write_json


def construct(cls, config, **fixed):
    kwargs = {name: value for name, value in config.items() if name in inspect.signature(cls).parameters and name not in fixed}
    return cls(**fixed, **kwargs)


def mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def summarize(rows, fields, group=None):
    groups = defaultdict(list)
    for row in rows:
        groups[str(row[group]) if group else "all"].append(row)
    return {key: {"n": len(items), **{field: {"mean": mean([item.get(field) for item in items]), "n": sum(item.get(field) is not None for item in items)} for field in fields}} for key, items in sorted(groups.items())}


def selection_metrics(weights, evidence, proofs, correct):
    if not weights or not evidence:
        return {}
    order = sorted(range(len(weights)), key=lambda index: (-weights[index], index))
    reference = set(evidence)
    result = {"evidence_at_1": int(order[0] in reference), "evidence_mass": sum(weights[index] for index in reference)}
    for k in (3, 5, 10):
        selected = set(order[:k])
        result[f"recall_at_{k}"] = len(selected & reference) / len(reference)
        if proofs:
            covered = any(set(proof) <= selected for proof in proofs)
            result[f"complete_support_at_{k}"] = int(covered)
            result[f"answer_and_support_at_{k}"] = int(covered and correct)
    return result


def write_rows(path, rows):
    with gzip.open(path, "wt") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def verify(old, new, name, tolerance=1e-8):
    if abs(float(old) - float(new)) > tolerance:
        raise ValueError(f"Reloaded checkpoint disagrees with original evaluator ({name}): {old} != {new}")


def entity(payload, directory):
    from trua.adapters.entity_path.collator import EntityPathCollator
    from trua.adapters.entity_path.model import EntityPathTRUA
    from trua.baselines import ControlledEntityPathBaseline
    from trua.datasets.clutrr.entity_path import CLUTRREntityPathDataset
    from trua.datasets.clutrr.protocol import entity_split_record
    from trua.encoders import build_tokenizer
    from trua.training.robustness import _query_inputs, evaluate_robustness

    args = SimpleNamespace(**payload["args"])
    device = torch.device("cuda")
    tokenizer = build_tokenizer(args.model_type, model_name_or_path=args.model_name_or_path)
    cls = EntityPathTRUA if payload["kind"] == "entity_trua" else ControlledEntityPathBaseline
    model = construct(cls, vars(args), device=device, tokenizer=tokenizer).to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    data = CLUTRREntityPathDataset(args.root, args.dataset, "test", args.test_data_percentage, tokenizer=tokenizer, augment=True, augment_seed=999)
    data.data = [row for row in data.data if row is not None]
    if entity_split_record(data) != payload["split_records"]["test"]:
        raise ValueError("Checkpoint and evaluation split fingerprints differ")
    collator = EntityPathCollator(tokenizer, device, model_type=args.model_type, unit_encoding_mode=getattr(args, "unit_encoding_mode", "joint"))
    loader = DataLoader(data, batch_size=args.eval_batch_size, collate_fn=collator)
    official = evaluate_robustness(model, loader, device)
    previous = json.loads((directory / "metrics.json").read_text())["test"]
    for field in ("overall", "renamed", "transition_at_1", "transition_hits", "transition_total"):
        verify(previous[field], official[field], field)
    rows = []
    model.eval()
    with torch.no_grad():
        for raw in loader:
            batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in raw.items()}
            logits, _, edges = model.compute_logits(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], entity_spans=batch["entity_spans"], query_indices=batch["query_indices"], **_query_inputs(batch))
            predictions, probabilities = logits.argmax(-1).tolist(), logits.softmax(-1).tolist()
            if edges is not None:
                distribution = edges["selection_logits"].masked_fill(~edges["edge_valid"], -1e4).softmax(-1)
                destinations = edges["edge_index"].gather(2, distribution.argmax(-1, keepdim=True)).squeeze(-1)
            for index, item in enumerate(raw["raw_batch"]):
                path = raw["path_node_ids"][index]
                path = path[path >= 0].tolist()
                correct = int(predictions[index] == int(raw["labels"][index]))
                identity = hashlib.sha256(json.dumps([item["story"], item["query"], item["target_id"]], sort_keys=True).encode()).hexdigest()
                record = {"id": identity, "official_length": int(raw["hops"][index]), "actual_path_length": max(0, len(path) - 1), "label": int(raw["labels"][index]), "prediction": predictions[index], "probabilities": probabilities[index], "correct": correct, "reference_path": path}
                if edges is not None and len(path) > 1:
                    selected = destinations[index].tolist()
                    hits = sum(selected[source] == target for source, target in zip(path, path[1:]))
                    record.update(transition_hits=hits, transition_total=len(path) - 1, complete_path=int(hits == len(path) - 1), answer_and_path=int(correct and hits == len(path) - 1), selected_destinations=selected[:item["num_nodes"]])
                    record["selection_weights"] = distribution[index, :item["num_nodes"], :item["num_nodes"]].tolist()
                rows.append(record)
    fields = ["correct", "complete_path", "answer_and_path"]
    write_rows(directory / "entity_predictions.jsonl.gz", rows)
    return {"reload_verified": True, "official": official, "overall": summarize(rows, fields), "by_official_length": summarize(rows, fields, "official_length"), "by_actual_path_length": summarize(rows, fields, "actual_path_length")}


def prop_predictions(model, samples, tokenizer, args, annotations=None, selections=True):
    from trua.adapters.proposition_evidence.pipeline import TextEvidenceDataset, move
    dataset = TextEvidenceDataset(samples, tokenizer, args.max_sents, args.max_len, False)
    loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=dataset.collate)
    offset, rows = 0, []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            logits, scores = model(move(batch, torch.device("cuda")))
            probabilities = logits.softmax(-1).tolist()
            predictions = logits.argmax(-1).tolist()
            weights = scores.softmax(-1).tolist() if scores is not None and selections else None
            for index, (prediction, probability) in enumerate(zip(predictions, probabilities)):
                source = samples[offset + index]
                correct = int(prediction == source["label"])
                row = {"id": source["id"], "depth": source["depth"], "label": source["label"], "prediction": prediction, "probabilities": probability, "correct": correct}
                for key in ("pair_id", "suite", "condition", "origin_id", "origin_label"):
                    if key in source:
                        row[key] = source[key]
                if weights is not None:
                    row["selection_weights"] = weights[index][:len(source["sentences"])]
                    evidence = [i for i, value in enumerate(source["evidence_labels"]) if value]
                    proof_sets = (annotations or {}).get(source["id"], {}).get("proof_sets", [])
                    row["evidence_indices"] = evidence
                    row["reference_proof_sets"] = proof_sets
                    row.update(selection_metrics(row["selection_weights"], evidence, proof_sets, correct))
                rows.append(row)
            offset += len(predictions)
    return rows


def paired_metrics(rows):
    groups = defaultdict(dict)
    for row in rows:
        groups[row["pair_id"]][row["condition"]] = row
    pairs = []
    for pair_id, variants in groups.items():
        original = variants["original"]
        for condition, row in variants.items():
            if condition == "original":
                continue
            changed = original["label"] != row["label"]
            pairs.append({
                "pair_id": pair_id, "condition": condition,
                "original_correct": original["correct"], "modified_correct": row["correct"],
                "both_correct": int(original["correct"] and row["correct"]),
                "prediction_changed": int(original["prediction"] != row["prediction"]),
                "correct_changed_label": row["correct"] if changed else None,
                "correct_changed_label_given_original_correct": row["correct"] if changed and original["correct"] else None,
                "original_label_probability_drop": original["probabilities"][original["label"]] - row["probabilities"][original["label"]],
                "old_label": original["label"], "new_label": row["label"],
            })
    fields = ["original_correct", "modified_correct", "both_correct", "prediction_changed", "correct_changed_label", "correct_changed_label_given_original_correct", "original_label_probability_drop"]
    return pairs, summarize(pairs, fields, "condition")


def proposition(payload, directory, prepared, smoke=False):
    from transformers import AutoTokenizer
    from trua.adapters.proposition_evidence.pipeline import PropositionEvidenceTRUA, split_record
    from trua.datasets.proofwriter import load_proofwriter

    args = SimpleNamespace(**payload["args"])
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=args.local_files_only)
    model = construct(PropositionEvidenceTRUA, vars(args), num_labels=3).cuda()
    model.load_state_dict(payload["state_dict"], strict=True)
    previous = json.loads((directory / "metrics.json").read_text())["results"]
    clean = {}
    for depth in (3, 5):
        name = f"depth-{depth}"
        samples = load_proofwriter(Path(args.root), [depth], "test", args.limit_test)
        if split_record(samples) != payload["split_records"]["tests"][name]:
            raise ValueError(f"Checkpoint and evaluation split differ: {name}")
        annotations = json.loads((prepared / f"annotations-{name}.json").read_text())
        rows = prop_predictions(model, samples, tokenizer, args, annotations)
        verify(previous[name]["accuracy"], mean([row["correct"] for row in rows]), name)
        if previous[name]["evidence_at_1"] is not None:
            verify(previous[name]["evidence_at_1"], mean([row.get("evidence_at_1") for row in rows]), name + " Evidence@1")
        fields = ["correct", "evidence_at_1", "evidence_mass"] + [f"{metric}_at_{k}" for metric in ("recall", "complete_support", "answer_and_support") for k in (3, 5, 10)]
        clean[name] = {"overall": summarize(rows, fields), "by_query_depth": summarize(rows, fields, "depth"), "by_label": summarize(rows, fields, "label")}
        write_rows(directory / f"predictions-{name}.jsonl.gz", rows)
    interventions = [json.loads(line) for line in (prepared / "interventions.jsonl").open()]
    if smoke:
        identities = list(dict.fromkeys(row["pair_id"] for row in interventions))[:8]
        interventions = [row for row in interventions if row["pair_id"] in identities]
    rows = prop_predictions(model, interventions, tokenizer, args, selections=False)
    pairs, summary = paired_metrics(rows)
    write_rows(directory / "intervention_predictions.jsonl.gz", rows)
    write_rows(directory / "paired_metrics.jsonl.gz", pairs)
    return {"reload_verified": True, "clean": clean, "interventions": summary, "prepared_audit": json.loads((prepared / "audit.json").read_text())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, help="Prepared ProofWriter proof sets and deletion cases.")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    checkpoint = args.run / "selected.pt"
    if not checkpoint.is_file():
        parser.error(f"Missing checkpoint {checkpoint}. Run the training entry first.")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload["kind"] == "proposition":
        if args.prepared is None or not (args.prepared / "audit.json").is_file():
            parser.error("ProofWriter evaluation requires --prepared from trua.analysis.prepare.")
        result = proposition(payload, args.run, args.prepared, args.smoke)
    else:
        result = entity(payload, args.run)
    write_json(args.run / "extended_metrics.json", result)
    write_json(args.run / "complete.json", {"complete": True, "selected_epoch": payload["selected_epoch"], "reload_verified": result["reload_verified"]})
    print(f"EVALUATION COMPLETE {args.run}", flush=True)


if __name__ == "__main__":
    main()
