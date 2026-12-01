"""Freeze model-independent, logically validated ProofWriter interventions."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from transformers import AutoTokenizer

from trua.datasets._proposition_benchmarks import _proof_ids, _proofwriter_label
from trua.analysis.logic import closure, has_conflict, label, parse_atom, theory
from trua.analysis.runtime import write_json


PROTOCOL = {
    "version": 1, "selection_seed": 20261026,
    "per_depth_limit": 2000, "distractor_counts": [1, 3],
    "max_sentences": 32, "max_tokens": 512,
    "selection": "round-robin strata (query depth, label), SHA256 within stratum; no model predictions",
    "high_overlap": "copy the queried literal for a fresh subject; preserve query polarity",
    "neutral": "fresh subjects with a different common attribute; preserve query polarity",
    "deletion": "one label-changing unit, with a same-type non-reference unit whose deletion preserves the label",
}


def sort_key(value):
    return int(re.sub(r"\D", "", value) or 0)


def digest(value):
    return hashlib.sha256(f"20261026:{value}".encode()).hexdigest()


def units(item):
    return [(key, item[kind][key]) for kind in ("triples", "rules") for key in sorted(item[kind], key=sort_key)]


def sample(item, qid, removed=(), additions=()):
    question = item["questions"][qid]
    members = [(key, value) for key, value in units(item) if key not in removed]
    answer = _proofwriter_label(question["answer"])
    evidence = _proof_ids(question) if answer != 2 else set()
    sentences = [value["text"] for _, value in members] + [text for _, text in additions]
    return {
        "id": f"{item['id']}_{qid}", "context": " ".join(sentences),
        "query": question["question"], "sentences": sentences,
        "evidence_labels": [int(key in evidence) for key, _ in members] + [0] * len(additions),
        "label": answer, "depth": int(question.get("QDep", -1)),
    }


def references(item, qid):
    question = item["questions"][qid]
    mapping = {key: index for index, (key, _) in enumerate(units(item))}
    proofs = []
    if _proofwriter_label(question["answer"]) != 2:
        for proof in question.get("proofsWithIntermediates", []):
            ids = set(re.findall(r"(?:triple|rule)\d+", proof["representation"]))
            if ids and ids <= set(mapping):
                support = sorted(mapping[key] for key in ids)
                if support not in proofs:
                    proofs.append(support)
    return {"proof_sets": proofs, "sentence_ids": list(mapping), "theory_id": item["id"]}


def balanced_take(candidates, maximum):
    groups = defaultdict(list)
    for value in candidates:
        groups[(value[2]["depth"], value[2]["label"])].append(value)
    for group in groups.values():
        group.sort(key=lambda entry: digest(entry[2]["id"]))
    result = []
    offset = 0
    while len(result) < maximum:
        added = False
        for key in sorted(groups):
            if offset < len(groups[key]):
                result.append(groups[key][offset])
                added = True
                if len(result) == maximum:
                    return result
        if not added:
            break
        offset += 1
    return result


def fresh_names(item):
    text = json.dumps(item).lower()
    candidates = ["Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Helen", "Irene", "Jack"]
    names = [name for name in candidates if not re.search(rf"\b{name.lower()}\b", text)]
    if len(names) < 3:
        raise ValueError("Not enough fresh names")
    return names[:3]


def distractors(item, qid, neutral=False):
    question = item["questions"][qid]
    source, predicate, object_, sign = parse_atom(question["representation"])
    result = []
    for name in fresh_names(item):
        if neutral:
            attribute = next(value for value in ("green", "rough", "young", "quiet") if value != object_)
            literal = (name, "is", attribute, sign)
            text = f"{name} is {'not ' if sign == '-' else ''}{attribute}."
        else:
            literal = (name, predicate, object_, sign)
            pattern = r"\b(?:the\s+)?" + re.escape(source) + r"\b"
            text, count = re.subn(pattern, name, question["question"], count=1, flags=re.IGNORECASE)
            if count != 1:
                raise ValueError("Cannot replace the query subject unambiguously")
        result.append((literal, text))
    return result


def fits(samples, tokenizer):
    if any(len(s["sentences"]) > 32 for s in samples):
        return False
    enc = tokenizer([s["context"] for s in samples], [s["query"] for s in samples], truncation=False)
    if any(len(ids) > 512 for ids in enc["input_ids"]):
        return False
    sentences = [sentence for s in samples for sentence in s["sentences"]]
    return all(len(ids) <= 96 for ids in tokenizer(sentences, truncation=False)["input_ids"])


def generate(root, split, depths, tokenizer, limit):
    rows, annotations, audit = [], {}, Counter()
    by_depth = {}
    for depth in depths:
        candidates, refs = [], {}
        path = root / "OWA" / f"depth-{depth}" / f"meta-{split}.jsonl"
        for line in path.open():
            item = json.loads(line)
            facts, rules = theory(item)
            known = closure(facts, rules)
            if has_conflict(known):
                raise ValueError(f"Original theory has a contradiction: {item['id']}")
            for qid, question in item["questions"].items():
                original = sample(item, qid)
                actual = label(known, parse_atom(question["representation"]))
                audit["original_questions_verified"] += 1
                if actual != original["label"]:
                    raise ValueError(f"Original label mismatch {original['id']}: {actual} != {original['label']}")
                refs[original["id"]] = references(item, qid)
                candidates.append((item, qid, original))
        annotations[f"depth-{depth}"] = refs
        selected = balanced_take(candidates, limit)
        audit["candidates_selected"] += len(selected)
        local_counts = Counter()
        deletion_cache = {}
        for item, qid, original in selected:
            facts, rules = theory(item)
            query = parse_atom(item["questions"][qid]["representation"])
            origin = f"depth-{depth}:{original['id']}"
            variants = []
            try:
                for condition, neutral in (("overlap", False), ("neutral", True)):
                    additions = distractors(item, qid, neutral)
                    for count in (1, 3):
                        known = closure(facts + [literal for literal, _ in additions[:count]], rules)
                        if has_conflict(known) or label(known, query) != original["label"]:
                            raise ValueError("Distractor changes logical consequences")
                        modified = sample(item, qid, additions=additions[:count])
                        modified["condition"] = f"{condition}_{count}"
                        variants.append(modified)
                if not fits([original, *variants], tokenizer):
                    raise ValueError("Input limits")
            except ValueError as error:
                audit[f"addition_excluded:{error}"] += 1
            else:
                for variant in [dict(original, condition="original"), *variants]:
                    variant.update(pair_id=f"addition:{origin}", suite="addition", origin_id=original["id"], origin_label=original["label"])
                    variant["id"] = f"addition:{origin}:{variant['condition']}"
                    rows.append(variant)
                local_counts["addition_pairs"] += 1

            if original["label"] == 2:
                audit["deletion_excluded:original_unknown"] += 1
                continue
            evidence = _proof_ids(item["questions"][qid])
            members = dict(units(item))

            def deleted_label(key):
                cache_key = (item["id"], key)
                if cache_key not in deletion_cache:
                    deletion_cache[cache_key] = closure(*theory(item, removed=[key]))
                return label(deletion_cache[cache_key], query)

            chosen = None
            for key in sorted(members, key=lambda k: digest(origin + k)):
                if key not in evidence or deleted_label(key) == original["label"]:
                    continue
                kind = "triple" if key.startswith("triple") else "rule"
                shams = [other for other in members if other not in evidence and other.startswith(kind) and deleted_label(other) == original["label"]]
                shams.sort(key=lambda other: (abs(len(members[other]["text"].split()) - len(members[key]["text"].split())), digest(other)))
                if shams:
                    chosen = key, shams[0]
                    break
            if chosen is None:
                audit["deletion_excluded:no_matched_critical_sham_pair"] += 1
                continue
            critical, sham = chosen
            changed = sample(item, qid, removed=[critical])
            changed["label"] = deleted_label(critical)
            changed["evidence_labels"] = [0] * len(changed["sentences"])
            control = sample(item, qid, removed=[sham])
            if not fits([original, changed, control], tokenizer):
                audit["deletion_excluded:input_limits"] += 1
                continue
            for condition, variant in (("original", dict(original)), ("critical_delete", changed), ("irrelevant_delete", control)):
                variant.update(pair_id=f"deletion:{origin}", suite="deletion", condition=condition, origin_id=original["id"], origin_label=original["label"], removed_critical=critical, removed_control=sham)
                variant["id"] = f"deletion:{origin}:{condition}"
                rows.append(variant)
            local_counts["deletion_pairs"] += 1
        by_depth[f"depth-{depth}"] = dict(local_counts)
        print(f"PREPARED {split} depth={depth} {dict(local_counts)}", flush=True)
    return rows, annotations, {"counts": dict(audit), "by_depth": by_depth}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", default="bert-base-uncased")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # Check intervention generation on development examples before preparing the test cohort.
    dev, _, dev_audit = generate(args.root, "dev", [0, 1, 2], tokenizer, 150)
    if not dev or not any(row["suite"] == "deletion" for row in dev):
        raise ValueError("Development validation did not produce both intervention families")
    write_json(args.out / "protocol.json", {**PROTOCOL, "development_audit": dev_audit})
    protocol_hash = hashlib.sha256((args.out / "protocol.json").read_bytes()).hexdigest()
    rows, annotations, test_audit = generate(args.root, "test", [3, 5], tokenizer, PROTOCOL["per_depth_limit"])
    for name, records in (("development", dev), ("interventions", rows)):
        with (args.out / f"{name}.jsonl").open("w") as handle:
            for record in records:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
    for name, value in annotations.items():
        write_json(args.out / f"annotations-{name}.json", value)
    write_json(args.out / "audit.json", {"protocol_sha256": protocol_hash, "development": dev_audit, "test": test_audit, "rows": len(rows), "interventions_sha256": hashlib.sha256((args.out / "interventions.jsonl").read_bytes()).hexdigest()})


if __name__ == "__main__":
    main()
