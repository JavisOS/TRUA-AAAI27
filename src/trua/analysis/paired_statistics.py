"""Paired, context-clustered statistics for the fixed-checkpoint A/B audit.

Arrays have shape (training seeds, aligned examples). No logits are ensembled.
Cluster intervals condition on those checkpoints: they quantify test-sample
uncertainty, not uncertainty from the population of possible training runs.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np


DEFAULT_SEEDS = (0, 1, 42)


def _matrix(values, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim == 1:
        result = result[None, :]
    if result.ndim != 2 or not all(result.shape):
        raise ValueError(f"{name} must be a nonempty seeds-by-examples array")
    if np.isinf(result).any():
        raise ValueError(f"{name} contains infinity")
    return result


def _seed_names(seeds, n: int) -> list[str]:
    names = [str(seed) for seed in seeds]
    if len(names) != n or len(set(names)) != n:
        raise ValueError("Seeds must uniquely identify every array row")
    return names


def _descriptive(values: np.ndarray, names: Sequence[str]) -> dict:
    finite = values[np.isfinite(values)]
    return {
        "per_seed": {name: float(value) if np.isfinite(value) else None for name, value in zip(names, values)},
        "mean": float(finite.mean()) if len(finite) else None,
        "sample_std": float(finite.std(ddof=1)) if len(finite) > 1 else None,
        "n_valid_seeds": int(len(finite)),
    }


def paired_summary(trua_values, content_values, seeds=DEFAULT_SEEDS) -> dict:
    """Summarize per-seed rates and TRUA-minus-content paired differences."""
    trua = np.asarray(trua_values, dtype=np.float64)
    content = np.asarray(content_values, dtype=np.float64)
    if trua.ndim != 1 or content.shape != trua.shape or not trua.size:
        raise ValueError("paired_summary requires equally sized nonempty vectors")
    if np.isinf(trua).any() or np.isinf(content).any():
        raise ValueError("Per-seed rates contain infinity")
    names = _seed_names(seeds, len(trua))
    delta = trua - content
    differences = _descriptive(delta, names)
    differences.update(
        per_seed_pp={name: float(value * 100) if np.isfinite(value) else None for name, value in zip(names, delta)},
        mean_pp=None if differences["mean"] is None else differences["mean"] * 100,
        sample_std_pp=None if differences["sample_std"] is None else differences["sample_std"] * 100,
    )
    return {
        "scale": "fraction; *_pp fields are percentage points",
        "trua": _descriptive(trua, names),
        "content_matched": _descriptive(content, names),
        "paired_difference": differences,
    }


def _rates(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan, dtype=np.float64), where=denominator > 0)


def summarize_aligned_metrics(trua_metrics: Mapping, content_metrics: Mapping, seeds=DEFAULT_SEEDS) -> dict:
    """Summarize matched A metrics; NaN excludes the same cases in both models."""
    if set(trua_metrics) != set(content_metrics):
        raise ValueError("Both methods must supply the same metric names")
    result = {}
    expected_shape = None
    for metric in trua_metrics:
        trua = _matrix(trua_metrics[metric], f"TRUA {metric}")
        content = _matrix(content_metrics[metric], f"content {metric}")
        if content.shape != trua.shape or (expected_shape is not None and trua.shape != expected_shape):
            raise ValueError("All model and metric arrays must have the same shape")
        expected_shape = trua.shape
        names = _seed_names(seeds, trua.shape[0])
        valid = np.isfinite(trua)
        if not np.array_equal(valid, np.isfinite(content)):
            raise ValueError(f"{metric} has different evaluation populations between methods")
        counts = valid.sum(axis=1)
        summary = paired_summary(_rates(np.nansum(trua, axis=1), counts), _rates(np.nansum(content, axis=1), counts), seeds)
        summary["n_by_seed"] = {name: int(n) for name, n in zip(names, counts)}
        result[metric] = summary
    return result


def _bootstrap_inputs(numerators, denominators, name):
    numerator = _matrix(numerators, f"{name} numerator")
    if denominators is None:
        denominator = np.isfinite(numerator).astype(np.float64)
    else:
        denominator = _matrix(denominators, f"{name} denominator")
        if denominator.shape != numerator.shape or not np.isfinite(denominator).all():
            raise ValueError("Denominators must be finite and match numerator shape")
    if np.any((denominator > 0) & ~np.isfinite(numerator)):
        raise ValueError("Missing numerator has a positive denominator")
    numerator = np.where(denominator > 0, numerator, 0.0)
    if np.any(denominator < 0) or np.any(numerator < 0) or np.any(numerator > denominator):
        raise ValueError("Rates require 0 <= numerator <= denominator")
    return numerator, denominator


def cluster_bootstrap_difference(
    trua_numerators,
    content_numerators,
    context_ids: Sequence,
    trua_denominators=None,
    content_denominators=None,
    repetitions: int = 5000,
    seed: int = 2026,
    chunk_size: int = 128,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    """Percentile CI for the mean paired seed difference, resampling theories.

    Every replicate samples G original contexts with replacement and includes
    every question/version in each sampled context. Identical multiplicities
    apply to both methods and every training seed. For conditional metrics,
    pass the common-correct mask as both denominators; ratios are recomputed
    within every replicate. Replicates with any empty seed denominator are
    excluded and counted, never replaced with zero or averaged over fewer seeds.
    """
    if repetitions < 1 or chunk_size < 1:
        raise ValueError("repetitions and chunk_size must be positive")
    tn, td = _bootstrap_inputs(trua_numerators, trua_denominators, "TRUA")
    cn, cd = _bootstrap_inputs(content_numerators, content_denominators, "content")
    if tn.shape != cn.shape or len(context_ids) != tn.shape[1]:
        raise ValueError("Both methods and context IDs must align")
    lookup = {}
    inverse = []
    for context in context_ids:
        if context is None:
            raise ValueError("Every example needs an original context identifier")
        if context not in lookup:
            lookup[context] = len(lookup)
        inverse.append(lookup[context])
    inverse = np.asarray(inverse, dtype=np.int64)
    n_contexts = len(lookup)
    grouped = [np.stack([np.bincount(inverse, weights=row, minlength=n_contexts) for row in matrix]) for matrix in (tn, td, cn, cd)]
    rng = np.random.default_rng(seed)
    probabilities = np.full(n_contexts, 1.0 / n_contexts)
    sampled_differences = []
    invalid = 0
    for start in range(0, repetitions, chunk_size):
        size = min(chunk_size, repetitions - start)
        counts = rng.multinomial(n_contexts, probabilities, size=size).astype(np.float64)
        t_num, t_den, c_num, c_den = [matrix @ counts.T for matrix in grouped]
        valid = np.all((t_den > 0) & (c_den > 0), axis=0)
        invalid += int((~valid).sum())
        if valid.any():
            sampled_differences.extend(((t_num[:, valid] / t_den[:, valid]) - (c_num[:, valid] / c_den[:, valid])).mean(axis=0).tolist())
        if progress is not None:
            progress(start + size, repetitions)
    estimates = np.asarray(sampled_differences, dtype=np.float64)
    observed = _rates(tn.sum(axis=1), td.sum(axis=1)) - _rates(cn.sum(axis=1), cd.sum(axis=1))
    observed_mean = float(observed.mean()) if np.isfinite(observed).all() else None
    limits = np.quantile(estimates, [0.025, 0.975]) * 100 if estimates.size else [None, None]
    return {
        "method": "paired percentile context-cluster bootstrap",
        "repetitions_requested": int(repetitions),
        "repetitions_valid": int(estimates.size),
        "repetitions_invalid_empty_denominator": invalid,
        "bootstrap_seed": int(seed),
        "n_contexts": n_contexts,
        "n_examples": int(tn.shape[1]),
        "n_training_seeds": int(tn.shape[0]),
        "observed_difference_pp": None if observed_mean is None else observed_mean * 100,
        "ci_level": 0.95,
        "ci_lower_pp": None if limits[0] is None else float(limits[0]),
        "ci_upper_pp": None if limits[1] is None else float(limits[1]),
        "scale": "percentage points (TRUA minus content)",
        "interpretation": "Test-context uncertainty conditional on the fixed checkpoints; training variability is reported separately by paired seed differences.",
    }


def summarize_deletions(
    trua_original,
    content_original,
    trua_decisive,
    content_decisive,
    trua_irrelevant,
    content_irrelevant,
    context_ids: Sequence,
    seeds=DEFAULT_SEEDS,
    repetitions: int = 5000,
    seed: int = 2026,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    """Compute D/I/P on shared original-correct cases, and J on the full pool.

    Inputs are correctness booleans, not predicted labels. Root evaluation must
    establish that decisive gold labels are Unknown and irrelevant labels are
    unchanged before constructing these arrays.
    """
    arrays = [_matrix(value, name) for value, name in zip(
        (trua_original, content_original, trua_decisive, content_decisive, trua_irrelevant, content_irrelevant),
        ("TRUA original", "content original", "TRUA decisive", "content decisive", "TRUA irrelevant", "content irrelevant"),
    )]
    shape = arrays[0].shape
    if any(array.shape != shape or not np.isin(array, (0, 1)).all() for array in arrays):
        raise ValueError("Deletion correctness arrays must be aligned and binary without missing values")
    names = _seed_names(seeds, shape[0])
    if len(context_ids) != shape[1]:
        raise ValueError("Context IDs must align with deletion pairs")
    to, co, td, cd, ti, ci = [array.astype(bool) for array in arrays]
    common = to & co
    counts = common.sum(axis=1)
    metrics = {}
    for name, trua, content in (("D", td, cd), ("I", ti, ci), ("P", td & ti, cd & ci)):
        metrics[name] = paired_summary(_rates((trua & common).sum(axis=1), counts), _rates((content & common).sum(axis=1), counts), seeds)
    return {
        "n_pairs": int(shape[1]),
        "seeds": list(seeds),
        "common_correct_n_by_seed": {name: int(n) for name, n in zip(names, counts)},
        "common_correct_definition": "Both methods answer the original correctly for that same training seed; both edited variants use this identical denominator.",
        "on_common_original_correct": metrics,
        "whole_pool": {
            "J": paired_summary((to & td & ti).mean(axis=1), (co & cd & ci).mean(axis=1), seeds),
            "original_accuracy": paired_summary(to.mean(axis=1), co.mean(axis=1), seeds),
        },
        "P_cluster_bootstrap": cluster_bootstrap_difference(td & ti & common, cd & ci & common, context_ids, common, common, repetitions=repetitions, seed=seed, progress=progress),
        "definitions": {"D": "Decisive deletion correct (Unknown)", "I": "Irrelevant deletion retains the original correct label", "P": "Both edited variants correct", "J": "Original and both edited variants correct on the full model-independent pool"},
    }
