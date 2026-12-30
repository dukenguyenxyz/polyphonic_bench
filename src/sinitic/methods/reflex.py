"""Fit and score the forward and bidirectional reflex predictors."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypeAlias, TypedDict, cast

import numpy as np
from torch import Tensor

from sinitic.data.dataset import MonoItem, PolyItem, LabeledPolyItem, reference_links
from sinitic.data.io import write_json
from sinitic.data.phonetic_normalization import Syllable, parse_baxter, parse_modern
from sinitic.data.varieties import Variety
from sinitic.evaluation import (
    LinkMetrics,
    PredictedLinks,
    Predictor,
    ReferenceLinks,
    collect_links,
    precision_recall_f1,
)
from sinitic.methods import reflex_network
from sinitic.methods.phonetic_distance import (
    Scorer,
    clts_joined_score,
    clts_joined_score_eq30,
    clts_joined_score_vbal37,
    joined_score,
    split_score,
)

# An isolated XXT worker installs its own metric names and scorers.
JOINED_METRIC = "modern-ipa-clts-joined-v1"
SPLIT_METRIC = "modern-ipa-dump-20261101"
SCORERS: dict[str, Scorer] = {
    JOINED_METRIC: clts_joined_score,
    "modern-ipa-clts-eq30-v1": clts_joined_score_eq30,
    "modern-ipa-clts-vbal37-v1": clts_joined_score_vbal37,
    "modern-ipa-joined-v1": joined_score,
    SPLIT_METRIC: split_score,
    "legacy": split_score,
}

# PolyItem ID, reading number, and optional forward and reverse distances.
ReflexLinkDistances: TypeAlias = tuple[str, str, float | None, float | None]
# Character, reading number, and variety identify a forward prediction request.
ForwardPredictionKey: TypeAlias = tuple[str, str, Variety]
# Upper bound on cells materialized in one 2D Bidirectional calibration chunk.
_MAX_2D_CALIBRATION_CELLS: int = 2_000_000


class ReflexFitReport(reflex_network.NetworkFitReport):
    """Extend the network diagnostics with parse failures and fitted link cutoffs."""

    distance_metric: str
    cutoff_mode: reflex_network.CutoffMode
    cutoffs_by_variety: dict[Variety, reflex_network.LinkCutoffs]
    mono_parse_failures: dict[str, int]
    development: reflex_network.LinkCutoffs


class _OptionalCheckpointFields(TypedDict, total=False):
    """Optional checkpoint fields added in Phase 3, absent from legacy checkpoints."""

    cutoff_mode: reflex_network.CutoffMode
    cutoffs_by_variety: dict[Variety, reflex_network.LinkCutoffs]


class ReflexCheckpoint(_OptionalCheckpointFields):
    """Store network weights, vocabulary, architecture, and calibrated link cutoffs."""

    distance_metric: str
    state_dict: dict[str, Tensor]
    vocab: list[str]
    hidden: int
    bidirectional: bool
    cutoffs: reflex_network.LinkCutoffs


def fit(
    train_items: list[MonoItem],
    dev_items: list[LabeledPolyItem],
    output_dir: Path,
    *,
    bidirectional: bool,
    epochs: int = reflex_network.DEFAULT_EPOCHS,
    batch_size: int = 128,
    hidden: int = 128,
    seed: int = 42,
    phonetic_lambda: float = 0.0,
    split_distance: bool = False,
    distance_metric: str | None = None,
    cutoff_mode: reflex_network.CutoffMode = reflex_network.DEFAULT_CUTOFF_MODE,
    max_training_pairs: int | None = None,
) -> ReflexFitReport:
    """Train the network, calibrate per-variety cutoffs on development, and save a checkpoint."""
    import torch

    if distance_metric is not None and split_distance:
        raise ValueError("Cannot combine split_distance=True with an explicit distance_metric")
    if cutoff_mode not in reflex_network.CUTOFF_MODES:
        raise ValueError(f"Unknown cutoff mode: {cutoff_mode!r}")
    metric = (
        distance_metric
        if distance_metric is not None
        else (SPLIT_METRIC if split_distance else JOINED_METRIC)
    )
    if metric not in SCORERS:
        raise ValueError(f"Unknown distance metric: {metric}")
    scorer = SCORERS[metric]
    training_pairs, skipped = _parse_training_pairs(train_items, max_training_pairs)
    references_by_item = reference_links(dev_items)
    items = [row.item for row in dev_items]
    variety_by_item: dict[str, Variety] = {row.item.item_id: row.item.variety for row in dev_items}

    def select_epoch(
        model: reflex_network.FormNetworks,
        vocab: reflex_network.Vocabulary,
        epoch: int,
    ) -> reflex_network.EpochSelection:
        """Return the supplied epoch's per-variety link cutoffs and development metrics."""
        scores = _scores(
            items, model, vocab, bidirectional, modern_ipa=metric != "legacy", scorer=scorer
        )
        return {
            "epoch": epoch,
            **_choose_cutoffs_by_variety(
                scores,
                references_by_item,
                variety_by_item,
                bidirectional,
                cutoff_mode=cutoff_mode,
                include_pooled=False,
            ),
        }

    model, vocab, training = reflex_network.train(
        training_pairs,
        bidirectional=bidirectional,
        epochs=epochs,
        batch_size=batch_size,
        hidden=hidden,
        seed=seed,
        phonetic_lambda=phonetic_lambda,
        scorer=scorer,
        selection_callback=select_epoch,
    )
    cutoffs = _choose_cutoffs_by_variety(
        _scores(
            items, model, vocab, bidirectional, modern_ipa=metric != "legacy", scorer=scorer
        ),
        references_by_item,
        variety_by_item,
        bidirectional,
        cutoff_mode=cutoff_mode,
    )
    cutoffs_by_variety = cutoffs.get("cutoffs_by_variety", {})
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temporary:
        checkpoint = Path(temporary) / "model.pt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "distance_metric": metric,
                "cutoff_mode": cutoff_mode,
                "vocab": vocab.tokens,
                "hidden": hidden,
                "bidirectional": bidirectional,
                "cutoffs": cutoffs,
                "cutoffs_by_variety": cutoffs_by_variety,
            },
            checkpoint,
        )
        checkpoint.replace(output_dir / "model.pt")
    summary: ReflexFitReport = {
        **training,
        "distance_metric": metric,
        "cutoff_mode": cutoff_mode,
        "cutoffs_by_variety": cutoffs_by_variety,
        "mono_parse_failures": dict(skipped),
        "development": cutoffs,
    }
    write_json(output_dir / "fit-summary.json", summary)
    return summary


def load(model_dir: Path, *, bidirectional: bool) -> Predictor:
    """Load a matching checkpoint and return a blind forward or bidirectional predictor."""
    import torch

    saved = cast(
        ReflexCheckpoint,
        torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True),
    )
    if saved["bidirectional"] != bidirectional:
        raise ValueError("Checkpoint belongs to the other reflex prediction method")
    vocab = reflex_network.Vocabulary(saved["vocab"])
    model = reflex_network.FormNetworks(
        len(vocab.tokens), saved["hidden"], bidirectional
    )
    model.load_state_dict(saved["state_dict"])
    model.eval()
    cutoffs = saved["cutoffs"]
    cutoffs_by_variety = saved.get("cutoffs_by_variety") or cutoffs.get("cutoffs_by_variety")
    metric = saved.get("distance_metric", "legacy")
    if metric == "modern-ipa-v1":
        raise ValueError("Refit this Reflex checkpoint to calibrate its cutoffs for dump-verified IPA")
    if metric not in SCORERS:
        raise ValueError(f"Unknown checkpoint distance metric: {metric}")

    scorer = SCORERS[metric]

    def predict(items: list[PolyItem]) -> PredictedLinks:
        """Return item links within each variety's calibrated distance cutoffs (or pooled fallback)."""
        scored = _scores(
            items, model, vocab, bidirectional, modern_ipa=metric != "legacy", scorer=scorer
        )
        if not cutoffs_by_variety:
            return _select(
                scored,
                cutoffs["forward_cutoff"],
                cutoffs["reverse_cutoff"],
            )
        variety_by_item = {item.item_id: item.variety for item in items}
        return _select_by_variety(
            scored,
            variety_by_item,
            cutoffs_by_variety,
            cutoffs["forward_cutoff"],
            cutoffs["reverse_cutoff"],
        )

    return predict


def _parse_training_pairs(
    rows: list[MonoItem], limit: int | None
) -> tuple[list[reflex_network.ParsedTrainingPair], Counter[str]]:
    """Return parsed training pairs in input order and failure counts, honoring an optional limit."""
    training_pairs: list[reflex_network.ParsedTrainingPair] = []
    skipped: Counter[str] = Counter()
    for row in rows:
        mc, mc_reason = parse_baxter(row.mc_baxter)
        modern, modern_reason = parse_modern(row.modern_spelling, row.variety)
        if mc is None or modern is None:
            skipped[mc_reason or modern_reason] += 1
            continue
        training_pairs.append(
            reflex_network.ParsedTrainingPair(row.character, row.variety, mc, modern, row.locality)
        )
        if limit is not None and len(training_pairs) >= limit:
            break
    return training_pairs, skipped


# Example call: _scores([item], model, vocab, bidirectional=True)
# item.character = "樂"
# item.variety = "cantonese"
# item.modern_spelling = "ngok6"
# item.candidate_mc_readings = [("1", "ngaewH"), ("2", "ngaewk"), ("3", "lak")]
# The pairs above stand for MCReading objects.
# The comments use ID as shorthand for the item's full ID.
def _scores(
    items: list[PolyItem],
    model: reflex_network.FormNetworks,
    vocab: reflex_network.Vocabulary,
    bidirectional: bool,
    *, modern_ipa: bool = True, scorer: Scorer | None = None,
) -> list[ReflexLinkDistances]:
    """Compute modern and reverse costs with the selected checkpoint scorer."""
    if scorer is None:
        scorer = SCORERS[JOINED_METRIC]
    mc: dict[ForwardPredictionKey, Syllable | None] = {}
    modern: dict[str, Syllable | None] = {}

    for item in items:  # One item: Cantonese 樂, "ngok6".
        for candidate in item.candidate_mc_readings:  # Visits "1", "2", "3".
            # For reading "2", this becomes ("樂", "2", "cantonese").
            key = item.character, candidate.reading_number, item.variety
            if key not in mc:
                # [0] takes the parsed syllable from the parser's result.
                # "1": ngaewH -> Syllable("ng", "aew",  "departing")
                # "2": ngaewk -> Syllable("ng", "aewk", "checked")
                # "3": lak    -> Syllable("l",  "ak",   "checked")
                mc[key] = parse_baxter(candidate.baxter)[0]

        # Parse the observed modern form once for the item.
        # modern[ID] = Syllable("ng", "ok", "6")
        modern[item.item_id] = parse_modern(item.modern_spelling, item.variety)[0]

    forward_keys = sorted(
        (key for key, form in mc.items() if form is not None),  # All three parsed.
        key=lambda key: (key[0], int(key[1]), key[2]),  # Keeps order "1", "2", "3".
    )

    # Build three requests, each pairing a parsed MC syllable with "cantonese".
    requests = [(cast(Syllable, mc[key]), key[2]) for key in forward_keys]

    # Suppose the model returns syllables corresponding to ngaau6, ngok6, lok6.
    # zip stores those predictions under the keys for "1", "2", "3", respectively.
    forward = dict(
        zip(forward_keys, reflex_network.predict(model, vocab, requests, "forward"))
    )

    reverse: dict[str, reflex_network.FormPrediction] = {}
    if bidirectional:  # True for this call.
        # known = [item], because "ngok6" parsed successfully.
        known = [item for item in items if modern[item.item_id] is not None]

        # One request: [(Syllable("ng", "ok", "6"), "cantonese")].
        requests = [
            (cast(Syllable, modern[item.item_id]), item.variety) for item in known
        ]

        # Suppose the model predicts Syllable("ng", "aewk", "checked") from ngok6.
        # zip stores that single prediction under ID.
        reverse = dict(
            zip(
                (item.item_id for item in known),
                reflex_network.predict(model, vocab, requests, "reverse"),
            )
        )

    scores: list[ReflexLinkDistances] = []
    for item in items:
        observed = modern[item.item_id]  # Parsed ngok6.
        predicted_mc, _ = reverse.get(item.item_id, (None, ""))  # Predicted ngaewk.

        for candidate in item.candidate_mc_readings:
            key = item.character, candidate.reading_number, item.variety
            predicted_modern, _ = forward.get(key, (None, ""))

            # Compare each forward prediction with the same observed ngok6.
            forward_distance = _distance(predicted_modern, observed,
                                         item.variety if modern_ipa else None, item.locality, scorer)

            # Compare the same reverse prediction with each candidate MC form.
            # "1": ngaewk vs ngaewH -> 0.3375
            # "2": ngaewk vs ngaewk -> 0.0
            # "3": ngaewk vs lak    -> 0.34375
            reverse_distance = _distance(predicted_mc, mc[key], scorer=scorer)

            scores.append(
                (
                    item.item_id,
                    candidate.reading_number,
                    forward_distance,
                    reverse_distance,
                )
            )

    # Returns one row per candidate in the original candidate order:
    return scores


def _distance(predicted: Syllable | None, observed: Syllable | None,
              variety: Variety | None = None, locality: str = "",
              scorer: Scorer = clts_joined_score) -> float | None:
    """Measure the two forms' feature distance, or return None for a missing form."""
    if predicted is None or observed is None:
        return None
    return scorer(predicted, observed, variety, locality)


def _select(
    scores: list[ReflexLinkDistances],
    forward_distance_cutoff: float,
    reverse_distance_cutoff: float | None,
) -> PredictedLinks:
    """Return links meeting at least one available inclusive distance cutoff."""
    return collect_links(
        (item_id, number)
        for item_id, number, forward_distance, reverse_distance in scores
        if (
            forward_distance is not None and forward_distance <= forward_distance_cutoff
        )
        or (
            reverse_distance_cutoff is not None
            and reverse_distance is not None
            and reverse_distance <= reverse_distance_cutoff
        )
    )


def _select_by_variety(
    scores: list[ReflexLinkDistances],
    variety_by_item: Mapping[str, Variety],
    cutoffs_by_variety: Mapping[Variety, reflex_network.LinkCutoffs],
    fallback_forward_cutoff: float,
    fallback_reverse_cutoff: float | None,
) -> PredictedLinks:
    """Return links meeting their variety's calibrated cutoffs, falling back to pooled cutoffs."""
    pairs: list[tuple[str, str]] = []
    for item_id, number, forward_distance, reverse_distance in scores:
        variety = variety_by_item.get(item_id)
        selected = cutoffs_by_variety.get(variety) if variety is not None else None
        forward_cutoff = (
            selected["forward_cutoff"] if selected is not None else fallback_forward_cutoff
        )
        reverse_cutoff = (
            selected["reverse_cutoff"] if selected is not None else fallback_reverse_cutoff
        )
        if (forward_distance is not None and forward_distance <= forward_cutoff) or (
            reverse_cutoff is not None
            and reverse_distance is not None
            and reverse_distance <= reverse_cutoff
        ):
            pairs.append((item_id, number))
    return collect_links(pairs)


def _deduplicate_scored_links(
    scores: list[ReflexLinkDistances],
    references_by_item: ReferenceLinks,
) -> tuple[list[float | None], list[float | None], list[bool]]:
    """Collapse duplicate (item_id, reading_number) rows to min distances and filter to reference items."""
    best_by_pair: dict[tuple[str, str], tuple[float | None, float | None]] = {}
    for item_id, number, forward_distance, reverse_distance in scores:
        if item_id not in references_by_item:
            continue
        key = (item_id, number)
        previous = best_by_pair.get(key)
        if previous is None:
            best_by_pair[key] = (forward_distance, reverse_distance)
        else:
            prev_f, prev_r = previous
            next_f = (
                forward_distance
                if prev_f is None
                else (prev_f if forward_distance is None else min(prev_f, forward_distance))
            )
            next_r = (
                reverse_distance
                if prev_r is None
                else (prev_r if reverse_distance is None else min(prev_r, reverse_distance))
            )
            best_by_pair[key] = (next_f, next_r)

    fwd_vals: list[float | None] = []
    rev_vals: list[float | None] = []
    is_pos: list[bool] = []
    for (item_id, number), (fwd, rev) in best_by_pair.items():
        fwd_vals.append(fwd)
        rev_vals.append(rev)
        is_pos.append(number in references_by_item[item_id])
    return fwd_vals, rev_vals, is_pos


def _candidate_grid(
    values: list[float | None], cutoff_mode: reflex_network.CutoffMode
) -> np.ndarray:
    """Return sorted candidate cutoff thresholds for the requested calibration mode."""
    if cutoff_mode == "grid-0.025":
        return np.arange(41, dtype=np.float64) / 40.0
    if cutoff_mode == "fine-0.005":
        return np.arange(201, dtype=np.float64) / 200.0
    if cutoff_mode == "exact":
        observed = {0.0}
        observed.update(val for val in values if val is not None)
        return np.array(sorted(observed), dtype=np.float64)
    raise ValueError(f"Unknown cutoff mode: {cutoff_mode!r}")


def _bin_indices(values: list[float | None], grid: np.ndarray) -> np.ndarray:
    """Map each optional distance to the first grid index >= value, or len(grid) if absent/above."""
    overflow = len(grid)
    if not values:
        return np.empty(0, dtype=np.int64)
    indices = np.full(len(values), overflow, dtype=np.int64)
    present_pos = [i for i, val in enumerate(values) if val is not None]
    if present_pos:
        present_vals = np.array([cast(float, values[i]) for i in present_pos], dtype=np.float64)
        indices[present_pos] = np.searchsorted(grid, present_vals, side="left")
    return indices


def _link_metrics_from_counts(tp: int, fp: int, fn: int) -> LinkMetrics:
    """Build a LinkMetrics dictionary from exact true/false positive and false negative counts."""
    precision, recall, f1 = precision_recall_f1(tp, fp, fn)
    return {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _choose_cutoffs(
    scores: list[ReflexLinkDistances],
    references_by_item: ReferenceLinks,
    bidirectional: bool,
    *,
    cutoff_mode: reflex_network.CutoffMode = reflex_network.DEFAULT_CUTOFF_MODE,
) -> reflex_network.LinkCutoffs:
    """Select distance cutoffs by development link F1, precision, then strictness.

    Uses a 1D sorted prefix sweep for Forward mode and a chunked 2D rank-histogram
    prefix sum for Bidirectional mode, matching exhaustive evaluation bit-for-bit.
    """
    if cutoff_mode not in reflex_network.CUTOFF_MODES:
        raise ValueError(f"Unknown cutoff mode: {cutoff_mode!r}")
    gold_total = sum(len(numbers) for numbers in references_by_item.values())
    fwd_vals, rev_vals, pos_list = _deduplicate_scored_links(scores, references_by_item)
    f_grid = _candidate_grid(fwd_vals, cutoff_mode)
    n_f = len(f_grid)
    fi = _bin_indices(fwd_vals, f_grid)
    is_pos = np.array(pos_list, dtype=bool)

    f_all = np.bincount(fi, minlength=n_f + 1)[:n_f].cumsum(dtype=np.int64)
    f_tp = np.bincount(fi[is_pos], minlength=n_f + 1)[:n_f].cumsum(dtype=np.int64)

    if not bidirectional:
        precision = np.divide(
            f_tp, f_all, out=np.zeros(n_f, dtype=np.float64), where=f_all > 0
        )
        recall = (
            f_tp / float(gold_total)
            if gold_total > 0
            else np.zeros(n_f, dtype=np.float64)
        )
        denom = precision + recall
        f1 = np.divide(
            2.0 * precision * recall,
            denom,
            out=np.zeros(n_f, dtype=np.float64),
            where=denom > 0.0,
        )
        max_f1 = float(f1.max())
        eligible = f1 == max_f1
        max_prec = float(precision[eligible].max())
        eligible &= precision == max_prec
        best_i = int(np.argmin(np.where(eligible, f_grid, np.inf)))
        best_tp = int(f_tp[best_i])
        best_fp = int(f_all[best_i]) - best_tp
        best_fn = gold_total - best_tp
        return {
            "forward_cutoff": float(f_grid[best_i]),
            "reverse_cutoff": None,
            "development_metrics": _link_metrics_from_counts(best_tp, best_fp, best_fn),
        }

    r_grid = _candidate_grid(rev_vals, cutoff_mode)
    n_r = len(r_grid)
    ri = _bin_indices(rev_vals, r_grid)
    r_all = np.bincount(ri, minlength=n_r + 1)[:n_r].cumsum(dtype=np.int64)
    r_tp = np.bincount(ri[is_pos], minlength=n_r + 1)[:n_r].cumsum(dtype=np.int64)

    both_mask = (fi < n_f) & (ri < n_r)
    both_fi = fi[both_mask]
    both_ri = ri[both_mask]
    both_pos = is_pos[both_mask]
    order = np.argsort(both_fi, kind="mergesort")
    both_fi = both_fi[order]
    both_ri = both_ri[order]
    both_pos = both_pos[order]

    chunk_rows = max(1, _MAX_2D_CALIBRATION_CELLS // max(1, n_r))
    running_both_all = np.zeros(n_r, dtype=np.int64)
    running_both_tp = np.zeros(n_r, dtype=np.int64)
    best: tuple[tuple[float, float, float], float, float, int, int, int] | None = None

    for i0 in range(0, n_f, chunk_rows):
        i1 = min(n_f, i0 + chunk_rows)
        rows = i1 - i0
        lo = int(np.searchsorted(both_fi, i0, side="left"))
        hi = int(np.searchsorted(both_fi, i1, side="left"))
        if lo < hi:
            c_fi = both_fi[lo:hi] - i0
            c_ri = both_ri[lo:hi]
            c_pos = both_pos[lo:hi]
            flat_idx = c_fi * n_r + c_ri
            chunk_all = np.bincount(flat_idx, minlength=rows * n_r).reshape(rows, n_r)
            chunk_tp = np.bincount(flat_idx[c_pos], minlength=rows * n_r).reshape(rows, n_r)
            both_all = running_both_all[None, :] + chunk_all.cumsum(axis=0, dtype=np.int64).cumsum(axis=1, dtype=np.int64)
            both_tp = running_both_tp[None, :] + chunk_tp.cumsum(axis=0, dtype=np.int64).cumsum(axis=1, dtype=np.int64)
        else:
            both_all = np.broadcast_to(running_both_all[None, :], (rows, n_r))
            both_tp = np.broadcast_to(running_both_tp[None, :], (rows, n_r))
        running_both_all = both_all[-1].copy()
        running_both_tp = both_tp[-1].copy()

        pred = f_all[i0:i1, None] + r_all[None, :] - both_all
        tp = f_tp[i0:i1, None] + r_tp[None, :] - both_tp
        precision = np.divide(
            tp, pred, out=np.zeros((rows, n_r), dtype=np.float64), where=pred > 0
        )
        recall = (
            tp / float(gold_total)
            if gold_total > 0
            else np.zeros((rows, n_r), dtype=np.float64)
        )
        denom = precision + recall
        f1 = np.divide(
            2.0 * precision * recall,
            denom,
            out=np.zeros((rows, n_r), dtype=np.float64),
            where=denom > 0.0,
        )
        max_f1 = float(f1.max())
        if best is not None and max_f1 < best[0][0]:
            continue
        eligible = f1 == max_f1
        max_prec = float(precision[eligible].max())
        if best is not None and (max_f1, max_prec) < best[0][:2]:
            continue
        eligible &= precision == max_prec
        strictness = f_grid[i0:i1, None] + r_grid[None, :]
        flat_best = int(np.argmin(np.where(eligible, strictness, np.inf)))
        ci, cj = divmod(flat_best, n_r)
        cand_f = float(f_grid[i0 + ci])
        cand_r = float(r_grid[cj])
        cand_tp = int(tp[ci, cj])
        cand_fp = int(pred[ci, cj]) - cand_tp
        cand_fn = gold_total - cand_tp
        cand_prec, _, cand_f1 = precision_recall_f1(cand_tp, cand_fp, cand_fn)
        rank = (cand_f1, cand_prec, -(cand_f + cand_r))
        if best is None or rank > best[0]:
            best = (rank, cand_f, cand_r, cand_tp, cand_fp, cand_fn)

    assert best is not None
    _, forward, reverse, best_tp, best_fp, best_fn = best
    return {
        "forward_cutoff": forward,
        "reverse_cutoff": reverse,
        "development_metrics": _link_metrics_from_counts(best_tp, best_fp, best_fn),
    }


def _choose_cutoffs_by_variety(
    scores: list[ReflexLinkDistances],
    references_by_item: ReferenceLinks,
    variety_by_item: Mapping[str, Variety],
    bidirectional: bool,
    *,
    cutoff_mode: reflex_network.CutoffMode = reflex_network.DEFAULT_CUTOFF_MODE,
    include_pooled: bool = True,
) -> reflex_network.LinkCutoffs:
    """Calibrate distance cutoffs independently per variety and report combined micro metrics."""
    refs_by_variety: defaultdict[Variety, dict[str, set[str]]] = defaultdict(dict)
    for item_id, ref_numbers in references_by_item.items():
        variety = variety_by_item.get(item_id)
        if variety is not None:
            refs_by_variety[variety][item_id] = set(ref_numbers)

    if not refs_by_variety:
        pooled = _choose_cutoffs(scores, references_by_item, bidirectional, cutoff_mode=cutoff_mode)
        return {
            **pooled,
            "cutoffs_by_variety": {},
            "cutoff_mode": cutoff_mode,
        }

    scores_by_variety: defaultdict[Variety, list[ReflexLinkDistances]] = defaultdict(list)
    for row in scores:
        variety = variety_by_item.get(row[0])
        if variety is not None and variety in refs_by_variety:
            scores_by_variety[variety].append(row)

    cutoffs_by_variety: dict[Variety, reflex_network.LinkCutoffs] = {}
    for variety in sorted(refs_by_variety):
        cutoffs_by_variety[variety] = _choose_cutoffs(
            scores_by_variety[variety],
            refs_by_variety[variety],
            bidirectional,
            cutoff_mode=cutoff_mode,
        )

    if len(cutoffs_by_variety) == 1:
        only_variety = next(iter(cutoffs_by_variety))
        only_cutoffs = cutoffs_by_variety[only_variety]
        return {
            "forward_cutoff": only_cutoffs["forward_cutoff"],
            "reverse_cutoff": only_cutoffs["reverse_cutoff"],
            "development_metrics": only_cutoffs["development_metrics"],
            "cutoffs_by_variety": cutoffs_by_variety,
            "cutoff_mode": cutoff_mode,
        }

    tp = sum(entry["development_metrics"]["true_positive"] for entry in cutoffs_by_variety.values())
    fp = sum(entry["development_metrics"]["false_positive"] for entry in cutoffs_by_variety.values())
    fn = sum(entry["development_metrics"]["false_negative"] for entry in cutoffs_by_variety.values())
    if not include_pooled:
        first_cutoffs = next(iter(cutoffs_by_variety.values()))
        return {
            "forward_cutoff": first_cutoffs["forward_cutoff"],
            "reverse_cutoff": first_cutoffs["reverse_cutoff"],
            "development_metrics": _link_metrics_from_counts(tp, fp, fn),
            "cutoffs_by_variety": cutoffs_by_variety,
            "cutoff_mode": cutoff_mode,
        }
    pooled = _choose_cutoffs(scores, references_by_item, bidirectional, cutoff_mode=cutoff_mode)
    return {
        "forward_cutoff": pooled["forward_cutoff"],
        "reverse_cutoff": pooled["reverse_cutoff"],
        "development_metrics": _link_metrics_from_counts(tp, fp, fn),
        "cutoffs_by_variety": cutoffs_by_variety,
        "cutoff_mode": cutoff_mode,
    }
