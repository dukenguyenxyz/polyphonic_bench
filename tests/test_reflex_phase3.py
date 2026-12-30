"""Tests for Phase 3 Reflex upgrades: vectorized cutoffs, per-variety calibration, epochs=30."""

from __future__ import annotations

import inspect
import json
import random
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import pytest

from sinitic.data.dataset import LabeledPolyItem, MCReading, MonoItem, PolyItem
from sinitic.data.phonetic_normalization import Syllable
from sinitic.data.varieties import Variety
from sinitic.evaluation import LinkMetrics, ReferenceLinks, link_metrics


@pytest.fixture(scope="module")
def reflex_env() -> SimpleNamespace:
    """Load Reflex modules with single-threaded Torch."""
    torch = pytest.importorskip("torch")
    from sinitic.methods import reflex, reflex_network

    torch.set_num_threads(1)
    return SimpleNamespace(torch=torch, reflex=reflex, net=reflex_network)


def _brute_force_choose_cutoffs(
    reflex_mod: object,
    scores: list[tuple[str, str, float | None, float | None]],
    references_by_item: ReferenceLinks,
    bidirectional: bool,
    cutoff_mode: str,
) -> dict[str, object]:
    """Exhaustive reference implementation of _choose_cutoffs for equivalence checks."""
    if cutoff_mode == "grid-0.025":
        f_grid = [i / 40 for i in range(41)]
        r_grid: list[float | None] = [i / 40 for i in range(41)] if bidirectional else [None]
    elif cutoff_mode == "fine-0.005":
        f_grid = [i / 200 for i in range(201)]
        r_grid = [i / 200 for i in range(201)] if bidirectional else [None]
    elif cutoff_mode == "exact":
        f_obs = {0.0}
        r_obs = {0.0}
        for item_id, _, f, r in scores:
            if item_id not in references_by_item:
                continue
            if f is not None:
                f_obs.add(f)
            if r is not None:
                r_obs.add(r)
        f_grid = sorted(f_obs)
        r_grid = sorted(r_obs) if bidirectional else [None]
    else:
        raise ValueError(cutoff_mode)

    best: tuple[tuple[float, float, float], float, float | None, LinkMetrics] | None = None
    for fwd in f_grid:
        for rev in r_grid:
            links = reflex_mod._select(scores, fwd, rev)  # type: ignore[attr-defined]
            metrics = link_metrics(references_by_item, links)
            rank = (metrics["f1"], metrics["precision"], -(fwd + (rev or 0.0)))
            if best is None or rank > best[0]:
                best = (rank, fwd, rev, metrics)
    assert best is not None
    _, forward, reverse, metrics = best
    return {
        "forward_cutoff": forward,
        "reverse_cutoff": reverse,
        "development_metrics": metrics,
    }


def _random_scores_and_refs(
    seed: int,
    n_items: int,
    max_candidates: int = 4,
    *,
    include_duplicates: bool = False,
    include_unreferenced: bool = False,
) -> tuple[list[tuple[str, str, float | None, float | None]], dict[str, set[str]]]:
    """Generate deterministic random candidate distances with None, ties, and edge cases."""
    rng = random.Random(seed)
    scores: list[tuple[str, str, float | None, float | None]] = []
    refs: dict[str, set[str]] = {}
    pool = [0.0, 0.005, 0.025, 0.05, 0.111, 0.125, 0.2, 0.25, 0.333, 0.5, 0.75, 1.0, 1.15]
    for i in range(n_items):
        item_id = f"item-{i}"
        k = rng.randint(1, max_candidates)
        gold_count = rng.randint(1, k)
        refs[item_id] = {str(n) for n in rng.sample(range(1, k + 1), gold_count)}
        for c in range(1, k + 1):
            num = str(c)
            fwd = None if rng.random() < 0.18 else rng.choice(pool)
            rev = None if rng.random() < 0.18 else rng.choice(pool)
            scores.append((item_id, num, fwd, rev))
            if include_duplicates and rng.random() < 0.15:
                fwd2 = None if rng.random() < 0.2 else rng.choice(pool)
                rev2 = None if rng.random() < 0.2 else rng.choice(pool)
                scores.append((item_id, num, fwd2, rev2))
    if include_unreferenced:
        scores.append(("unreferenced-item", "1", 0.0, 0.0))
    return scores, refs


@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.parametrize("cutoff_mode", ["exact", "fine-0.005", "grid-0.025"])
@pytest.mark.parametrize("seed", [1, 7, 42])
def test_vectorized_choose_cutoffs_matches_brute_force_bit_for_bit(
    reflex_env: SimpleNamespace,
    bidirectional: bool,
    cutoff_mode: str,
    seed: int,
) -> None:
    """Fast vectorized _choose_cutoffs matches brute-force loop bit-for-bit across all modes."""
    scores, refs = _random_scores_and_refs(
        seed,
        n_items=25,
        include_duplicates=True,
        include_unreferenced=True,
    )
    fast = reflex_env.reflex._choose_cutoffs(
        scores, refs, bidirectional, cutoff_mode=cutoff_mode
    )
    expected = _brute_force_choose_cutoffs(
        reflex_env.reflex, scores, refs, bidirectional, cutoff_mode
    )
    assert fast == expected


@pytest.mark.parametrize("cutoff_mode", ["exact", "fine-0.005", "grid-0.025"])
def test_vectorized_choose_cutoffs_edge_cases_and_chunked_2d(
    reflex_env: SimpleNamespace,
    cutoff_mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Handle empty inputs, all-None distances, zero-TP, and multi-chunk 2D sweeps identically."""
    choose = reflex_env.reflex._choose_cutoffs
    # Empty scores & empty refs
    assert choose([], {}, True, cutoff_mode=cutoff_mode) == _brute_force_choose_cutoffs(
        reflex_env.reflex, [], {}, True, cutoff_mode
    )
    # All None distances with non-empty refs (zero TP)
    all_none = [("a", "1", None, None), ("a", "2", None, None)]
    refs = {"a": {"1"}}
    assert choose(all_none, refs, True, cutoff_mode=cutoff_mode) == _brute_force_choose_cutoffs(
        reflex_env.reflex, all_none, refs, True, cutoff_mode
    )
    # Multi-chunk 2D verification
    scores, r_refs = _random_scores_and_refs(99, n_items=20)
    monkeypatch.setattr(reflex_env.reflex, "_MAX_2D_CALIBRATION_CELLS", 25)
    chunked = choose(scores, r_refs, True, cutoff_mode=cutoff_mode)
    expected = _brute_force_choose_cutoffs(
        reflex_env.reflex, scores, r_refs, True, cutoff_mode
    )
    assert chunked == expected


def test_vectorized_choose_cutoffs_dev_scale_performance(reflex_env: SimpleNamespace) -> None:
    """Bidirectional 200x200 fine-0.005 and exact run in milliseconds on dev-sized inputs."""
    rng = random.Random(123)
    n_pairs = 6000
    # Realistic discrete CLTS distance values (~300 distinct values per direction)
    distinct = [round(i / 300, 6) for i in range(301)]
    scores: list[tuple[str, str, float | None, float | None]] = []
    refs: dict[str, set[str]] = {}
    for i in range(n_pairs // 3):
        item_id = f"d-{i}"
        refs[item_id] = {"1"}
        for c in ("1", "2", "3"):
            f = None if rng.random() < 0.05 else rng.choice(distinct)
            r = None if rng.random() < 0.05 else rng.choice(distinct)
            scores.append((item_id, c, f, r))

    t0 = perf_counter()
    res_fine = reflex_env.reflex._choose_cutoffs(scores, refs, True, cutoff_mode="fine-0.005")
    elapsed_fine = perf_counter() - t0

    t1 = perf_counter()
    res_exact = reflex_env.reflex._choose_cutoffs(scores, refs, True, cutoff_mode="exact")
    elapsed_exact = perf_counter() - t1

    assert elapsed_fine < 1.0, f"fine-0.005 too slow: {elapsed_fine:.3f}s"
    assert elapsed_exact < 1.0, f"exact too slow: {elapsed_exact:.3f}s"
    assert res_fine["development_metrics"]["f1"] >= 0.0
    assert res_exact["development_metrics"]["f1"] >= 0.0


def test_choose_cutoffs_by_variety_outperforms_pooled_when_varieties_differ(
    reflex_env: SimpleNamespace,
) -> None:
    """Native per-variety calibration assigns distinct cutoffs to varieties with different scales."""
    # Mandarin positive at 0.05, negative at 0.15; Cantonese positive at 0.40, negative at 0.60
    scores = [
        ("m1", "1", 0.05, None),
        ("m1", "2", 0.15, None),
        ("m2", "1", 0.05, None),
        ("m2", "2", 0.15, None),
        ("c1", "1", 0.40, None),
        ("c1", "2", 0.60, None),
        ("c2", "1", 0.40, None),
        ("c2", "2", 0.60, None),
    ]
    refs: dict[str, set[str]] = {"m1": {"1"}, "m2": {"1"}, "c1": {"1"}, "c2": {"1"}}
    varieties: dict[str, Variety] = {
        "m1": "mandarin",
        "m2": "mandarin",
        "c1": "cantonese",
        "c2": "cantonese",
    }
    pooled = reflex_env.reflex._choose_cutoffs(scores, refs, False, cutoff_mode="fine-0.005")
    per_var = reflex_env.reflex._choose_cutoffs_by_variety(
        scores, refs, varieties, False, cutoff_mode="fine-0.005"
    )
    assert per_var["cutoffs_by_variety"]["mandarin"]["forward_cutoff"] == pytest.approx(0.05)
    assert per_var["cutoffs_by_variety"]["cantonese"]["forward_cutoff"] == pytest.approx(0.40)
    assert per_var["development_metrics"]["f1"] == 1.0
    assert per_var["development_metrics"]["f1"] > pooled["development_metrics"]["f1"]
    assert per_var["cutoff_mode"] == "fine-0.005"


def test_fit_persists_per_variety_cutoffs_and_legacy_checkpoints_remain_compatible(
    reflex_env: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fit() saves cutoffs_by_variety & cutoff_mode; load() applies them and supports legacy ckpts."""
    reflex = reflex_env.reflex
    net = reflex_env.net
    torch = reflex_env.torch

    # Default epoch ceiling is 30
    assert net.DEFAULT_EPOCHS == 30
    assert inspect.signature(net.train).parameters["epochs"].default == 30
    assert inspect.signature(reflex.fit).parameters["epochs"].default == 30

    train_items = [
        MonoItem(f"t-{ch}-m", ch, "mandarin", "mā", "ma") for ch in "甲乙丙丁"
    ] + [
        MonoItem(f"t-{ch}-c", ch, "cantonese", "ma1", "ma") for ch in "甲乙丙丁"
    ]
    dev_items = [
        LabeledPolyItem(
            PolyItem("d-m", "山", "mandarin", "mā", (MCReading("1", "ma"),), 1),
            frozenset({"1"}),
        ),
        LabeledPolyItem(
            PolyItem("d-c", "山", "cantonese", "ma1", (MCReading("1", "ma"),), 1),
            frozenset({"1"}),
        ),
    ]
    model_dir = tmp_path / "new-model"
    summary = reflex.fit(
        train_items,
        dev_items,
        model_dir,
        bidirectional=False,
        epochs=1,
        hidden=8,
        cutoff_mode="exact",
    )
    assert summary["cutoff_mode"] == "exact"
    assert set(summary["cutoffs_by_variety"]) == {"mandarin", "cantonese"}
    assert set(summary["history"][0]["development_matching"]["cutoffs_by_variety"]) == {
        "mandarin",
        "cantonese",
    }

    disk_summary = json.loads((model_dir / "fit-summary.json").read_text(encoding="utf-8"))
    assert disk_summary["cutoff_mode"] == "exact"
    assert set(disk_summary["cutoffs_by_variety"]) == {"mandarin", "cantonese"}

    ckpt = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True)
    assert ckpt["cutoff_mode"] == "exact"
    assert set(ckpt["cutoffs_by_variety"]) == {"mandarin", "cantonese"}

    # Verify load() uses variety-specific cutoffs by saving custom per-variety cutoffs
    ckpt["cutoffs_by_variety"] = {
        "mandarin": {
            "forward_cutoff": 0.05,
            "reverse_cutoff": None,
            "development_metrics": summary["development"]["development_metrics"],
        },
        "cantonese": {
            "forward_cutoff": 0.50,
            "reverse_cutoff": None,
            "development_metrics": summary["development"]["development_metrics"],
        },
    }
    ckpt["cutoffs"]["forward_cutoff"] = 0.05
    torch.save(ckpt, model_dir / "model.pt")
    monkeypatch.setattr(
        reflex,
        "_scores",
        lambda items, *a, **kw: [(it.item_id, "1", 0.25, None) for it in items],
    )
    predictor = reflex.load(model_dir, bidirectional=False)
    items = [
        PolyItem("p-m", "工", "mandarin", "mā", (MCReading("1", "ma"),), 1),
        PolyItem("p-c", "工", "cantonese", "ma1", (MCReading("1", "ma"),), 1),
        # Unseen variety falls back to top-level forward_cutoff=0.05
        PolyItem("p-h", "工", "southern_min_hokkien", "ma", (MCReading("1", "ma"),), 1),
    ]
    assert predictor(items) == {"p-c": {"1"}}

    # Verify legacy checkpoint without cutoffs_by_variety or cutoff_mode still loads identically
    legacy_dir = tmp_path / "legacy-model"
    legacy_dir.mkdir()
    legacy_ckpt = {
        "state_dict": ckpt["state_dict"],
        "distance_metric": ckpt["distance_metric"],
        "vocab": ckpt["vocab"],
        "hidden": ckpt["hidden"],
        "bidirectional": False,
        "cutoffs": {"forward_cutoff": 0.30, "reverse_cutoff": None},
    }
    torch.save(legacy_ckpt, legacy_dir / "model.pt")
    legacy_pred = reflex.load(legacy_dir, bidirectional=False)
    assert legacy_pred(items) == {"p-m": {"1"}, "p-c": {"1"}, "p-h": {"1"}}
