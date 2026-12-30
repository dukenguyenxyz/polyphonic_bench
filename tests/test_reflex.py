"""Check reflex link scoring and the shared recurrent encoder/decoder on CPU."""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from sinitic.data.dataset import MonoItem, MCReading, PolyItem
from sinitic.data.phonetic_normalization import Syllable
from sinitic.data.varieties import Variety
from sinitic.methods import phonetic_distance as distance

if TYPE_CHECKING:
    from sinitic.methods import reflex_network


MC = Syllable("m", "a", "level")
MODERN = Syllable("m", "a", "1")
MANDARIN: Variety = "mandarin"
CANTONESE: Variety = "cantonese"


@pytest.fixture(scope="module")
def network() -> Iterator[SimpleNamespace]:
    """Yield the reflex modules with Torch limited to one CPU thread for the tests."""
    torch = pytest.importorskip("torch")
    from sinitic.methods import reflex, reflex_network

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield SimpleNamespace(torch=torch, reflex=reflex, net=reflex_network)
    torch.set_num_threads(previous)


def test_parse_training_pairs_skips_invalid_pairs_before_applying_limit(network: SimpleNamespace) -> None:
    """Parse anchors skips invalid pairs before applying limit."""
    rows = [
        MonoItem("a", "甲", MANDARIN, "", "!"),
        MonoItem("b", "乙", MANDARIN, "", "ma"),
        MonoItem("c", "丙", MANDARIN, "mā", "ma"),
        MonoItem("d", "丁", CANTONESE, "ma1", "ma"),
        MonoItem("e", "戊", MANDARIN, "", "ma"),
    ]
    parsed, skipped = network.reflex._parse_training_pairs(rows, 1)
    assert parsed == [network.net.ParsedTrainingPair("丙", MANDARIN, MC, MODERN)]
    assert skipped == {"invalid_baxter_notation": 1, "no_item": 1}

    parsed, skipped = network.reflex._parse_training_pairs(rows, None)
    assert [anchor.variety for anchor in parsed] == [MANDARIN, CANTONESE]
    assert skipped == {"invalid_baxter_notation": 1, "no_item": 2}


@pytest.mark.parametrize("bidirectional", [False, True])
def test_scores_deduplicate_forward_requests_and_preserve_missing_distances(
    network: SimpleNamespace, bidirectional: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scores deduplicate forward requests and preserve missing distances."""
    candidates = (MCReading("10", "na"), MCReading("2", "ma"), MCReading("3", "!"))
    items = [
        PolyItem("valid", "甲", MANDARIN, "mā", candidates, 1),
        PolyItem("invalid", "甲", MANDARIN, "!", candidates, 2),
        PolyItem("other-variety", "甲", CANTONESE, "ma1", (MCReading("2", "ma"),), 1),
    ]
    calls = []

    def predict(
        model: reflex_network.FormNetworks,
        vocab: reflex_network.Vocabulary,
        requests: list[tuple[Syllable, Variety]],
        direction: reflex_network.Direction,
    ) -> list[reflex_network.FormPrediction]:
        """Supply fixture syllables and diagnostics in request order."""
        calls.append((direction, requests))
        if direction == "forward":
            return [(MODERN, ""), (MODERN, ""), (None, "unknown_input_token")]
        return [(MC, ""), (None, "unknown_input_token")]

    monkeypatch.setattr(network.net, "predict", predict)
    scores = network.reflex._scores(items, None, None, bidirectional)
    forward_requests = [
        ("forward", [(MC, CANTONESE), (MC, MANDARIN), (Syllable("n", "a", "level"), MANDARIN)])
    ]
    reverse_requests = [("reverse", [(MODERN, MANDARIN), (MODERN, CANTONESE)])]
    assert calls == forward_requests + (reverse_requests if bidirectional else [])
    assert scores == [
        ("valid", "10", None, pytest.approx(0.053125) if bidirectional else None),
        ("valid", "2", 0.0, 0.0 if bidirectional else None),
        ("valid", "3", None, None),
        ("invalid", "10", None, None),
        ("invalid", "2", None, None),
        ("invalid", "3", None, None),
        ("other-variety", "2", 0.0, None),
    ]
    if bidirectional:
        legacy_scores = network.reflex._scores(
            items, None, None, True, scorer=distance.joined_score
        )
        assert legacy_scores[0] == ("valid", "10", None, pytest.approx(0.153125))


def test_select_uses_either_available_direction_and_includes_boundary(network: SimpleNamespace) -> None:
    """Select uses either available direction and includes boundary."""
    scores = [
        ("x", "1", 0.5, None), ("x", "2", 0.6, 0.25), ("x", "3", None, 0.25),
        ("x", "4", None, None), ("x", "5", 0.6, 0.3), ("y", "1", 0.5, 0.25),
    ]
    assert network.reflex._select(scores, 0.5, None) == {"x": {"1"}, "y": {"1"}}
    assert network.reflex._select(scores, 0.5, 0.25) == {"x": {"1", "2", "3"}, "y": {"1"}}


@pytest.mark.parametrize(("bidirectional", "cutoffs", "f1"), [
    (False, (0.125, None), 2 / 3),
    (True, (0.125, 0.25), 1.0),
])
def test_choose_cutoffs_rewards_recall_and_keeps_the_smallest_winning_grid_point(
    network: SimpleNamespace, bidirectional: bool, cutoffs: tuple[float, float | None], f1: float,
) -> None:
    """Choose cutoffs rewards recall and keeps the smallest winning grid point."""
    scores = [("x", "1", 0.125, None), ("x", "2", None, 0.25),
              ("x", "3", 0.175, None), ("x", "4", None, 0.275)]
    result = network.reflex._choose_cutoffs(scores, {"x": {"1", "2"}}, bidirectional)
    assert (result["forward_cutoff"], result["reverse_cutoff"]) == cutoffs
    assert result["development_metrics"]["f1"] == pytest.approx(f1)
    assert result["development_metrics"]["precision"] == 1.0


def test_choose_cutoffs_breaks_f1_ties_by_precision_and_defaults_to_zero(
    network: SimpleNamespace,
) -> None:
    """Choose cutoffs breaks F1 ties by precision and defaults to zero."""
    choose = network.reflex._choose_cutoffs
    scores = [("x", "1", 0.125, None), ("x", "2", 0.25, None),
              ("x", "3", 0.25, None), ("x", "4", 0.25, None)]
    result = choose(scores, {"x": {"1", "2"}}, False)
    assert result["forward_cutoff"] == 0.125
    assert result["development_metrics"]["precision"] == 1.0
    empty = choose([], {}, True)
    assert (empty["forward_cutoff"], empty["reverse_cutoff"]) == (0.0, 0.0)
    assert empty["development_metrics"]["f1"] == 0.0


@pytest.fixture
def parsed_anchors(network: SimpleNamespace) -> list[reflex_network.ParsedTrainingPair]:
    """Return parsed anchors for Mandarin and Cantonese."""
    return [
        network.net.ParsedTrainingPair("甲", MANDARIN, MC, MODERN),
        network.net.ParsedTrainingPair("丙", CANTONESE, MC, Syllable("m", "a", "3")),
    ]


def test_vocabulary_namespaces_tokens_caches_masks_and_round_trips_forms(
    network: SimpleNamespace, parsed_anchors: list[reflex_network.ParsedTrainingPair]
) -> None:
    """Vocabulary namespaces tokens caches masks and round trips forms."""
    net, torch = network.net, network.torch
    vocab = net.Vocabulary.from_training_pairs(parsed_anchors)
    assert vocab.tokens == net.Vocabulary.from_training_pairs(parsed_anchors[::-1]).tokens
    assert vocab.tokens[:3] == ["<pad>", "<bos>", "<unk>"]
    assert net.form_tokens(MC, "MC") == ("MC||O|m", "MC||R|a", "MC||T|level")
    assert net.token("MOD", "onset", "m", MANDARIN) == "MOD|mandarin|O|m"
    assert [vocab.tokens[index] for index in vocab.source(MC, "MC", MANDARIN)] == [
        "<bos>", "LANG|mandarin", "MC||O|m", "MC||R|a", "MC||T|level"
    ]
    assert vocab.source(MC, "MC", "unknown") is None
    assert vocab.source(Syllable("k", "a", "level"), "MC", MANDARIN) is None
    assert vocab.source(MODERN, "MOD", CANTONESE) is None
    for anchor in parsed_anchors:
        ids = vocab.target(anchor.modern_syllable, "MOD", anchor.variety)
        assert vocab.decode(ids) == anchor.modern_syllable
        for part, token_id in zip(net.COMPONENTS, ids):
            assert vocab.allowed("MOD", part, anchor.variety) == [token_id]
            mask = vocab.mask("MOD", part, anchor.variety)
            assert mask.dtype == torch.bool and mask.nonzero().flatten().tolist() == [token_id]
    assert vocab.allowed("MC", "onset", MANDARIN) == vocab.allowed("MC", "onset", CANTONESE)
    assert vocab.allowed("MOD", "tone", "unknown") == []
    assert not vocab.mask("MOD", "tone", "unknown").any()
    with pytest.raises(KeyError):
        vocab.target(MODERN, "MOD", CANTONESE)


@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_batch_and_transducer_enforce_component_and_variety_masks(
    network: SimpleNamespace,
    parsed_anchors: list[reflex_network.ParsedTrainingPair],
    direction: reflex_network.Direction,
) -> None:
    """Batch and transducer enforce component and variety masks."""
    net, torch = network.net, network.torch
    vocab = net.Vocabulary.from_training_pairs(parsed_anchors)
    model = net.FormNetworks(len(vocab.tokens), hidden=4, bidirectional=True)
    assert model.forward_net.embedding is model.reverse_net.embedding
    sources, targets, allowed = net.batch_tensors(parsed_anchors, vocab, direction)
    assert sources.shape == (2, 5)
    assert targets.shape == (2, 3)
    assert all(mask.shape == (2, len(vocab.tokens)) for mask in allowed)
    expected = [anchor.modern_syllable if direction == "forward" else anchor.mc_syllable for anchor in parsed_anchors]
    assert [vocab.decode(ids) for ids in targets.tolist()] == expected
    transducer = model.forward_net if direction == "forward" else model.reverse_net
    with torch.no_grad():
        transducer.output.bias[0] = 1000  # The globally highest logit is forbidden by every mask.
    loss, predictions = transducer.steps(sources, targets, allowed)
    assert loss.item() == 0.0
    loss.backward()
    assert torch.equal(predictions, targets)
    loss, predictions = transducer.steps(sources, None, allowed)
    assert loss is None and torch.equal(predictions, targets)


@pytest.mark.parametrize(("characters", "held_out"), [
    ("甲乙丙", "乙"), ("甲丙", min("甲丙")), ("乙水", min("乙水")),
])
def test_split_training_pairs_by_character_never_splits_a_character(
    network: SimpleNamespace, characters: str, held_out: str
) -> None:
    """Split anchor characters never splits a character."""
    rows = [network.net.ParsedTrainingPair(char, variety, MC, MODERN)
            for char in characters for variety in (MANDARIN, CANTONESE)]
    train, dev = network.net.split_training_pairs_by_character(rows)
    assert train == [row for row in rows if row.character != held_out]
    assert dev == [row for row in rows if row.character == held_out]
    with pytest.raises(ValueError, match="at least two"):
        network.net.split_training_pairs_by_character(rows[:2])


def test_predict_preserves_request_order_across_batches_and_reports_unknown_inputs(
    network: SimpleNamespace, parsed_anchors: list[reflex_network.ParsedTrainingPair],
) -> None:
    """Predict preserves request order across batches and reports unknown inputs."""
    net = network.net
    vocab = net.Vocabulary.from_training_pairs(parsed_anchors)
    model = net.FormNetworks(len(vocab.tokens), hidden=4, bidirectional=True)
    assert net.predict(model, vocab, [
        (MC, CANTONESE), (MC, "unknown"), (MC, MANDARIN), (MODERN, MANDARIN),
    ], "forward", batch_size=1) == [
        (parsed_anchors[1].modern_syllable, ""), (None, "unknown_input_token"),
        (MODERN, ""), (None, "unknown_input_token"),
    ]
    assert net.predict(model, vocab, [(MODERN, MANDARIN)], "reverse") == [(MC, "")]
    assert net.predict(model, vocab, [], "forward") == []
    forward = net.FormNetworks(len(vocab.tokens), hidden=4, bidirectional=False)
    with pytest.raises(ValueError, match="no reverse predictor"):
        net.predict(forward, vocab, [], "reverse")
    with pytest.raises(ValueError, match="No output tokens for mandarin/onset"):
        net.predict(forward, net.Vocabulary([*net.SPECIAL, "LANG|mandarin", *net.form_tokens(MC, "MC")]),
                    [(MC, MANDARIN)], "forward")


def test_train_epoch_only_updates_parameters_when_training(network: SimpleNamespace) -> None:
    """Train epoch only updates parameters when training."""
    net, torch = network.net, network.torch
    anchors = [
        net.ParsedTrainingPair("甲", MANDARIN, MC, MODERN),
        net.ParsedTrainingPair("丙", MANDARIN, MC, Syllable("m", "a", "2")),
    ]
    vocab = net.Vocabulary.from_training_pairs(anchors)
    model = net.FormNetworks(len(vocab.tokens), hidden=4, bidirectional=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    original = [parameter.detach().clone() for parameter in model.parameters()]
    holdout_loss = net.train_epoch(model, anchors, vocab, None, 1, True, 42)
    assert math.isfinite(holdout_loss) and holdout_loss > 0
    assert not model.training
    assert all(torch.equal(old, new) for old, new in zip(original, model.parameters()))
    train_loss = net.train_epoch(model, anchors, vocab, optimizer, 1, True, 42)
    assert math.isfinite(train_loss) and train_loss > 0
    assert model.training
    assert any(not torch.equal(old, new) for old, new in zip(original, model.parameters()))


def test_sampled_phonetic_gradient_agrees_with_exact_expected_distance(network: SimpleNamespace) -> None:
    torch, net = network.torch, network.net
    logits = torch.tensor([-0.4, 0.2, 1.0], requires_grad=True)
    log_probs = logits.log_softmax(0)
    costs = torch.tensor([0.0, 0.15, 0.8])
    exact = log_probs.exp() @ costs
    # Average the estimator over every possible ordered pair of independent draws.
    estimate = 0
    for i in range(3):
        for j in range(3):
            lp = log_probs[[i, j]].unsqueeze(0)
            probability_of_draw = lp.detach().sum().exp()
            estimate += probability_of_draw * net._expected_cost(costs[[i, j]].unsqueeze(0), lp)
    torch.testing.assert_close(estimate, exact)
    estimated_gradient = torch.autograd.grad(estimate, logits, retain_graph=True)[0]
    torch.testing.assert_close(estimated_gradient, torch.autograd.grad(exact, logits)[0])


def test_forward_samples_retain_joint_probability_under_their_own_prefix(network: SimpleNamespace) -> None:
    torch, net = network.torch, network.net
    batch = [net.ParsedTrainingPair("甲", CANTONESE, MC, MODERN),
             net.ParsedTrainingPair("乙", CANTONESE, MC, Syllable("b", "aa", "3"))]
    vocab = net.Vocabulary.from_training_pairs(batch)
    model = net.FormNetworks(len(vocab.tokens), hidden=4, bidirectional=False).forward_net
    source, _, allowed = net.batch_tensors(batch, vocab, "forward")
    samples, log_probs = model.sample_forward_forms(source, allowed, torch.Generator().manual_seed(42))
    for i in range(len(batch)):
        for j in range(2):
            target = samples[i, j].unsqueeze(0)
            loss, _ = model.steps(source[i:i+1], target, [mask[i:i+1] for mask in allowed])
            torch.testing.assert_close(log_probs[i, j], -3 * loss)


def test_forward_risk_uses_categorical_tone_and_handles_unscorable_ipa(network: SimpleNamespace) -> None:
    torch, net = network.torch, network.net
    hokkien = "southern_min_hokkien"
    rows = [
        net.ParsedTrainingPair("甲", CANTONESE, MC, MODERN),
        net.ParsedTrainingPair("乙", CANTONESE, MC, Syllable("m", "a", "2")),
        net.ParsedTrainingPair("丙", CANTONESE, MC, Syllable("m", "?", "1")),
        net.ParsedTrainingPair("丁", hokkien, MC, MODERN, "sx"),
    ]
    vocab = net.Vocabulary.from_training_pairs(rows)
    targets = [vocab.target(row.modern_syllable, "MOD", row.variety) for row in rows]
    samples = torch.tensor([[targets[0], targets[1]], [targets[1], targets[2]], [targets[3], targets[3]]])
    costs = net._forward_costs([rows[0], rows[1], rows[3]], vocab, samples)
    torch.testing.assert_close(costs, torch.tensor([[0., .15], [0., 1.], [0., 0.]]))


def test_hybrid_training_applies_only_to_forward_decoder(network: SimpleNamespace, monkeypatch) -> None:
    net, torch = network.net, network.torch
    batch = [net.ParsedTrainingPair("甲", CANTONESE, MC, Syllable("m", "a", tone))
             for tone in ("1", "2", "3", "4")]
    vocab = net.Vocabulary.from_training_pairs(batch)
    model = net.FormNetworks(len(vocab.tokens), hidden=4, bidirectional=True)
    def forbidden(*args):
        pytest.fail("Reverse training sampled modern forms")
    monkeypatch.setattr(model.reverse_net, "sample_forward_forms", forbidden)
    ce = net.train_epoch(model, batch, vocab, None, 4, True, 42)
    hybrid = net.train_epoch(model, batch, vocab, None, 4, True, 42, phonetic_lambda=1)
    assert ce < hybrid <= ce + .15 / 2 + 1e-6
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    assert math.isfinite(net.train_epoch(model, batch, vocab, optimizer, 4, True, 42, phonetic_lambda=1))


@pytest.mark.parametrize("weight", [-1, float("nan"), float("inf")])
def test_train_rejects_invalid_phonetic_lambda(network: SimpleNamespace, weight: float) -> None:
    with pytest.raises(ValueError, match="phonetic_lambda"):
        network.net.train([], bidirectional=False, phonetic_lambda=weight)


@pytest.mark.parametrize("setting", ["epochs", "batch_size", "hidden"])
def test_train_rejects_nonpositive_settings(network: SimpleNamespace, setting: str) -> None:
    """Train rejects nonpositive settings."""
    with pytest.raises(ValueError, match="must be positive"):
        network.net.train([], bidirectional=False, **{setting: 0})


def test_train_requires_representable_validation_and_refits_on_previously_unknown_forms(
    network: SimpleNamespace,
) -> None:
    """Train requires representable validation and refits on previously unknown forms."""
    net = network.net
    known = net.ParsedTrainingPair("乙", MANDARIN, MC, MODERN)
    new = net.ParsedTrainingPair("乙", MANDARIN, Syllable("k", "a", "level"), MODERN)
    training = net.ParsedTrainingPair("甲", MANDARIN, MC, MODERN)
    with pytest.raises(ValueError, match="no forms representable"):
        net.train([training, new], bidirectional=False, epochs=1, hidden=4)

    model, vocab, summary = net.train([training, known, new], bidirectional=False, epochs=2, hidden=4)
    assert summary["selection_objective"] == "mono_holdout_loss"
    assert (summary["training_pairs"], summary["holdout_pairs"], summary["holdout_pairs_in_vocab"]) == (1, 2, 1)
    assert summary["best_epoch"] == 1
    assert len(summary["history"]) == 2
    assert summary["validation_metrics"] == {"forward": {
        MANDARIN: {"items": 1, "exact_form_accuracy": 1.0, "distance_items": 1, "mean_feature_distance": 0.0},
    }}
    assert net.predict(model, vocab, [(new.mc_syllable, MANDARIN)], "forward") == [(MODERN, "")]
    assert not model.training


def test_train_prefers_development_metrics_and_retains_earliest_tied_epoch(
    network: SimpleNamespace,
) -> None:
    """Train prefers development metrics and retains earliest tied epoch."""
    net = network.net
    anchors = [net.ParsedTrainingPair(char, MANDARIN, MC, MODERN) for char in "甲乙"]
    observed = []

    def select_epoch(
        model: reflex_network.FormNetworks, vocab: reflex_network.Vocabulary, epoch: int
    ) -> reflex_network.EpochSelection:
        """Return metrics that tie after the first epoch to test epoch selection."""
        observed.append(epoch)
        return {
            "epoch": epoch, "forward_cutoff": 0.0, "reverse_cutoff": 0.0,
            "development_metrics": {
                "f1": 1.0 if epoch > 1 else 0.0, "precision": 1.0,
                "recall": 1.0 if epoch > 1 else 0.0, "true_positive": int(epoch > 1),
                "false_positive": 0, "false_negative": int(epoch == 1),
            },
        }

    _, _, summary = net.train(anchors, bidirectional=True, epochs=3, hidden=4, selection_callback=select_epoch)
    assert observed == [1, 2, 3]
    assert summary["selection_objective"] == "development_indexed_link_f1"
    assert summary["best_epoch"] == 2
    assert summary["history"][1]["development_matching"]["development_metrics"]["f1"] == 1.0
    assert summary["validation_metrics"]["reverse"][MANDARIN]["exact_form_accuracy"] == 1.0


def test_load_rejects_checkpoint_from_other_prediction_direction(
    network: SimpleNamespace, tmp_path: Path
) -> None:
    """Load rejects checkpoint from other prediction direction."""
    network.torch.save({"bidirectional": True}, tmp_path / "model.pt")
    with pytest.raises(ValueError, match="other reflex prediction method"):
        network.reflex.load(tmp_path, bidirectional=False)


@pytest.mark.parametrize(("left", "right", "expected"), [
    ("", "", 0.0), ("", "ma", 1.0), ("kat", "ka", 1 / 3),
    ("kat", "pat", 1 / 3), ("aaaa", "baba", 0.5),
])
def test_normalized_edit_counts_insertion_deletion_and_substitution(
    left: str, right: str, expected: float
) -> None:
    """Normalized edit counts insertion deletion and substitution."""
    assert distance.normalized_edit(left, right) == pytest.approx(expected)
    assert distance.normalized_edit(right, left) == pytest.approx(expected)


@pytest.mark.parametrize(("onset", "expected"), [
    ("ZERO", ("zero", "zero", False, False)), ("m", ("labial", "nasal", True, False)),
    ("tsh", ("coronal", "affricate", False, True)), ("j", ("palatal", "approximant", True, False)),
    ("gh", ("velar", "fricative", True, False)), ("ph", ("labial", "stop", False, True)),
    ("?", ("other", "stop", False, False)),
])
def test_onset_features_distinguish_place_manner_voicing_and_aspiration(
    onset: str, expected: tuple[str, str, bool, bool]
) -> None:
    """Onset features distinguish place manner voicing and aspiration."""
    assert distance.onset_features(onset) == expected


def test_phonetic_distance_weights_features_and_handles_unknown_vowels() -> None:
    """Phonetic distance weights features and handles unknown vowels."""
    assert distance.coda("ang") == "ng" and distance.coda("ann") == "nn"
    assert distance.coda("a") == "open"
    assert distance.vowel("ngi") == (0.0, 0.0, 0.0)
    assert distance.vowel("?") is None
    assert distance.onset_distance("m", "n") == pytest.approx(0.4375)
    assert distance.rhyme_distance("ang", "an") == pytest.approx(0.5 / 3 + 0.25)
    assert distance.rhyme_distance("m", "n") == pytest.approx(1.0)
    assert distance.components(MC, MC) == {"onset": 0.0, "rhyme": 0.0, "tone": 0.0, "total": 0.0}
    assert distance.components(MC, Syllable("n", "an", "rising")) == pytest.approx({
        "onset": 0.4375, "rhyme": 0.5, "tone": 1.0, "total": 0.553125,
    })


def test_validation_metrics_skip_missing_predictions_and_average_distance(
    network: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validation metrics skip missing predictions and average distance."""
    net = network.net
    anchors = [net.ParsedTrainingPair(char, MANDARIN, MC, MODERN) for char in "甲乙丙"]
    anchors += [net.ParsedTrainingPair("丁", CANTONESE, MC, MODERN)]

    def predict(
        model: reflex_network.FormNetworks,
        vocab: reflex_network.Vocabulary,
        requests: list[tuple[Syllable, Variety]],
        direction: reflex_network.Direction,
    ) -> list[reflex_network.FormPrediction]:
        """Supply fixture syllables and diagnostics in request order."""
        assert direction == "forward"
        return [(MODERN, ""), (Syllable("m", "a", "2"), ""),
                (None, "unknown_input_token"), (None, "unknown_input_token")]

    monkeypatch.setattr(net, "predict", predict)
    assert net._validation_form_metrics(None, None, anchors, False) == {
        "forward": {MANDARIN: {"items": 2, "exact_form_accuracy": 0.5, "distance_items": 2, "mean_feature_distance": 0.075}},
    }


@pytest.mark.parametrize("metric", [None, "modern-ipa-dump-20261101"])
def test_checkpoint_applies_calibrated_distance(network, tmp_path, monkeypatch, metric):
    """A legacy cutoff must keep using the legacy distance when loaded."""
    net = network.net
    vocab = net.Vocabulary.from_training_pairs([net.ParsedTrainingPair("甲", MANDARIN, MC, MODERN)])
    model = net.FormNetworks(len(vocab.tokens), 4, False)
    saved = {"state_dict": model.state_dict(), "hidden": 4, "vocab": vocab.tokens,
             "bidirectional": False, "cutoffs": {"forward_cutoff": 0.10, "reverse_cutoff": None}}
    if metric:
        saved["distance_metric"] = metric
    network.torch.save(saved, tmp_path / "model.pt")
    monkeypatch.setattr(net, "predict", lambda *args: [(Syllable("n", "a", "1"), "")])
    item = PolyItem("a", "甲", MANDARIN, "mā", (MCReading("1", "ma"),), 1)
    links = network.reflex.load(tmp_path, bidirectional=False)([item])
    assert links == ({"a": {"1"}} if metric else {})


def test_joined_distance_preserves_medials_and_component_diacritics() -> None:
    """Moving an IPA glide across the boundary should incur no penalty."""
    edit = distance.segmental_distance
    assert edit(("kj", "a"), ("k", "ja")) == 0
    assert edit(("k", "a"), ("k", "ja")) == pytest.approx(1 / 3)
    assert edit(("b̥", "ä"), ("b̥", "ä")) == 0
    assert edit(("d͡ʑ̥", "i̯ɛ"), ("d͡ʑ̥", "i̯ɛ")) == 0
    assert edit(("", ""), ("", "")) is None
    assert edit(("?", "a"), ("?", "a")) is None


def test_joined_risk_and_scoring_use_same_lect(
    network: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A medial reassignment changes split scoring but leaves joined cost tone-only."""
    def realizations(form: Syllable, variety: Variety, locality: str) -> list[tuple[str, str, str]]:
        """Use distinct spellings that assign the same glide to different fields."""
        assert variety == MANDARIN and locality == "bj"
        return [("bj", "kj", "a")] if form == MODERN else [("bj", "k", "ja")]

    monkeypatch.setattr(distance, "ipa_realizations", realizations)
    other = Syllable("n", "a", "2")
    rows = [network.net.ParsedTrainingPair("甲", MANDARIN, MC, form, "bj")
            for form in (MODERN, other)]
    vocab = network.net.Vocabulary.from_training_pairs(rows)
    samples = network.torch.tensor([[vocab.target(f, "MOD", MANDARIN) for f in (MODERN, other)]])
    costs = network.net._forward_costs(rows[:1], vocab, samples, distance.joined_score)
    network.torch.testing.assert_close(costs, network.torch.tensor([[0., .15]]))
    assert network.reflex._distance(other, MODERN, MANDARIN, "bj", distance.joined_score) == .15
    assert network.reflex._distance(other, MODERN, MANDARIN, "bj", distance.split_score) > .15
    assert distance.joined_score(other, MODERN, None, "") == distance.split_score(other, MODERN, None, "")
