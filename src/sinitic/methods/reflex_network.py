"""Small GRU form predictors for the project's MC–modern training pairs.

Forward reflex prediction uses the forward (P2D) network. Bidirectional
reflex prediction trains forward and reverse (D2P) networks with shared token
embeddings. Both are local, supervised adaptations of the prediction
directions in cmu-llab/reranked-reconstruction and cmu-llab/dpd.
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Literal, TypeAlias, TypedDict, cast

import torch
from torch import nn
from torch.nn import functional as F

from sinitic.data.mono_holdout import is_mono_holdout_character
from sinitic.methods.phonetic_distance import Scorer, clts_joined_score
from sinitic.data.phonetic_normalization import COMPONENTS, Component, Syllable
from sinitic.data.varieties import Variety
from sinitic.evaluation import LinkMetrics

SPECIAL = ("<pad>", "<bos>", "<unk>")
# Component codes are part of the saved vocabulary token format.
NETWORK_COMPONENT_CODES: dict[Component, str] = {
    "onset": "O",
    "rhyme": "R",
    "tone": "T",
}
# Whether a form belongs to the Middle Chinese or modern vocabulary namespace.
FormKind: TypeAlias = Literal["MC", "MOD"]
# Forward predicts a modern form and reverse predicts a Middle Chinese form.
Direction: TypeAlias = Literal["forward", "reverse"]
FORM_KINDS: dict[Direction, tuple[FormKind, FormKind]] = {
    "forward": ("MC", "MOD"),
    "reverse": ("MOD", "MC"),
}
# A decoded form and its diagnostic, which is empty on success.
FormPrediction: TypeAlias = tuple[Syllable | None, str]
# Supported distance cutoff calibration grids for Reflex development calibration.
CutoffMode: TypeAlias = Literal["exact", "fine-0.005", "grid-0.025"]
CUTOFF_MODES: tuple[CutoffMode, ...] = ("exact", "fine-0.005", "grid-0.025")
DEFAULT_CUTOFF_MODE: CutoffMode = "fine-0.005"
# Default maximum training epochs before early-stopping selection on development.
DEFAULT_EPOCHS: int = 30


class _OptionalVarietyCutoffs(TypedDict, total=False):
    """Carry optional native per-variety cutoffs and calibration grid mode."""

    cutoffs_by_variety: dict[Variety, "LinkCutoffs"]
    cutoff_mode: CutoffMode


class LinkCutoffs(_OptionalVarietyCutoffs):
    """Store inclusive distance cutoffs and their development link metrics."""

    forward_cutoff: float
    reverse_cutoff: float | None
    development_metrics: LinkMetrics


class EpochSelection(LinkCutoffs):
    """Record one epoch's selected thresholds and development link metrics."""

    epoch: int


class _EpochDevelopment(TypedDict, total=False):
    """Carry development matching scores when epoch selection supplies them."""

    development_matching: EpochSelection


class EpochRecord(_EpochDevelopment):
    """Store one epoch's mean training and validation losses."""

    epoch: int
    train_loss: float
    holdout_loss: float


class FormMetrics(TypedDict):
    """Count evaluated forms and report exact accuracy and mean feature distance."""

    items: int
    exact_form_accuracy: float
    distance_items: int
    mean_feature_distance: float | None


class _FormTotals(TypedDict):
    """Accumulate evaluated forms, exact matches, and feature distances."""

    items: int
    exact: int
    distance_items: int
    distance_sum: float


# Diagnostic form metrics indexed by prediction direction and modern variety.
ValidationMetrics: TypeAlias = dict[Direction, dict[Variety, FormMetrics]]


class NetworkSettings(TypedDict):
    """Record reproducible hyperparameters for the trained network."""

    epochs_requested: int
    batch_size: int
    hidden: int
    learning_rate: float
    phonetic_lambda: float
    seed: int
    bidirectional: bool


class NetworkFitReport(TypedDict):
    """Summarize training pair splits, epoch selection, settings, and held-out metrics."""

    parsed_pairs: int
    training_pairs: int
    holdout_pairs: int
    holdout_pairs_in_vocab: int
    best_epoch: int
    history: list[EpochRecord]
    selection_objective: Literal["development_indexed_link_f1", "mono_holdout_loss"]
    validation_metrics: ValidationMetrics
    settings: NetworkSettings


# Score development links for the current network, vocabulary, and epoch.
EpochSelector: TypeAlias = Callable[["FormNetworks", "Vocabulary", int], EpochSelection]


@dataclass(frozen=True)
class ParsedTrainingPair:
    """Represent a parsed MC–modern training pair with its character and variety."""

    character: str
    variety: Variety
    mc_syllable: Syllable
    modern_syllable: Syllable
    locality: str = ""


def token(
    kind: FormKind,
    component: Component,
    value: str,
    variety: Variety | Literal[""] = "",
) -> str:
    """Encode a component and its form kind and variety as a vocabulary token.

    Use an empty variety for Middle Chinese tokens shared across varieties.
    """
    return f"{kind}|{variety}|{NETWORK_COMPONENT_CODES[component]}|{value}"


def form_tokens(
    form: Syllable, kind: FormKind, variety: Variety | Literal[""] = ""
) -> tuple[str, ...]:
    """Encode the three syllable components in onset, rhyme and tone order."""
    return tuple(
        token(kind, component, value, variety)
        for component, value in zip(COMPONENTS, form.tokens)
    )


class Vocabulary:
    """Map form components and varieties to stable model IDs and cache allowed decoder
    outputs.
    """

    def __init__(self, tokens: list[str]) -> None:
        """Build the vocabulary's index and initialize its output-mask caches."""
        self.tokens = tokens
        self.indices = {value: index for index, value in enumerate(tokens)}
        self._allowed: dict[tuple[FormKind, Component, Variety], list[int]] = {}
        self._masks: dict[tuple[FormKind, Component, Variety], torch.Tensor] = {}

    @classmethod
    # Input: training_pairs (list of ParsedTrainingPair). Output: Vocabulary containing their tokens.
    def from_training_pairs(
        cls, training_pairs: list[ParsedTrainingPair]
    ) -> "Vocabulary":
        """Build a stable vocabulary from component tokens and varieties observed in
        training_pairs.
        """
        values = set(SPECIAL)
        for pair in training_pairs:
            values.add(f"LANG|{pair.variety}")
            values.update(form_tokens(pair.mc_syllable, "MC"))
            values.update(form_tokens(pair.modern_syllable, "MOD", pair.variety))
        return cls(list(SPECIAL) + sorted(values - set(SPECIAL)))

    def source(
        self, form: Syllable, kind: FormKind, variety: Variety
    ) -> list[int] | None:
        """Encode a source syllable and its language context, or return None for unknown
        tokens.
        """
        values = (
            "<bos>",
            f"LANG|{variety}",
            *form_tokens(form, kind, variety if kind == "MOD" else ""),
        )
        if any(value not in self.indices for value in values):
            return None
        return [self.indices[value] for value in values]

    def target(self, form: Syllable, kind: FormKind, variety: Variety) -> list[int]:
        """Encode a verified target syllable into its component IDs."""
        values = form_tokens(form, kind, variety if kind == "MOD" else "")
        return [self.indices[value] for value in values]

    def allowed(
        self, kind: FormKind, component: Component, variety: Variety
    ) -> list[int]:
        """Return decoder token IDs for one component in the target vocabulary namespace."""
        key = kind, component, variety
        if key in self._allowed:
            return self._allowed[key]
        prefix = token(kind, component, "", variety if kind == "MOD" else "")
        result = [i for i, value in enumerate(self.tokens) if value.startswith(prefix)]
        self._allowed[key] = result
        return result

    def mask(
        self, kind: FormKind, component: Component, variety: Variety
    ) -> torch.Tensor:
        """Build or reuse a Boolean mask for the requested component and target variety."""
        key = kind, component, variety
        if key not in self._masks:
            result = torch.zeros(len(self.tokens), dtype=torch.bool)
            result[self.allowed(kind, component, variety)] = True
            self._masks[key] = result
        return self._masks[key]

    def decode(self, ids: list[int]) -> Syllable:
        """Recover a syllable from the decoder's onset, rhyme and tone IDs."""
        values = [self.tokens[index].split("|", 3)[-1] for index in ids]
        return Syllable(*values)


class Transducer(nn.Module):
    """Fixed three-component encoder/decoder for one-syllable forms."""

    def __init__(self, embedding: nn.Embedding, vocab_size: int, hidden: int) -> None:
        """Configure the recurrent encoder and decoder around a shared token embedding."""
        super().__init__()
        self.embedding = embedding
        self.encoder = nn.GRU(embedding.embedding_dim, hidden, batch_first=True)
        self.decoder = nn.GRUCell(embedding.embedding_dim, hidden)
        self.output = nn.Linear(hidden, vocab_size)

    def _decoder_step(
        self, previous: torch.Tensor, state: torch.Tensor, allowed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state = self.decoder(self.embedding(previous), state)
        return state, self.output(state).masked_fill(~allowed, -1e9)

    def sample_forward_forms(
        self, sources: torch.Tensor, allowed: list[torch.Tensor], generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw two independent complete readings and retain their joint log probabilities."""
        _, state = self.encoder(self.embedding(sources))
        state = state[-1].repeat_interleave(2, dim=0)
        previous = sources.new_ones(state.shape[0])
        samples, log_probs = [], []
        for mask in allowed:
            state, logits = self._decoder_step(previous, state, mask.repeat_interleave(2, dim=0))
            log_prob = logits.log_softmax(dim=1)
            choice = torch.multinomial(log_prob.detach().exp(), 1, generator=generator)
            log_probs.append(log_prob.gather(1, choice).squeeze(1))
            previous = choice.squeeze(1)
            samples.append(previous)
        forms = torch.stack(samples, dim=1).reshape(len(sources), 2, 3)
        return forms, torch.stack(log_probs).sum(dim=0).reshape(len(sources), 2)

    def steps(
        self,
        sources: torch.Tensor,
        targets: torch.Tensor | None,
        allowed: list[torch.Tensor],
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Run masked decoder steps with optional teacher forcing and return the loss and
        predicted IDs.
        """
        _, state = self.encoder(self.embedding(sources))
        state = state[-1]
        previous = torch.full(
            (sources.shape[0],), 1, dtype=torch.long, device=sources.device
        )
        losses = []
        predictions = []
        for position in range(3):
            state, logits = self._decoder_step(previous, state, allowed[position])
            predicted = logits.argmax(dim=1)
            predictions.append(predicted)
            if targets is not None:
                losses.append(F.cross_entropy(logits, targets[:, position]))
                previous = targets[:, position]
            else:
                previous = predicted
        loss = torch.stack(losses).mean() if losses else None
        return loss, torch.stack(predictions, dim=1)


class FormNetworks(nn.Module):
    """Hold the forward predictor and an optional reverse predictor with shared
    embeddings.
    """

    def __init__(self, vocab_size: int, hidden: int, bidirectional: bool) -> None:
        """Initialize the shared embedding and the requested prediction directions."""
        super().__init__()
        embedding = nn.Embedding(vocab_size, hidden, padding_idx=0)
        self.forward_net = Transducer(embedding, vocab_size, hidden)
        self.reverse_net = (
            Transducer(embedding, vocab_size, hidden) if bidirectional else None
        )


def batch_tensors(
    training_pairs: list[ParsedTrainingPair], vocab: Vocabulary, direction: Direction
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Encode training pairs as source and target tensors plus per-step masks for the
    selected direction.
    """
    source_kind, target_kind = FORM_KINDS[direction]
    sources = [
        vocab.source(
            pair.mc_syllable if direction == "forward" else pair.modern_syllable,
            source_kind,
            pair.variety,
        )
        for pair in training_pairs
    ]
    assert all(source is not None for source in sources)
    targets = [
        vocab.target(
            pair.modern_syllable if direction == "forward" else pair.mc_syllable,
            target_kind,
            pair.variety,
        )
        for pair in training_pairs
    ]
    allowed = []
    for component in COMPONENTS:
        allowed.append(
            torch.stack(
                [
                    vocab.mask(target_kind, component, pair.variety)
                    for pair in training_pairs
                ]
            )
        )
    return (
        torch.tensor(sources, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
        allowed,
    )


def split_training_pairs_by_character(
    training_pairs: list[ParsedTrainingPair],
) -> tuple[list[ParsedTrainingPair], list[ParsedTrainingPair]]:
    """Split training_pairs by character so training and validation never share a character."""
    chars = sorted({pair.character for pair in training_pairs})
    if len(chars) < 2:
        raise ValueError("Need at least two training characters for validation")
    held_out = {
        character for character in chars if is_mono_holdout_character(character)
    }
    if not held_out or len(held_out) == len(chars):
        held_out = {chars[0]}
    return (
        [a for a in training_pairs if a.character not in held_out],
        [a for a in training_pairs if a.character in held_out],
    )


@lru_cache(maxsize=32768)
def _scorable_target(form: Syllable, variety: Variety, locality: str, scorer: Scorer) -> bool:
    """Cache target eligibility separately for each distance function."""
    return scorer(form, form, variety, locality) is not None


def _forward_costs(
    batch: list[ParsedTrainingPair], vocab: Vocabulary, samples: torch.Tensor,
    scorer: Scorer = clts_joined_score,
) -> torch.Tensor:
    """Use the link scorer on sampled whole forms, including categorical tone."""

    costs = []
    for pair, choices in zip(batch, samples.tolist()):
        target = pair.modern_syllable
        if not _scorable_target(target, pair.variety, pair.locality, scorer):
            costs.append([0.0, 0.0])  # This reference trains through cross-entropy alone.
            continue
        row = []
        for choice in choices:
            metric = scorer(vocab.decode(choice), target, pair.variety, pair.locality)
            # A prediction with no comparable IPA cannot produce a forward link.
            row.append(metric if metric is not None else 1.0)
        costs.append(row)
    return torch.tensor(costs, device=samples.device)


def _expected_cost(costs: torch.Tensor, log_probs: torch.Tensor) -> torch.Tensor:
    """Estimate expected cost and its gradient with two independent model samples."""
    # The other draw is an action-independent baseline for each score-function gradient.
    gradient_term = ((costs - costs.flip(dims=[1])) * log_probs).mean()
    return costs.mean() + (gradient_term - gradient_term.detach())


def train_epoch(
    model: FormNetworks,
    training_pairs: list[ParsedTrainingPair],
    vocab: Vocabulary,
    optimizer: torch.optim.Optimizer | None,
    batch_size: int,
    bidirectional: bool,
    seed: int,
    phonetic_lambda: float = 0.0,
    scorer: Scorer = clts_joined_score,
) -> float:
    """Return mean loss for one epoch, updating weights only when an optimizer is
    supplied.
    """
    order = list(range(len(training_pairs)))
    if optimizer is not None:
        random.Random(seed).shuffle(order)
        model.train()
    else:
        model.eval()
    total = 0.0
    generator = torch.Generator().manual_seed(seed) if phonetic_lambda else None
    with torch.set_grad_enabled(optimizer is not None):
        for start in range(0, len(order), batch_size):
            batch = [training_pairs[i] for i in order[start : start + batch_size]]
            source, target, allowed = batch_tensors(batch, vocab, "forward")
            loss, _ = model.forward_net.steps(source, target, allowed)
            assert loss is not None
            if generator is not None:
                samples, log_probs = model.forward_net.sample_forward_forms(source, allowed, generator)
                risk = _expected_cost(_forward_costs(batch, vocab, samples, scorer), log_probs)
                loss = loss + phonetic_lambda * risk
            if bidirectional:
                source, target, allowed = batch_tensors(batch, vocab, "reverse")
                reverse_net = cast(Transducer, model.reverse_net)
                reverse_loss, _ = reverse_net.steps(source, target, allowed)
                assert reverse_loss is not None
                loss = (loss + reverse_loss) / 2
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.detach().item() * len(batch)
    return total / len(training_pairs)


def _validation_form_metrics(
    model: FormNetworks,
    vocab: Vocabulary,
    holdout_pairs_in_vocab: list[ParsedTrainingPair],
    bidirectional: bool,
    scorer: Scorer = clts_joined_score,
) -> ValidationMetrics:
    """Measure held-out form accuracy and phonetic distance for each direction."""

    # Audit the chosen predictor in each trained direction and variety.
    validation_metrics: ValidationMetrics = {}
    directions: list[Direction] = ["forward"]
    if bidirectional:
        directions.append("reverse")
    for direction in directions:
        requests = [
            (
                pair.mc_syllable if direction == "forward" else pair.modern_syllable,
                pair.variety,
            )
            for pair in holdout_pairs_in_vocab
        ]
        outputs = predict(model, vocab, requests, direction)
        by_variety: dict[Variety, _FormTotals] = {}
        for pair, (predicted, _) in zip(holdout_pairs_in_vocab, outputs):
            if predicted is None:
                continue
            reference = (
                pair.modern_syllable if direction == "forward" else pair.mc_syllable
            )
            result = by_variety.setdefault(
                pair.variety, {"items": 0, "exact": 0, "distance_sum": 0.0, "distance_items": 0}
            )
            result["items"] += 1
            result["exact"] += predicted == reference
            metric = scorer(predicted, reference, pair.variety if direction == "forward" else None, pair.locality)
            if metric is not None:
                result["distance_sum"] += metric
                result["distance_items"] += 1
        validation_metrics[direction] = {
            variety: {
                "items": values["items"],
                "exact_form_accuracy": values["exact"] / values["items"],
                "distance_items": values["distance_items"],
                "mean_feature_distance": (values["distance_sum"] / values["distance_items"]
                                          if values["distance_items"] else None),
            }
            for variety, values in by_variety.items()
        }
    return validation_metrics


def train(
    training_pairs: list[ParsedTrainingPair],
    *,
    bidirectional: bool,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = 128,
    hidden: int = 128,
    learning_rate: float = 0.001,
    phonetic_lambda: float = 0.0,
    scorer: Scorer = clts_joined_score,
    seed: int = 42,
    selection_callback: EpochSelector | None = None,
) -> tuple[FormNetworks, Vocabulary, NetworkFitReport]:
    """Select a training epoch and refit on all training pairs."""
    if epochs < 1 or batch_size < 1 or hidden < 1:
        raise ValueError("epochs, batch size, and hidden size must be positive")
    if not math.isfinite(phonetic_lambda) or phonetic_lambda < 0:
        raise ValueError("phonetic_lambda must be finite and nonnegative")
    # Split by character so holdout and fit pairs never share a character.
    torch.manual_seed(seed)
    train, validation = split_training_pairs_by_character(training_pairs)
    vocab = Vocabulary.from_training_pairs(train)
    # Remove validation rows with target tokens absent from the training vocab.
    holdout_pairs_in_vocab: list[ParsedTrainingPair] = [
        validation_pair
        for validation_pair in validation
        if all(
            token in vocab.indices
            for token in (
                *form_tokens(validation_pair.mc_syllable, "MC"),
                *form_tokens(
                    validation_pair.modern_syllable, "MOD", validation_pair.variety
                ),
                f"LANG|{validation_pair.variety}",
            )
        )
    ]
    if not holdout_pairs_in_vocab:
        raise ValueError(
            "Validation has no forms representable by the training vocabulary"
        )
    model = FormNetworks(len(vocab.tokens), hidden, bidirectional)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_loss = float("inf")
    best_rank = None
    best_epoch = 1
    best_state = None
    history: list[EpochRecord] = []
    # Select an epoch by development link quality when provided, otherwise loss.
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(
            model, train, vocab, optimizer, batch_size, bidirectional, seed + epoch, phonetic_lambda, scorer
        )
        holdout_loss = train_epoch(
            model, holdout_pairs_in_vocab, vocab, None, batch_size, bidirectional, seed, phonetic_lambda, scorer
        )
        record: EpochRecord = {
            "epoch": epoch,
            "train_loss": train_loss,
            "holdout_loss": holdout_loss,
        }
        if selection_callback is not None:
            selection = selection_callback(model, vocab, epoch)
            record["development_matching"] = selection
            rank = (
                selection["development_metrics"]["f1"],
                selection["development_metrics"]["precision"],
                -epoch,
            )
            improved = best_rank is None or rank > best_rank
            if improved:
                best_rank = rank
        else:
            improved = holdout_loss < best_loss
        history.append(record)
        if improved:
            best_loss, best_epoch = holdout_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    validation_metrics = _validation_form_metrics(
        model, vocab, holdout_pairs_in_vocab, bidirectional, scorer
    )
    # Refit with all training pairs and the selected epoch count. Vocab may grow.
    torch.manual_seed(seed)
    full_vocab = Vocabulary.from_training_pairs(training_pairs)
    final_model = FormNetworks(len(full_vocab.tokens), hidden, bidirectional)
    optimizer = torch.optim.Adam(final_model.parameters(), lr=learning_rate)
    for epoch in range(1, best_epoch + 1):
        train_epoch(
            final_model,
            training_pairs,
            full_vocab,
            optimizer,
            batch_size,
            bidirectional,
            seed + epoch,
            phonetic_lambda,
            scorer,
        )
    final_model.eval()
    summary: NetworkFitReport = {
        "parsed_pairs": len(training_pairs),
        "training_pairs": len(train),
        "holdout_pairs": len(validation),
        "holdout_pairs_in_vocab": len(holdout_pairs_in_vocab),
        "best_epoch": best_epoch,
        "history": history,
        "selection_objective": (
            "development_indexed_link_f1"
            if selection_callback is not None
            else "mono_holdout_loss"
        ),
        "validation_metrics": validation_metrics,
        "settings": {
            "epochs_requested": epochs,
            "batch_size": batch_size,
            "hidden": hidden,
            "learning_rate": learning_rate,
            "phonetic_lambda": phonetic_lambda,
            "seed": seed,
            "bidirectional": bidirectional,
        },
    }
    return final_model, full_vocab, summary


def predict(
    model: FormNetworks,
    vocab: Vocabulary,
    requests: list[tuple[Syllable, Variety]],
    direction: Direction,
    batch_size: int = 256,
) -> list[FormPrediction]:
    """Return predictions and failure reasons in request order, with one row per form and
    variety.
    """
    net = model.forward_net if direction == "forward" else model.reverse_net
    if net is None:
        raise ValueError("Checkpoint has no reverse predictor")
    source_kind, target_kind = FORM_KINDS[direction]
    results: list[FormPrediction] = [(None, "") for _ in requests]
    valid = []
    for index, (form, variety) in enumerate(requests):
        source = vocab.source(form, source_kind, variety)
        if source is None:
            results[index] = (None, "unknown_input_token")
        else:
            valid.append((index, source, variety))
    with torch.no_grad():
        for start in range(0, len(valid), batch_size):
            chunk = valid[start : start + batch_size]
            sources = torch.tensor([row[1] for row in chunk], dtype=torch.long)
            allowed = []
            for component in COMPONENTS:
                masks = []
                for _, _, variety in chunk:
                    mask = vocab.mask(target_kind, component, variety)
                    if not mask.any():
                        raise ValueError(f"No output tokens for {variety}/{component}")
                    masks.append(mask)
                allowed.append(torch.stack(masks))
            _, predicted = net.steps(sources, None, allowed)
            for (request_index, _, _), ids in zip(chunk, predicted.tolist()):
                results[request_index] = (vocab.decode(ids), "")
    return results
