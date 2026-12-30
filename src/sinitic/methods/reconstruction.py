"""A Kim-style Transformer for reconstructing MC from grouped modern readings."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from random import Random

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from sinitic.data.varieties import TARGET_VARIETIES
from sinitic.downstream import ReconstructionGroup, modern_tokens, target_tokens

PAD = 0
BOS = 1
EOS = 2
UNK = 1
END_FORM = 2


@dataclass(frozen=True)
class Vocabulary:
    """Training-only vocabularies shared across reconstruction arms."""

    source: dict[str, int]
    target: dict[str, int]
    max_positions: int
    max_decode_tokens: int

    @classmethod
    def fit(cls, groups: Sequence[ReconstructionGroup]) -> Vocabulary:
        """Collect tokens and lengths from the training pool before evaluation."""
        source = {modern_tokens(daughter.spelling) for group in groups for daughter in group.daughters}
        target = {target_tokens(group.baxter) for group in groups}
        max_decode_tokens = max(map(len, target)) + 3
        return cls(
            {token: index for index, token in enumerate(sorted({token for form in source for token in form}), 3)},
            {token: index for index, token in enumerate(sorted({token for form in target for token in form}), 3)},
            max(max(map(len, source)) + 1, max_decode_tokens), max_decode_tokens,
        )


@dataclass(frozen=True)
class Example:
    """Input token IDs, variety and local position for each token, and an optional target."""

    source: tuple[int, ...]
    varieties: tuple[int, ...]
    positions: tuple[int, ...]
    target: tuple[int, ...] = ()


def encode(group: ReconstructionGroup, vocab: Vocabulary, *, training: bool) -> Example:
    """Encode inputs from daughter readings alone, resetting positions at every form."""
    source, varieties, positions = [], [], []
    for daughter in group.daughters:
        tokens = [vocab.source.get(token, UNK) for token in modern_tokens(daughter.spelling)] + [END_FORM]
        source.extend(tokens)
        varieties.extend([TARGET_VARIETIES.index(daughter.variety) + 1] * len(tokens))
        positions.extend(min(index, vocab.max_positions - 1) for index in range(len(tokens)))
    target = (BOS, *(vocab.target[token] for token in target_tokens(group.baxter)), EOS) if training else ()
    return Example(tuple(source), tuple(varieties), tuple(positions), target)


def _batch(
    examples: Sequence[Example], field: str, device: torch.device,
) -> Tensor:
    """Pad one sequence field across the batch and place it on the training device."""
    return pad_sequence(
        [torch.tensor(getattr(example, field), dtype=torch.long) for example in examples],
        batch_first=True, padding_value=PAD,
    ).to(device)


class ReconstructionTransformer(nn.Module):
    """Encode concatenated modern forms with a variety embedding and per-form positions."""

    def __init__(self, vocab: Vocabulary, *, small: bool = False) -> None:
        """Build the Sinitic Transformer dimensions, or their reduced smoke-test counterparts."""
        super().__init__()
        width, heads, encoder, decoder, feedforward = (32, 4, 1, 1, 64) if small else (128, 8, 2, 5, 647)
        self.source = nn.Embedding(len(vocab.source) + 3, width, padding_idx=PAD)
        self.target = nn.Embedding(len(vocab.target) + 3, width, padding_idx=PAD)
        self.variety = nn.Embedding(len(TARGET_VARIETIES) + 1, width, padding_idx=PAD)
        self.position = nn.Embedding(vocab.max_positions, width)
        self.transformer = nn.Transformer(
            d_model=width, nhead=heads, num_encoder_layers=encoder, num_decoder_layers=decoder,
            dim_feedforward=feedforward, dropout=0.1708861, batch_first=True,
        )
        self.output = nn.Linear(width, len(vocab.target) + 3)

    def encode_source(self, source: Tensor, varieties: Tensor, positions: Tensor) -> Tensor:
        """Encode only observed pronunciations, with padding excluded from attention."""
        embedded = self.source(source) + self.variety(varieties) + self.position(positions)
        return self.transformer.encoder(embedded, src_key_padding_mask=source.eq(PAD))

    def decode(self, target: Tensor, memory: Tensor, source: Tensor) -> Tensor:
        """Return autoregressive logits for all positions in the MC prefix."""
        length = target.shape[1]
        positions = torch.arange(length, device=target.device)
        causal = torch.ones(length, length, dtype=torch.bool, device=target.device).triu(1)
        hidden = self.transformer.decoder(
            self.target(target) + self.position(positions), memory, tgt_mask=causal,
            tgt_key_padding_mask=target.eq(PAD), memory_key_padding_mask=source.eq(PAD),
        )
        return self.output(hidden)


def train(
    groups: Sequence[ReconstructionGroup], vocab: Vocabulary, device: torch.device,
    *, seed: int, steps: int, batch_size: int, small: bool,
) -> tuple[ReconstructionTransformer, float]:
    """Fit one arm from the shared seed for exactly the specified optimizer budget."""
    torch.manual_seed(seed)
    rng = Random(seed)
    examples = [encode(group, vocab, training=True) for group in groups]
    model = ReconstructionTransformer(vocab, small=small).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0007487, weight_decay=0.0000001)
    warmup = max(1, round(steps * 0.16))
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)
    order = list(range(len(examples)))
    pending: list[int] = []
    for step in range(1, steps + 1):
        while len(pending) < batch_size:
            rng.shuffle(order)
            pending.extend(order)
        batch = [examples[index] for index in pending[:batch_size]]
        del pending[:batch_size]
        source = _batch(batch, "source", device)
        target = _batch(batch, "target", device)
        memory = model.encode_source(source, _batch(batch, "varieties", device), _batch(batch, "positions", device))
        logits = model.decode(target[:, :-1], memory, source)
        loss = loss_fn(logits.flatten(0, 1), target[:, 1:].reshape(-1))
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite reconstruction loss at step {step}")
        optimizer.param_groups[0]["lr"] = 0.0007487 * min(step / warmup, 1.0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == steps:
            print(f"Step {step}/{steps}, loss {loss.item():.4f}", flush=True)
    return model, loss.item()


@torch.inference_mode()
def predict(
    groups: Sequence[ReconstructionGroup], vocab: Vocabulary, model: ReconstructionTransformer,
    device: torch.device, batch_size: int,
) -> list[tuple[str, ...]]:
    """Greedily generate MC phonemes and tone without candidates or references as input."""
    model.eval()
    examples = [encode(group, vocab, training=False) for group in groups]
    lookup = {index: token for token, index in vocab.target.items()}
    predictions = []
    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        source = _batch(batch, "source", device)
        memory = model.encode_source(source, _batch(batch, "varieties", device), _batch(batch, "positions", device))
        prefix = torch.full((len(batch), 1), BOS, dtype=torch.long, device=device)
        finished = torch.zeros(len(batch), dtype=torch.bool, device=device)
        for _ in range(vocab.max_decode_tokens):
            logits = model.decode(prefix, memory, source)[:, -1]
            logits[:, :EOS] = float("-inf")
            next_token = logits.argmax(dim=1).masked_fill(finished, EOS)
            prefix = torch.cat((prefix, next_token.unsqueeze(1)), dim=1)
            finished |= next_token.eq(EOS)
            if finished.all():
                break
        predictions.extend(tuple(lookup[token] for token in row if token != EOS) for row in prefix[:, 1:].tolist())
    return predictions
