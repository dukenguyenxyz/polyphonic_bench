"""Train or run Liu-style reverse-lookup adapters on CUDA."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import monotonic
from typing import Literal, Protocol, TypedDict

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
EOS = "<|im_end|>"
BATCH_SIZE = 8
MAX_LENGTH = 512
MATCHED_PROTOCOL = "matched-json-list-v1"
MATCHED_MAX_NEW_TOKENS = 128
MATCHED_DEV_SHA256 = "e33981a348f222ccb826a8500ae5a598b86490724047fe7207aef155399cb0cf"


class Message(TypedDict):
    """One exact user instruction or assistant answer."""

    role: Literal["user", "assistant"]
    content: str


class ChatRow(TypedDict):
    """Two chat messages for training, one message and item ID for inference."""

    messages: list[Message]


class Tokenizer(Protocol):
    """Tokenizer operations used to mask prompt positions for SFT."""

    eos_token_id: int

    def apply_chat_template(
        self, messages: list[Message], *, tokenize: bool, add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> list[int]:
        """Return the corresponding Qwen token IDs."""

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        """Encode the exact answer text."""


def digest(path: Path) -> str:
    """Hash the unmodified file bytes."""
    with path.open("rb") as stream:
        checksum = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def write_record(path: Path, record: object) -> None:
    """Publish one complete JSON file without replacing a previous record."""
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, indent=2) + "\n")


def read_rows(path: Path, *, blind: bool) -> list[dict]:
    """Validate chat rows and require unique item IDs for a blind prompt file."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    roles = ["user"] if blind else ["user", "assistant"]
    keys = {"item_id", "messages"} if blind else {"messages"}
    seen = set()
    if not rows:
        raise ValueError(f"Empty chat file: {path}")
    for index, row in enumerate(rows, 1):
        if (
            not isinstance(row, dict)
            or set(row) != keys
            or not isinstance(row["messages"], list)
            or len(row["messages"]) != len(roles)
            or any(
                not isinstance(message, dict)
                or set(message) != {"role", "content"}
                or message["role"] != role
                or not isinstance(message["content"], str)
                or not message["content"].strip()
                for message, role in zip(row["messages"], roles, strict=True)
            )
        ):
            raise ValueError(f"Unexpected chat row {index} in {path}")
        if blind:
            item_id = row["item_id"]
            if not isinstance(item_id, str) or not item_id or item_id in seen:
                raise ValueError(f"Bad or duplicate item ID at row {index} in {path}")
            seen.add(item_id)
    return rows


def checked_folds(data_dir: Path) -> tuple[dict, dict[str, list[dict]]]:
    """Validate the digests and question counts of a prepared 4- or 1-variety export."""
    manifest = json.loads((data_dir / "summary.json").read_bytes())
    counts = manifest["counts_by_fold"]
    version = manifest["schema_version"]
    matched = version == 2 and manifest.get("protocol") == MATCHED_PROTOCOL
    if matched:
        if (
            manifest.get("arm") not in ("single", "multi")
            or manifest.get("source_sha256") != MATCHED_DEV_SHA256
            or set(counts) != {"train", "validation"}
            or any(type(n) is not int or n <= 0 for n in counts.values())
        ):
            raise ValueError(f"Invalid matched training manifest: {data_dir}")
    elif version != 1 or counts not in (
        {"train": 400, "validation": 40}, {"train": 100, "validation": 10},
    ):
        raise ValueError(f"Unsupported training scope or incomplete question quotas: {data_dir}")
    folds = {}
    for fold, count in counts.items():
        path = data_dir / f"{fold}.jsonl"
        if digest(path) != manifest["output_sha256"][path.name]:
            raise ValueError(f"Training export checksum mismatch: {path}")
        rows = read_rows(path, blind=False)
        if len(rows) != count:
            raise ValueError(f"Expected {count} user/assistant pairs: {path}")
        if matched:
            for row in rows:
                prompt, answer = (msg["content"] for msg in row["messages"])
                options = option_letters(prompt)
                labels = json.loads(answer)
                if (
                    not isinstance(labels, list)
                    or not labels
                    or any(not isinstance(x, str) or x not in options for x in labels)
                    or len(labels) != len(set(labels))
                    or (manifest["arm"] == "single" and len(labels) != 1)
                ):
                    raise ValueError(f"Invalid matched JSON training answer in {path}")
            prompts_json = json.dumps([row["messages"][0]["content"] for row in rows],
                                      ensure_ascii=False, separators=(",", ":"))
            if sha256(prompts_json.encode()).hexdigest() != manifest["questions_sha256"][fold]:
                raise ValueError(f"Matched training question checksum mismatch: {path}")
        folds[fold] = rows
    return manifest, folds


def option_letters(prompt: str) -> list[str]:
    """Read the displayed candidate letters from a Liu-style prompt."""
    return re.findall(r"^([A-Z])\. ", prompt, flags=re.MULTILINE)


def check_generation_budget(tokenizer: Tokenizer, rows: list[dict], limit: int) -> None:
    """Verify the longest permitted canonical JSON answer and EOS fit the shared cap."""
    for row in rows:
        letters = option_letters(row["messages"][0]["content"])
        if not letters:
            raise ValueError(f"Missing candidate options: {row['item_id']}")
        canonical = json.dumps(letters, separators=(",", ":"))
        # Leading whitespace is optional. Allow the canonical list plus EOS here.
        if len(tokenizer.encode(canonical, add_special_tokens=False)) + 1 > limit:
            raise ValueError(f"JSON answer exceeds generation cap: {row['item_id']}")


def prompt_ids(tokenizer: Tokenizer, row: ChatRow) -> list[int]:
    """Render the user question using Qwen3's non-thinking generation prefix."""
    return tokenizer.apply_chat_template(
        row["messages"][:1], tokenize=True, add_generation_prompt=True, enable_thinking=False,
    )


def training_row(tokenizer: Tokenizer, row: ChatRow) -> dict[str, list[int]]:
    """Mask the prompt and supervise exactly the answer and end-of-turn token."""
    prompt = prompt_ids(tokenizer, row)
    answer = tokenizer.encode(row["messages"][1]["content"], add_special_tokens=False)
    completion = [*answer, tokenizer.eos_token_id]
    if not answer or len(prompt) + len(completion) > MAX_LENGTH:
        raise ValueError(f"Empty answer or sequence longer than {MAX_LENGTH} tokens")
    return {
        "input_ids": prompt + completion,
        "completion_mask": [0] * len(prompt) + [1] * len(completion),
    }


def train(
    data_dir: Path,
    run_dir: Path,
    seed: int,
    shuffle_seed: int,
    smoke: bool,
    *,
    expected_question_seed: int | None = None,
) -> None:
    """Train one BF16 LoRA adapter from a complete question export in a fresh directory."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import SFTConfig, SFTTrainer

    if run_dir.exists():
        raise FileExistsError(run_dir)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training needs a CUDA GPU with BF16 support")
    manifest, folds = checked_folds(data_dir)
    if expected_question_seed is not None and manifest.get("seed") != expected_question_seed:
        raise ValueError(
            f"Question export seed {manifest.get('seed')} does not match "
            f"expected --question-seed {expected_question_seed}: {data_dir}"
        )
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tokenizer.eos_token = EOS
    datasets = {
        name: Dataset.from_list([training_row(tokenizer, row) for row in rows])
        for name, rows in folds.items()
    }
    run_dir.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    start = monotonic()
    metadata = {
        "schema_version": 1,
        "status": "running",
        "stage": "train",
        "method": "Liu-style reverse lookup",
        "base_model": MODEL,
        "revision": REVISION,
        "seed": seed,
        "shuffle_seed": shuffle_seed,
        "question_seed": manifest["seed"],
        "smoke": smoke,
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "packages": {
            name: version(name)
            for name in ("torch", "trl", "transformers", "peft", "datasets", "accelerate")
        },
        "dataset": manifest,
        "runner_sha256": digest(Path(__file__)),
        "started_at_utc": started,
    }
    write_record(run_dir / "started.json", metadata)
    set_seed(seed)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.bfloat16)
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=str(run_dir / "checkpoints"),
            per_device_train_batch_size=BATCH_SIZE,
            per_device_eval_batch_size=BATCH_SIZE,
            num_train_epochs=5,
            max_steps=2 if smoke else -1,
            learning_rate=2e-4,
            bf16=True,
            max_length=MAX_LENGTH,
            seed=seed,
            data_seed=shuffle_seed,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_only_model=True,
            save_total_limit=1,
            logging_steps=10,
            gradient_checkpointing=True,
            prediction_loss_only=True,
            completion_only_loss=True,
            eos_token=EOS,
            report_to="none",
        ),
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        processing_class=tokenizer,
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
    )
    trainer.train()
    trainer.save_model(str(run_dir / "adapter"))
    tokenizer.save_pretrained(run_dir / "adapter")
    write_record(run_dir / "training-log.json", trainer.state.log_history)
    write_record(run_dir / "run.json", {
        **metadata,
        "status": "completed",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": monotonic() - start,
        "adapter_sha256": digest(run_dir / "adapter/adapter_model.safetensors"),
    })


def infer(run_dir: Path, prompts: Path, output_dir: Path) -> None:
    """Run greedy non-thinking decoding with the adapter protocol’s token cap."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if output_dir.exists():
        raise FileExistsError(output_dir)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Inference needs a CUDA GPU with BF16 support")
    rows = read_rows(prompts, blind=True)
    metadata = json.loads((run_dir / "run.json").read_bytes())
    if (metadata["base_model"], metadata["revision"]) != (MODEL, REVISION):
        raise ValueError("Unexpected adapter model or revision")
    adapter = run_dir / "adapter"
    adapter_digest = digest(adapter / "adapter_model.safetensors")
    if metadata.get("adapter_sha256", adapter_digest) != adapter_digest:
        raise ValueError("Adapter checksum mismatch")
    output_dir.mkdir(parents=True, exist_ok=False)
    start = monotonic()
    started = datetime.now(timezone.utc).isoformat()
    tokenizer = AutoTokenizer.from_pretrained(adapter, padding_side="left")
    experiment = metadata.get("dataset", {})
    matched = experiment.get("protocol") == MATCHED_PROTOCOL
    max_new_tokens = MATCHED_MAX_NEW_TOKENS if matched else 24
    if matched:
        check_generation_budget(tokenizer, rows, max_new_tokens)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=torch.bfloat16,
    )
    model = PeftModel.from_pretrained(model, adapter).to("cuda").eval()
    replies = output_dir / "replies.jsonl"
    with replies.open("x", encoding="utf-8") as stream, torch.inference_mode():
        for start_row in range(0, len(rows), BATCH_SIZE):
            group = rows[start_row : start_row + BATCH_SIZE]
            inputs = tokenizer.pad(
                {"input_ids": [prompt_ids(tokenizer, row) for row in group]}, padding=True,
                return_attention_mask=True, return_tensors="pt",
            ).to("cuda")
            generated = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                top_k=None, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )[:, inputs["input_ids"].shape[1]:].tolist()
            for row, ids in zip(group, generated, strict=True):
                stream.write(json.dumps({
                    "item_id": row["item_id"],
                    "prompt_sha256": sha256(row["messages"][0]["content"].encode("utf-8")).hexdigest(),
                    "response": tokenizer.decode(ids, skip_special_tokens=True).strip(),
                    "finish_reason": "stop" if tokenizer.eos_token_id in ids else "length",
                }, ensure_ascii=False) + "\n")
    protocol_fields = {
        "protocol": MATCHED_PROTOCOL,
        "arm": experiment["arm"],
        "questions_sha256": experiment["questions_sha256"],
        "shuffle_seed": metadata["shuffle_seed"],
        "max_new_tokens": max_new_tokens,
    } if matched else {}
    write_record(output_dir / "completed.json", {
        **protocol_fields,
        "schema_version": 1,
        "items": len(rows),
        "adapter_sha256": adapter_digest,
        "model_revision": REVISION,
        "replies_sha256": digest(replies),
        "prompts_sha256": digest(prompts),
        "training_seed": metadata["seed"],
        "smoke": metadata["smoke"],
        "started_at_utc": started,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": monotonic() - start,
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "packages": {name: version(name) for name in ("torch", "transformers", "peft")},
        "runner_sha256": digest(Path(__file__)),
    })


def main() -> None:
    """Dispatch preflight, training, or blind inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preflight = commands.add_parser("check-data", help="Verify merged training artifacts on CPU")
    preflight.add_argument("data_dir", type=Path)
    fit = commands.add_parser("train")
    fit.add_argument("data_dir", type=Path)
    fit.add_argument("run_dir", type=Path)
    fit.add_argument("--training-seed", required=True, type=int)
    fit.add_argument("--shuffle-seed", type=int, default=42)
    fit.add_argument(
        "--question-seed",
        type=int,
        default=None,
        help="Optional expected question_seed in data_dir/summary.json (FC-12 pairs with --training-seed)",
    )
    fit.add_argument("--smoke", action="store_true", help="Run two optimizer steps, for a smoke check")
    predict = commands.add_parser("infer")
    predict.add_argument("run_dir", type=Path)
    predict.add_argument("prompts", type=Path)
    predict.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    if args.command == "check-data":
        manifest, _ = checked_folds(args.data_dir)
        print(json.dumps(manifest["counts_by_fold"]))
    elif args.command == "train":
        train(
            args.data_dir,
            args.run_dir,
            args.training_seed,
            args.shuffle_seed,
            args.smoke,
            expected_question_seed=args.question_seed,
        )
    else:
        infer(args.run_dir, args.prompts, args.output_dir)


if __name__ == "__main__":
    main()
