# Single-label LLM and polyphonic supervision ablation

The **single-label LLM** (code/CSV alias `liu`) adapts Liu et al.'s reverse lookup. It trains on 100 monophonic questions per variety and chooses one historical entry at evaluation. The separate **polyphonic supervision ablation** (`Single`, `Multi`, `Multi capped`) trains the same backbone on polyphonic development questions with either one answer or all documented answers. The `Multi capped` variant keeps only the first selected answer in prompt order.

[Wiktionary questions](wiki_questions.py) and [XXT questions](../xxt/questions_xxt.py) use different transcription systems. The [runner](run.py) and [scorer](score.py) use study-specific inputs. Training requires a separately obtained `Qwen3-8B` snapshot, BF16-capable CUDA hardware, and the [GPU requirements](requirements.txt). This repository excludes model weights and individual replies. See the [setup guide](../../../docs/setup.md) for offline verification and track setup.
