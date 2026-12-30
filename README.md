# PolyphonicBench (`sinitic`)

PolyphonicBench evaluates **polyphonic matching**: recovering all and only the documented links between Middle Chinese (MC) entries and modern readings in Mandarin, Cantonese, Southern Min Hokkien, and Northern Wu. A reading may link to multiple historical entries. English Wiktionary and Xiaoxuetang (XXT) are evaluated separately.

## Quick start (offline verification)

With Python 3.10 or newer, run from the repository root:

```sh
PYTHONPATH=src python3 -m sinitic.verify_release
```

This standard-library check verifies the manifest SHA-256 digests and replays the Wiktionary **First-pair** (`pick_one`) baseline. Expect **1,430 readings, F1 33.49%, exact 20.21%**.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/sinitic/` | Core package, CLI (`python3 -m sinitic`), methods (`pick_one`, `copar`, `reflex`), `liu_reverse_lookup/`, `xxt/`, `run_downstream_reconstruction.py`, and `verify_release.py` |
| `datasets/wiktionary/` | Prepared Wiktionary source (`readings.jsonl`), variety and locality CSV splits, and `manifest.json` |
| `datasets/xxt/` | Reconstruction guide and frozen `manifest.json` for locally reconstructed XXT splits (raw XXT data are not redistributed) |
| `docs/` | [Setup guide](docs/setup.md) and [pronunciation conventions](docs/pronunciation-standards.md) |
| `tests/` | Unit and regression tests for both tracks |

## Documentation

- [Complete setup guide (Wiktionary and XXT tracks)](docs/setup.md)
- [Dataset layout, schema, and attribution](datasets/README.md)
- [XXT track reconstruction guide](datasets/xxt/README.md)
- [Pronunciation normalization conventions](docs/pronunciation-standards.md)
- [Single-label LLM and polyphonic supervision ablation](src/sinitic/liu_reverse_lookup/README.md)

## Attribution and licensing

See [LICENSE](LICENSE). Third-party resources retain their respective terms: English Wiktionary data are used under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), [CLTS v2.3.0](https://github.com/cldf-clts/clts/releases/tag/v2.3.0) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (downloaded separately, not bundled), `Qwen3-8B` under Apache 2.0, and [Xiaoxuetang](https://xiaoxue.iis.sinica.edu.tw/ccrdata/) under Academia Sinica's academic access terms (not redistributed). See [`datasets/README.md`](datasets/README.md#attribution).
