# PolyphonicBench datasets

The two evaluation tracks are separated into `datasets/wiktionary/` and `datasets/xxt/`:

- **`datasets/wiktionary/`** — Prepared English Wiktionary track (distributed in this repository).
- **`datasets/xxt/`** — Xiaoxuetang (XXT) track (reconstructed locally from authorized inputs using [`xxt/manifest.json`](xxt/manifest.json); raw survey records are not redistributed). See [`xxt/README.md`](xxt/README.md).
- **`datasets/checksums.txt`** — Top-level SHA-256 digests verified by `python3 -m sinitic.verify_release`.

## Wiktionary track (`datasets/wiktionary/`)

| File | Rows | Unit |
| --- | ---: | --- |
| `train-monophonic.csv` | 41,536 | One modern reading of a character with one MC reading |
| `dev.csv` | 6,097 | One scorable modern reading of a character with multiple MC readings (899 characters) |
| `test.csv` | 1,430 | One scorable modern reading of a character with multiple MC readings (225 characters) |
| `localities/<tag>/` | — | Seven locality splits (`tw`, `xm`, `qz`, `zz`, `sh`, `sz`, `sx`) with identical character assignments |
| `readings.jsonl` | 27,341 | Character-level source records extracted from the 1 November 2026 dump |
| `manifest.json` | — | SHA-256 digests and counts for all 24 CSVs |

Each CSV row has a stable `item_id`, `character`, `variety`, and `modern_spelling`. Training rows include `mc_baxter`. Development and test rows include JSON arrays `candidate_mc_readings` (each with `reading_number` and `baxter`), `reference_mc_reading_numbers`, and a one-based `source_rank`. Both `mc_baxter` and `baxter` store Wiktionary's Baxter 2014 notation on the Wiktionary track (and Zhou Fagao `016` onset/rhyme with *Guangyun* `020` tone on the XXT track).

A character is assigned to a single split across all varieties and localities, targeting a 20% test share overall and within each variety and locality. Evaluation items require usable numbered links in every relevant attestation.

## Attribution

- **English Wiktionary** — Derived from the [1 November 2026 English Wiktionary dump](https://dumps.wikimedia.your.org/enwiktionary/20261101/) and credited to English Wiktionary contributors under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See [pronunciation standards](../docs/pronunciation-standards.md#modern-ipa-in-pronunciation-predictor-scoring) and [`wiktionary/manifest.json`](wiktionary/manifest.json).
- **CLTS v2.3.0** — [Cross-Linguistic Transcription Systems 2.3.0](https://github.com/cldf-clts/clts/releases/tag/v2.3.0) is credited to the CLTS contributors under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It is not redistributed here; see [setup instructions](../docs/setup.md#clts-v230-catalog-required-for-phonetic-distances).
- **Xiaoxuetang (XXT)** — Provided by [Academia Sinica](https://xiaoxue.iis.sinica.edu.tw/ccrdata/) under its academic access terms. Raw survey records and derived XXT split CSVs are not redistributed.
