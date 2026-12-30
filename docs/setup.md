# Setting up PolyphonicBench (Wiktionary and XXT)

This guide covers environment setup, reproducing and running the **English Wiktionary** track, and reconstructing and running the **Xiaoxuetang (XXT)** track from the repository root.

## 1. Environment and external CLTS catalog

Use Python 3.10 or newer. For the offline First-pair (`pick_one`) verification, only the Python standard library is required. For data rebuilding, CoPaR, pronunciation predictors (*Forward* and *Bidirectional*; code alias `reflex`), and tests, install the package in editable mode:

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -e '.[test,extraction,copar,reflex,prompt]'
```

### CLTS v2.3.0 catalog (required for phonetic distances)

Because [CLTS v2.3.0](https://github.com/cldf-clts/clts/releases/tag/v2.3.0) (CC BY 4.0) is a third-party dataset, it is not redistributed in this repository. Download and extract the `v2.3.0` release either to:

- the default path `datasets/external/clts-2.3.0/`, **or**
- any local directory pointed to by the `SINITIC_CLTS_DATA` environment variable:

```sh
export SINITIC_CLTS_DATA=/path/to/clts-2.3.0
```

Verify that the catalog contains `data/sounds.tsv` and `pkg/transcriptionsystems/bipa/consonants.tsv`.

---

## 2. Wiktionary track

All prepared Wiktionary files live under `datasets/wiktionary/`:

| Path | Rows | Description |
| --- | ---: | --- |
| `datasets/wiktionary/readings.jsonl` | 27,341 | Extracted character records with MC inventories and pronunciation groups |
| `datasets/wiktionary/train-monophonic.csv` | 41,536 | Monophonic training pairs across the four varieties |
| `datasets/wiktionary/dev.csv` | 6,097 | Polyphonic development readings (899 characters) |
| `datasets/wiktionary/test.csv` | 1,430 | Polyphonic test readings (225 characters) |
| `datasets/wiktionary/localities/<tag>/` | — | Seven locality splits (`tw`, `xm`, `qz`, `zz`, `sh`, `sz`, `sx`) |
| `datasets/wiktionary/manifest.json` | — | SHA-256 digests and counts for all 24 split CSVs |

### Verify checksums and offline First-pair baseline

```sh
PYTHONPATH=src python3 -m sinitic.verify_release
```

Expect:

```text
Checksums verified. Wiktionary First-pair (pick_one): 1430 readings, F1 33.49%, exact 20.21%.
```

### Rebuild Wiktionary splits from `readings.jsonl`

```sh
PYTHONPATH=src python3 -m sinitic build-data \
  --source datasets/wiktionary/readings.jsonl \
  --output-dir runs/wiktionary-rebuilt \
  --seed 42
```

Compare the 24 generated CSVs under `runs/wiktionary-rebuilt/` against the SHA-256 digests in [`datasets/wiktionary/manifest.json`](../datasets/wiktionary/manifest.json).

To rebuild from the pinned 1 November 2026 English Wiktionary XML dump (`enwiktionary-20261101-pages-articles.xml.bz2`, SHA-256 verified):

```sh
PYTHONPATH=src python3 -m sinitic rebuild-data --output-dir runs/wiktionary-from-xml
```

### Evaluate baselines, CoPaR, pronunciation predictors, and localities

```sh
export PYTHONPATH="$PWD/src"

# First-pair (pick_one)
python3 -m sinitic eval 1 datasets/wiktionary/test.csv --output-dir runs/wiki-first-pair

# CoPaR (single-variety CLI; use --method copar-multivariety for multi-variety)
python3 -m sinitic fit 3 datasets/wiktionary/train-monophonic.csv datasets/wiktionary/dev.csv
python3 -m sinitic eval 3 datasets/wiktionary/test.csv --output-dir runs/wiki-copar

# Locality comparisons (parent-variety "pooled" vs locality-only "local")
# Default compares the four matched cities: xm, zz, sh, sz
python3 -m sinitic compare-localities 1
python3 -m sinitic compare-localities 3
python3 -m sinitic compare-localities 2 --locality-tag xm
```

### Single-label LLM and polyphonic supervision ablation

The prompt builders, runner, and scorer live in [`src/sinitic/liu_reverse_lookup/`](../src/sinitic/liu_reverse_lookup/README.md). Training requires a separately obtained `Qwen3-8B` snapshot, BF16-capable CUDA hardware, and `src/sinitic/liu_reverse_lookup/requirements.txt`.

```sh
# Inspect Wiktionary question export CLI
PYTHONPATH=src python3 -m sinitic.liu_reverse_lookup.wiki_questions --help
```

### Downstream MC reconstruction

```sh
PYTHONPATH=src python3 -m sinitic.run_downstream_reconstruction --help
```

---

## 3. Xiaoxuetang (XXT) track

Academia Sinica's [Xiaoxuetang](https://xiaoxue.iis.sinica.edu.tw/ccrdata/) survey records are governed by Academia Sinica's academic access terms and are **not redistributed** in this repository. Only the builder (`src/sinitic/xxt/build_data.py`), phonological adapter (`src/sinitic/xxt/xxt_adapter.py`), question utility (`src/sinitic/xxt/questions_xxt.py`), and frozen SHA-256 manifest ([`datasets/xxt/manifest.json`](../datasets/xxt/manifest.json)) are distributed.

### Required directory layout

Place an authorized copy of the prepared XXT input cache under `datasets/xxt/data/`:

```text
datasets/xxt/
└── data/
    ├── sources.sqlite
    ├── history.json
    ├── protected.json
    └── <54 protected survey files listed in protected.json>
```

Access to individual survey downloads alone, without the prepared source cache (`sources.sqlite`, `history.json`, `protected.json`), is insufficient to recover the exact frozen split assignments.

### Build and verify the XXT splits

```sh
PYTHONPATH=src python3 -m sinitic.xxt.build_data \
  --data-dir datasets/xxt/data \
  --output datasets/xxt/splits \
  --skip-workbook \
  --verify-manifest datasets/xxt/manifest.json
```

To audit an existing reconstructed tree without rewriting files:

```sh
PYTHONPATH=src python3 -m sinitic.xxt.build_data \
  --data-dir datasets/xxt/data \
  --output datasets/xxt/splits \
  --audit \
  --skip-workbook \
  --verify-manifest datasets/xxt/manifest.json
```

The `--verify-manifest` check validates every CSV SHA-256 digest against [`datasets/xxt/manifest.json`](../datasets/xxt/manifest.json). After reconstruction, the main track under `datasets/xxt/splits/main/` contains:

| File | Readings | Characters |
| --- | ---: | ---: |
| `train-monophonic.csv` | 13,526 | 2,753 |
| `dev.csv` | 4,052 | 696 |
| `test.csv` | 1,054 | 184 |

The four matched localities (`118` Suzhou, `120` Shanghai, `221` Zhangzhou, `222` Xiamen) are written to `datasets/xxt/splits/local/<survey>/`. The primary track pairs Zhou Fagao's onset and rhyme (`016`) with *Guangyun* tones (`020`), stored in the legacy CSV columns `mc_baxter` and `baxter` and handled by `sinitic.xxt.xxt_adapter`.

### XXT question export and replay

```sh
PYTHONPATH=src python3 -m sinitic.xxt.questions_xxt --help
```

---

## 4. Metrics summary

| Metric | Definition |
| --- | --- |
| Link precision ($P$), recall ($R$), micro-F1 | Sum true-positive, false-positive, and false-negative `(item_id, mc_reading_number)` links across all evaluated readings before computing ratios |
| Exact reading-set accuracy | Fraction of evaluated readings where the predicted set equals the full reference set |
| Prediction coverage | Fraction of evaluated readings with at least one predicted link |

Abstentions remain in the evaluation denominator and all of their reference links count as false negatives.

---

## 5. Run the test suite

```sh
SINITIC_CLTS_DATA=/path/to/clts-2.3.0 PYTHONPATH=src python3 -m pytest -q tests
```
