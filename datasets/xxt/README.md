# Xiaoxuetang (XXT) track

Academia Sinica's [Xiaoxuetang](https://xiaoxue.iis.sinica.edu.tw/ccrdata/) survey records are not redistributable under their academic access terms. This repository includes:

- [`src/sinitic/xxt/build_data.py`](../../src/sinitic/xxt/build_data.py) — XXT split builder and manifest verifier
- [`src/sinitic/xxt/xxt_adapter.py`](../../src/sinitic/xxt/xxt_adapter.py) — Zhou Fagao (`016`) + *Guangyun* (`020`) adapter
- [`src/sinitic/xxt/questions_xxt.py`](../../src/sinitic/xxt/questions_xxt.py) — XXT prompt export and replay helper
- [`datasets/xxt/manifest.json`](manifest.json) — SHA-256 digests of the prepared inputs and reconstructed CSV outputs

## Reconstruction

Place an authorized copy of `sources.sqlite`, `history.json`, `protected.json`, and all 54 protected survey files listed in `protected.json` under `datasets/xxt/data/`, preserving their relative paths. Then run from the repository root:

```sh
PYTHONPATH=src python3 -m sinitic.xxt.build_data \
  --data-dir datasets/xxt/data \
  --output datasets/xxt/splits \
  --skip-workbook \
  --verify-manifest datasets/xxt/manifest.json
```

To audit an existing tree without rebuilding:

```sh
PYTHONPATH=src python3 -m sinitic.xxt.build_data \
  --data-dir datasets/xxt/data \
  --output datasets/xxt/splits \
  --audit \
  --skip-workbook \
  --verify-manifest datasets/xxt/manifest.json
```

Access to individual survey records alone, without the prepared source cache, is insufficient to recover the exact frozen split assignments.

## Track counts (`datasets/xxt/splits/main/`)

- `train-monophonic.csv`: 13,526 readings (2,753 characters)
- `dev.csv`: 4,052 readings (696 characters)
- `test.csv`: 1,054 readings (184 characters)

The four matched localities (`118` Suzhou, `120` Shanghai, `221` Zhangzhou, `222` Xiamen) are exported under `datasets/xxt/splits/local/<survey>/`. Legacy CSV columns `mc_baxter` and `baxter` store XXT triplets here and are parsed by `sinitic.xxt.xxt_adapter`.
