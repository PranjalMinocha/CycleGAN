# CycleGAN — MRI Image Translation

**Live demo: [cyclegan-mri.vercel.app](https://cyclegan-mri.vercel.app/)**

Explore T1 → T2 → T1 and T2 → T1 → T2 using the original saved generator weights. The static website presents **16 precomputed examples**, comparison wipes, cycle reconstructions, absolute-error heatmaps, and file/checkpoint provenance.

## What runs in the demo

Switching examples selects results computed offline from `g_model_AtoB_002250.h5` and `g_model_BtoA_002250.h5`. No model runs in the browser and no inference server or API is called. There is no arbitrary-image upload. The two original models total approximately 283 MB and have 35,276,553 parameters each; a forward pass plus cycle reconstruction took about eight seconds per sample on the export CPU. Browser inference has not been implemented or benchmarked.

The examples are eight evenly spaced files from each repository training folder, not held-out test data. Input and cycle reconstruction are comparable; a generated translation is **not a measured paired target scan**. Cycle reconstruction error is not translation accuracy or clinical validation. Generated contrasts can alter or invent anatomical details. This project is a research visualization, not a diagnostic tool.

## Reproduce original-weight inference

Use Python 3.12 and an isolated environment:

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r scripts/requirements.txt
.venv/Scripts/python scripts/download_checkpoints.py
.venv/Scripts/python scripts/export_results.py
.venv/Scripts/python -m unittest discover -s tests -p test_inference.py
```

The download script retrieves the two public Git LFS objects into ignored `.artifacts/checkpoints/` and verifies their original SHA-256 hashes and sizes. The exporter also accepts materialized LFS files in `Generator Models/`. An inspection download under `.git/inspection-checkpoints/` is supported for the existing working checkout. Large model files are not duplicated in the static deployment.

`web/results.json` records checkpoint hashes, source hashes, output hashes, metrics, runtime versions and inference times. CPU/backend floating-point differences can change last-bit results on regeneration. See [METHODOLOGY.md](METHODOLOGY.md) for architecture and numerical details.

## Run the website

```powershell
python -m http.server 8000 --directory web
node --check web/app.js
node --test tests/results.test.cjs
```

Open http://localhost:8000. On Vercel use the repository root, framework **Other**, no install command, build command `node --check web/app.js`, and output `web`. These settings are in `vercel.json`. The deployment needs no TensorFlow installation, GPU, account, or model API key.

## Original project and credits

Original notebook and training code are retained. The notebook loads `_000250` files, available checkpoint files are `_002250`, and old generated snapshots are labeled `_002300`. This explorer uses step **2250** consistently; it does not present the old snapshots as newly reproduced results. Some tutorial comments mention Monet/photo; the project data and demo are MRI T1/T2.

Original reference: [DigitalSreeni tutorial](https://www.youtube.com/watch?v=2MSGnkir9ew), [python_for_microscopists CycleGAN example](https://github.com/bnsreenu/python_for_microscopists/tree/master/253_254_cycleGAN_monet2photo). Original implementation also credits Jason Brownlee. Historical README: [docs/ORIGINAL_README.md](docs/ORIGINAL_README.md).
