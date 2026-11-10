# Multilingual Speech-driven Lip Motion Generation Robust to Speaking Rate

This repository provides the command-line interface, motion format conversion, FlexAvatar rendering adapter and SyncNet/Wav2Lip evaluation tools for multilingual speech-driven lip motion.

## Source repository and local TTA deployment

**Generation requires an authorized local installation.** Speech preprocessing, audio conditioning, motion generation and decoding are distributed separately. The public checkout excludes these implementations, model weights, recordings, photographs, tracking assets, environments and internal manifests.

A source clone alone does not include the trained deployment. The project-specific step-9,000 checkpoint is not the upstream ARTalk checkpoint. See [required assets](docs/ASSETS.md), [environment setup](docs/ENVIRONMENT.md) and [attribution](THIRD_PARTY.md).

## Run the complete local installation

From the prepared local project directory:

```bash
python3 run.py verify
python3 run.py run --gpus 0 --output outputs/tta900 --background
python3 run.py status --output outputs/tta900
```

The frozen local evaluation uses **15 languages, 90 total recordings and 10 identities: 900 combinations**. Each language has six recordings: two each in slow/medium/fast categories. TTA refers to the Korean testing organization, not test-time adaptation.

Use `--gpus 0,1` when two GPUs are available. Repeat the same command to resume. Scope/hashes are checked; failed or missing evaluations are not silently omitted. Use a new output directory after changing code, configuration or GPU allocation.

| Output under `outputs/tta900/` | Content |
|---|---|
| `workers/*/videos/` | Videos with audio, lossless MKV evaluation inputs |
| `workers/*/motions/` | FLAME motion arrays |
| `cell.csv` | Official D/C per audio–identity pair |
| `language.csv`, `identity.csv`, `utterance.csv` | Grouped scores |
| `summary.json` | Completion count, averages and thresholds |
| `logs/`, `evaluation/` | Progress and evaluator receipts |

The local evaluation uses the frozen model without per-recording fitting. The evaluation tools use the Wav2Lip scoring scripts. The original local runbook is retained at `local_docs/TTA_RUNBOOK.md`.

## Acquire author source separately

```bash
python3 scripts/fetch_upstreams.py --fetch
python3 scripts/fetch_upstreams.py --check
```

The standard-library tool downloads the required source subset directly from pinned official repositories into Git-ignored `third_party/` and `vendor/`. It checks hashes, applies three documented local-path patches and retains license notices. Valid files are reused; edited files are never overwritten. It does not download weights/data/private modules, run upstream setup scripts, or install native renderer dependencies.

Models, data and exact deployment configuration must be obtained separately as described in [ASSETS.md](docs/ASSETS.md). TOG network/VOCA preprocessing compatibility modules remain installed locally but are excluded from Git; TOG state-dictionary weights alone cannot implement the network architecture.

## Attribution and release checks

See [THIRD_PARTY.md](THIRD_PARTY.md) and [CITATIONS.bib](CITATIONS.bib) for component origins, papers and observed terms. Modified integrations retain code-level notices. See the [ARTalk MIT license](LICENSES/ARTalk.txt) for the upstream source excerpts. No blanket license overrides upstream code, model or data terms.

```bash
python3 -m unittest discover -s tests -v
python3 scripts/check_release.py
```

The release check inspects staged Git objects to reject copied source trees, model/data files, local research modules and internal manifests. The full local deployment is verified separately with `python3 run.py verify`.
