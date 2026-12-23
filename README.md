# Multilingual Speech-driven Lip Motion Generation Robust to Speaking Rate

This repository provides the command-line interface, motion format conversion, FlexAvatar rendering adapter and SyncNet/Wav2Lip evaluation tools for multilingual speech-driven lip motion.

## Source repository and local TTA deployment

**Generation requires an authorized local installation.** Speech preprocessing, audio conditioning, motion generation and decoding are distributed separately. The public checkout excludes these implementations, model weights, recordings, photographs, tracking assets, environments and internal manifests.

A source clone alone does not include the trained deployment. The project-specific step-9,000 checkpoint is not the upstream ARTalk checkpoint. See [required assets](docs/ASSETS.md), [environment setup](docs/ENVIRONMENT.md) and [attribution](THIRD_PARTY.md).

## License

Project-authored portions are licensed under the [GNU GPL version 3 only](LICENSE), with the specific GPLv3 §7 additional permission in [DEPENDENCY_EXCEPTION.md](DEPENDENCY_EXCEPTION.md). See [LICENSING.md](LICENSING.md) for the scope of this grant. ARTalk-derived portions retain their MIT notices.

External code and snippets, model weights (including the project-specific step-9,000 fine-tuned checkpoint), and data are outside this project's GPL grant and retain their applicable terms. The complete pipeline is **not automatically licensed for commercial use**: upstream noncommercial restrictions and other conditions remain in force. See [THIRD_PARTY.md](THIRD_PARTY.md) for origins and observed terms, and [ASSETS.md](docs/ASSETS.md) for separately supplied assets.

## Run the complete local installation

For evaluation, see [scoring commands](docs/SERVER_TESTING.md) and [LSE metric definitions](docs/LSE_METRICS.md).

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

The local evaluation uses the frozen model without per-recording fitting. The evaluation tools use the Wav2Lip scoring scripts. See [server commands and live score output](docs/SERVER_TESTING.md) for saved scores, selected generation, full generation and video rescoring. The exact [LSE formulas, official reference code and papers](docs/LSE_METRICS.md) are documented separately. The original runbook, `local_docs/TTA_RUNBOOK.md`, is available only in the local deployment and is excluded from the public repository.

## Acquire author source separately

```bash
python3 scripts/fetch_upstreams.py --fetch
python3 scripts/fetch_upstreams.py --check
```

The standard-library tool downloads the required source subset directly from pinned official repositories into Git-ignored `third_party/` and `vendor/`. It checks hashes, applies three documented local-path patches and retains license notices. Valid files are reused; edited files are never overwritten. It does not download weights/data/private modules, run upstream setup scripts, or install native renderer dependencies.

Models, data and exact deployment configuration must be obtained separately as described in [ASSETS.md](docs/ASSETS.md). AW/TOG original code and weights are confidential transferred technology and are not published. TOG network/VOCA preprocessing compatibility modules remain installed locally but are excluded from Git; TOG state-dictionary weights alone cannot implement the network architecture. Published adapters only connect authorized local components.

## Attribution and release checks

See [THIRD_PARTY.md](THIRD_PARTY.md) and [CITATIONS.bib](CITATIONS.bib) for component origins, papers and observed terms. Modified integrations retain code-level notices. See the [ARTalk MIT license](LICENSES/ARTalk.txt) for the upstream source excerpts. No blanket license overrides upstream code, model or data terms.

```bash
python3 -m unittest discover -s tests -v
git diff --cached --stat
python3 scripts/check_release.py
```

Run this check in a Git checkout. Review the staged diff above and stage any intended edits before rerunning the check. Unstaged edits and untracked files are excluded.

The release check inspects staged Git objects to reject copied source trees, model/data files, local research modules and internal manifests. The full local deployment is verified separately with `python3 run.py verify`.
