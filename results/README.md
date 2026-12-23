# Stored experiment results

**English** · [Tiếng Việt](README.vi.md)

Per-example predictions and metadata support CPU verification. Current aggregate
reports use the correct comparison tree; original reports are preserved under
`archive/`.

## Artifacts

| File | Contents |
| --- | --- |
| [`stages/`](stages/) | 13 pairs of `<stage>.jsonl` and `<stage>_meta.json`, with 497 examples each |
| [`metrics.csv`](metrics.csv) | Nine main configurations; controls are available in `stages/` |
| [`statistical_tests.csv`](statistical_tests.csv) | 38 paired-test rows covering EA and PA |
| [`report.png`](report.png) | Aggregate report rebuilt from notebook 09; original Vietnamese labels |
| [`report_metadata.json`](report_metadata.json) | Environment versions and source/input hashes for the report |
| [`archive/`](archive/) | Three original reports dated September 22, 2026 |
| [`playbook_ace_engineered.txt`](playbook_ace_engineered.txt) | Playbook learned with the engineered prompt |
| [`playbook_ace_basic.txt`](playbook_ace_basic.txt) | Playbook learned with the basic prompt |
| [`commit_map.json`](commit_map.json) | Original metadata commit IDs mapped to the maintained Git history |
| [`stage_names.json`](stage_names.json) | Previous/current stage IDs and hashes of unchanged prediction files |

A `stage` ID such as `09_example_retrieval` identifies a configuration rather
than a notebook number. See the [notebook-to-output map](../notebooks/README.md)
and [old-to-current name mapping](../docs/stage_names.md).

## Data format

Each JSONL line represents one example:

| Field | Meaning |
| --- | --- |
| `id`, `question` | Example ID and question |
| `gold_program`, `gold_answer` | Gold program and answer |
| `program_step1`, `program_step2`, `final_program` | Generation passes and final program |
| `pred_value` | Executed value |
| `ea`, `pa_strict`, `pa_loose` | Correctness flags for each metric |
| `outcome` | Outcome category assigned by the scorer |
| `cac_program`, `cac_gia_tri` | Candidates and executed values for K-sample configurations |
| `cac_ea`, `cac_pa` | Per-candidate gold-based analysis flags, unused for inference-time selection |

Metadata records aggregate metrics, generation parameters, environment, hardware
and the original run's commit ID. `commit_map.json` links those IDs to commits
with **identical source trees** after commit-attribution maintenance. The full
mapping and pre-maintenance Git bundle are stored outside this repository on
the working machine.

## Rebuild the figures and report

From the repository root, after installing `requirements.txt`:

```bash
python tools/generate_figures.py --language en --source results/stages --output outputs/figures
python tools/rebuild_report.py --source results/stages --output outputs/report
```

Compare with the [detailed results](../docs/results.md). Image bytes can vary with
Matplotlib or font versions. `rebuild_report.py` executes notebook 09's CPU cells
on a temporary copy of the inputs. Published reports have stable filenames;
direct notebook execution uses timestamps. The aggregate notebook report retains
Vietnamese labels; individual documentation figures support both languages.
See the [archive notes](archive/README.md) for corrected comparison pairs.

Large adapters, checkpoints, generated SFT data and raw logs are excluded from
Git. New runs use `runs/` locally or their own Drive folder.
