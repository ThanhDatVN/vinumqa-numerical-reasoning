# ViNumQA

**Numerical reasoning over Vietnamese financial reports**

**English** · [Tiếng Việt](README.vi.md)

[![Tests](https://github.com/ThanhDatVN/vinumqa-numerical-reasoning/actions/workflows/tests.yml/badge.svg)](https://github.com/ThanhDatVN/vinumqa-numerical-reasoning/actions/workflows/tests.yml)
[![MIT license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

An empirical study of **Qwen3-8B** for financial question answering over text and
tables. The model generates an **executable DSL program**; a shared executor
computes the answer and evaluates its correctness.

The experiments compare prompt engineering, supervised fine-tuning (SFT),
self-evaluation, Agentic Context Engineering (ACE), sampling multiple solutions,
example retrieval and model-based candidate selection.

| Model | Dataset splits | Best stored test result |
| --- | --- | --- |
| Qwen3-8B · 4-bit · vLLM | 2,993 train · 584 validation · 497 test | **EA 79.28% · PA_strict 73.64%** |

**Project author:** [ThanhDatVN](https://github.com/ThanhDatVN)

[Quick start](#quick-start-on-cpu) · [Results](#main-results) ·
[Notebooks](notebooks/README.md) · [Methodology](docs/methodology.md) ·
[Reproduction](docs/reproduction.md) · [Source guide](vinumqa/README.md)

## Task and approach

Each input contains a Vietnamese question, a table and the surrounding financial
text. The output is a sequence of operations connected through `#N` references:

```text
program: subtract(19296, 18511), divide(#0, 18511)
answer: 0.0424
```

The DSL supports `add`, `subtract`, `multiply`, `divide`, `exp`, `greater` and
four row-based table operations: `table_max`, `table_min`, `table_sum`,
`table_average`.

```mermaid
flowchart LR
    A[Question + table + text] --> B[Build prompt]
    B --> C[Qwen3-8B generates a program]
    C --> D[Execute DSL]
    D --> E[Computed answer]
    E --> F[Evaluate EA and PA]
```

| Metric | Definition |
| --- | --- |
| **EA** | Compare the executed value with the gold answer; the primary metric |
| **PA_strict** | Compare programs after strict normalization |
| **PA_loose** | A separate normalization rule used for historical baseline comparisons |

PA_loose can be lower than PA_strict because the two rules differ. See
[`vinumqa/dsl.py`](vinumqa/dsl.py) for the definitions.

## Quick start on CPU

Use Python 3.11 or newer and run commands from the repository root:

```bash
git clone https://github.com/ThanhDatVN/vinumqa-numerical-reasoning.git
cd vinumqa-numerical-reasoning
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux/macOS or
`.venv\Scripts\Activate.ps1` in PowerShell. In PowerShell, also run
`$env:PYTHONUTF8 = "1"` to display Vietnamese output correctly. Then run:

```bash
python -m pip install -r requirements.txt
python -m pytest tests/ -q
python tools/validate_project.py --full
python tools/generate_figures.py --language en --output outputs/figures
python tools/rebuild_report.py --output outputs/report
```

The last two commands rebuild six figures and the aggregate report from
**13 stored configurations** in [`results/stages/`](results/stages/). They require
no GPU, model download or API key. Image bytes can differ across plotting-library
and font versions.

For GPU inference and training, see the [reproduction guide](docs/reproduction.md).

## Main results

All configurations use the same 497 test questions. EA and PA are percentages;
`Δ EA` is measured in **percentage points against the parent configuration**,
rather than the preceding table row.

| Configuration | Change | Parent | EA (%) | PA_strict (%) | Δ EA |
| --- | --- | --- | ---: | ---: | ---: |
| `01_basic_prompt` | Basic prompt | — | 43.46 | 40.44 | — |
| `02_engineered_prompt` | Instructions and fixed examples | `01_basic_prompt` | 68.01 | 63.98 | +24.55 |
| `03_sft` | SFT with LoRA | `02_engineered_prompt` | 70.02 | 64.19 | +2.01 |
| `04_self_evaluation` | Second-pass self-evaluation | `02_engineered_prompt` | 69.82 | 63.58 | +1.81 |
| `05_ace` | Add an ACE playbook | `04_self_evaluation` | 69.82 | 64.39 | 0.00 |
| `08_self_consistency` | K=5, temperature 0.7 and error repair | `02_engineered_prompt` | 73.24 | 67.81 | +5.23 |
| `09_example_retrieval` | Replace fixed examples with BM25 retrieval | `08_self_consistency` | 77.87 | 72.43 | +4.63 |
| **`10_candidate_selection`** | **Model-based candidate selection** | `09_example_retrieval` | **79.28** | **73.64** | **+1.41** |

![Results by configuration and comparison parent](docs/figures/en/01_experiment_tree.png)

**Interpretation.** Prompt engineering produces the largest measured gain.
Multiple-solution sampling and example retrieval improve EA further. The
individual gains from SFT, self-evaluation and candidate selection do not reach
statistical significance at 0.05. Tests have not been adjusted for multiple
comparisons.

The **+5.23** gain combines K=5, a higher temperature and error repair; it does not
isolate voting alone. The **+4.63** gain changes both example selection and the
number of examples, from two to three.

See the [full results and controls](docs/results.md),
[metrics CSV](results/metrics.csv) and [statistical tests CSV](results/statistical_tests.csv).

## Repository guide

```text
.
├── README.md / README.vi.md   English and Vietnamese overviews
├── CITATION.cff              Project citation
├── requirements.txt          CPU testing and analysis dependencies
├── vinumqa/                  Data, DSL, prompts, pipeline, SFT, ACE and statistics
├── notebooks/                10 notebooks in reading order, 00–09
├── data/                     ViNumQA splits and schema documentation
├── results/                  Predictions, metadata, playbooks and reports
├── docs/                     Methodology, detailed results, guides and figures
├── tools/                    Validation, notebook smoke tests and report generation
├── tests/                    Library tests and real-data regression checks
└── .github/workflows/        GitHub Actions checks
```

Documentation is available in **English (`*.md`)** and **Vietnamese (`*.vi.md`)**,
with a language switch at the top of each page. Filenames use English `snake_case`.
Result files use descriptive English configuration IDs. The
[name migration guide](docs/stage_names.md) maps previous IDs to current names;
the loader can still read existing outputs saved under the old names.
Data keys and Vietnamese experiment text retain their original representation.
**Notebook numbers describe reading order; configuration IDs identify results.**

## Notebook roadmap

| Notebook | Purpose | Runtime |
| --- | --- | --- |
| [`00_data_audit`](notebooks/00_data_audit.ipynb) | Inspect data and gold labels | CPU |
| [`01_baseline_basic`](notebooks/01_baseline_basic.ipynb) | Basic prompt | GPU |
| [`02_prompt_engineering`](notebooks/02_prompt_engineering.ipynb) | Instructions and examples | GPU |
| [`03_sft_qwen3`](notebooks/03_sft_qwen3.ipynb) | Build SFT data, train and evaluate | GPU |
| [`04_self_evaluation`](notebooks/04_self_evaluation.ipynb) | Review generated solutions | GPU |
| [`05_ace`](notebooks/05_ace.ipynb) | Learn playbooks and run controls | GPU + Reflector API |
| [`06_combination`](notebooks/06_combination.ipynb) | Self-evaluation × ACE matrix | GPU |
| [`07_sampling_and_retrieval`](notebooks/07_sampling_and_retrieval.ipynb) | K=5, repair and example retrieval | GPU |
| [`08_candidate_selection`](notebooks/08_candidate_selection.ipynb) | Select among stored candidates | GPU |
| [`09_final_report`](notebooks/09_final_report.ipynb) | Aggregate results and run paired tests | CPU |

Dependencies, output IDs and Colab links are listed in the
[notebook guide](notebooks/README.md).

## Research limitations

- **Test independence:** some prompt rules were informed by gold-label statistics
  from train, validation and test. These are exploratory results; independent
  generalization claims require an evaluation set unused during prompt design.
- **Uncertainty:** one stored run per configuration on 497 questions. Confidence
  intervals over questions do not measure variation across seeds or model runs.
- **Hardware:** stored runs use A100-40GB. Environment, batching and GPU kernels
  can change generated outputs even with the same seed and parameters.
- **External costs:** ACE uses `gpt-4o-mini` through an API for reflection.
  Inference timings exclude the full costs of SFT, playbook learning and API use.
- **Error analysis:** structural error labels are diagnostic indicators;
  manually reviewed annotations are needed to establish causes such as incorrect
  table-cell selection.

## Citation and license

Use [`CITATION.cff`](CITATION.cff) to cite this project. Software is distributed
under [MIT](LICENSE), preserving the inherited copyright notice. Dataset and
source provenance are documented separately in the [data guide](data/README.md)
and [references](docs/references.md).
