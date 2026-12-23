# References and provenance

**English** · [Tiếng Việt](references.vi.md)

## Dataset and methods

- **ViNumQA:** Le Ngoc Toan, Ha My Linh, Pham Thi Duc, Ngo The Quyen and Nguyen
  Thi Minh Huyen (2025). [VLSP 2025 challenge: Numerical Reasoning Question and
  Answer](https://aclanthology.org/2025.vlsp-1.25/), VLSP 2025, pp. 187–196.
  This publication describes the dataset and shared task.
- **Qwen3-8B:** the [Qwen model card](https://huggingface.co/Qwen/Qwen3-8B)
  documents the base model used in the experiments.
- **Agentic Context Engineering:** [Agentic Context Engineering: Evolving
  Contexts for Self-Improving Language Models](https://arxiv.org/abs/2510.04618).
  This project adapts the Generator–Reflector–Curator workflow to its DSL and
  Vietnamese data; it is not a canonical reproduction of every paper setting.

## Inherited research materials

A public reference implementation for the same research direction is
[`hoangbuituananh132109/Numerical-Reasoning-QA-for-Vietnamese-Finance`](https://github.com/hoangbuituananh132109/Numerical-Reasoning-QA-for-Vietnamese-Finance).
It contains inference notebooks, prompts, data and historical baseline metrics.

The first project commit included `reference/`, containing prompts, notebooks
and predictions from earlier research. That directory was removed from the
working tree when results were finalized, but remains available in Git history.
These are historical paths rather than required current files:

| Historical path | Role |
| --- | --- |
| `reference/original_notebooks/prompt_builder.py` | Source of the two reference system prompts |
| `reference/original_notebooks/inference_with_difference_models.ipynb` | Reference inference settings |
| `reference/original_notebooks/finetune_phi4.ipynb` | Reference LoRA configuration |
| `reference/original_notebooks/02_ace_finqa_ENGLISH.ipynb` | ACE reference for FinQA |
| `reference/baseline_results/` | Predictions from five historical comparison models |

`vinumqa/_prompt_text.py` preserves the reference prompts;
`vinumqa/prompts.py` constructs the experimental variants. `BASELINE_RESULTS`
contains historical comparison metrics, not five models rerun as part of the
current 13-configuration result set.

## Data and copyright

The ViNumQA JSON files were inherited from data already in the repository. The
VLSP publication establishes their academic context; the repository lacks a
manifest verifying these exact files against a specific official release and
its separate data terms. See the [data guide](../data/README.md).

[`LICENSE`](../LICENSE) preserves the inherited notice
`Copyright (c) 2025 hoangbuituananh`. Current project authorship is recorded in
the README and `CITATION.cff`; it does not replace copyright attribution for
inherited components.
