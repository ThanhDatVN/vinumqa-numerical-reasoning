# Notebook roadmap

**English** · [Tiếng Việt](README.vi.md)

Ten notebooks are numbered **00–09** in reading order. A notebook can produce
several configurations. Configuration IDs use descriptive English names;
[legacy names](../docs/stage_names.md) remain readable through the loader.
The experiment notebooks themselves use Vietnamese.

## Contents and outputs

| Notebook | Outputs | Open in Colab |
| --- | --- | --- |
| [00 · Data audit](00_data_audit.ipynb) | Gold-label quality report | [Colab](https://colab.research.google.com/github/ThanhDatVN/vinumqa-numerical-reasoning/blob/main/notebooks/00_data_audit.ipynb) |
| [01 · Basic prompt](01_baseline_basic.ipynb) | `01_basic_prompt` | [Colab](https://colab.research.google.com/github/ThanhDatVN/vinumqa-numerical-reasoning/blob/main/notebooks/01_baseline_basic.ipynb) |
| [02 · Prompt engineering](02_prompt_engineering.ipynb) | `02_engineered_prompt` | [Colab](https://colab.research.google.com/github/ThanhDatVN/vinumqa-numerical-reasoning/blob/main/notebooks/02_prompt_engineering.ipynb) |
| [03 · Qwen3 fine-tuning](03_sft_qwen3.ipynb) | `03_sft`, SFT data and adapter | [Colab](https://colab.research.google.com/github/ThanhDatVN/vinumqa-numerical-reasoning/blob/main/notebooks/03_sft_qwen3.ipynb) |
| [04 · Self-evaluation](04_self_evaluation.ipynb) | `04_self_evaluation` | [Colab](https://colab.research.google.com/github/ThanhDatVN/vinumqa-numerical-reasoning/blob/main/notebooks/04_self_evaluation.ipynb) |
| [05 · ACE playbook learning](05_ace.ipynb) | `05_ace`, `05_basic_ace` and two random controls | [Colab](https://colab.research.google.com/github/ThanhDatVN/vinumqa-numerical-reasoning/blob/main/notebooks/05_ace.ipynb) |
| [06 · Method combinations](06_combination.ipynb) | `06_prompt_ace`, `04_self_evaluation_sampling` and matrix analysis | [Colab](https://colab.research.google.com/github/ThanhDatVN/vinumqa-numerical-reasoning/blob/main/notebooks/06_combination.ipynb) |
| [07 · Sampling and retrieval](07_sampling_and_retrieval.ipynb) | `08_self_consistency`, `09_example_retrieval` | [Colab](https://colab.research.google.com/github/ThanhDatVN/vinumqa-numerical-reasoning/blob/main/notebooks/07_sampling_and_retrieval.ipynb) |
| [08 · Candidate selection](08_candidate_selection.ipynb) | `10_candidate_selection` | [Colab](https://colab.research.google.com/github/ThanhDatVN/vinumqa-numerical-reasoning/blob/main/notebooks/08_candidate_selection.ipynb) |
| [09 · Final report](09_final_report.ipynb) | `metrics_*.csv`, `statistical_tests_*.csv`, `report_*.png` | [Colab](https://colab.research.google.com/github/ThanhDatVN/vinumqa-numerical-reasoning/blob/main/notebooks/09_final_report.ipynb) |

## Dependencies

```mermaid
flowchart TD
    N00[00 · Data audit] --> N01[01 · Basic prompt]
    N01 --> N02[02 · Prompt engineering]
    N02 --> N03[03 · SFT]
    N02 --> N04[04 · Self-evaluation]
    N04 --> N05[05 · ACE]
    N05 --> N06[06 · Combination matrix]
    N02 --> N07[07 · Sampling and retrieval]
    N07 --> N08[08 · Candidate selection]
    N03 --> N09[09 · Final report]
    N06 --> N09
    N08 --> N09
```

Arrows indicate the order needed to obtain inputs or comparison results. SFT is
a separate branch: notebooks 04–08 use the base model rather than the SFT adapter.
Notebook 06 requires the playbook from 05; notebook 08 requires the five stored
solutions in `09_example_retrieval`, produced by notebook 07. Sampling can start after 02
without waiting for SFT or ACE.

Notebook 09 reads available configurations and skips missing ones. A complete
report requires outputs from all branches; running 09 on an empty Drive folder
does not recreate the experiments.

## Running the notebooks

- **00 and 09** run on CPU. **01–08** require a GPU for real experiments.
- Notebook 03 has three phases: build data → train → evaluate. Follow its runtime
  restart instructions to avoid unintentionally repeating training.
- Notebook 05 uses a Reflector API. Put `OPENAI_API_KEY` in Colab Secrets rather
  than notebook cells or Git commits.
- Colab outputs default to `/content/drive/MyDrive/vinumqa_runs`.
- Committed notebooks have no outputs. Verifiable experiment results are stored
  separately in [`../results/`](../results/).

See the [reproduction guide](../docs/reproduction.md) for local CPU execution,
path configuration and checks to run before using a GPU.
