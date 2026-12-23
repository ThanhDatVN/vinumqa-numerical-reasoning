# The `vinumqa` library

**English** · [Tiếng Việt](README.vi.md)

Shared logic for the ten [experiment notebooks](../notebooks/README.md).
All configurations use the same executor and scoring code so their reported
accuracies remain comparable.

## Modules

| Module | Responsibility |
| --- | --- |
| `dsl` | Parse and execute DSL programs; compute EA and PA |
| `data` | Load ViNumQA, sample strata and audit gold-label quality |
| `prompts` | `PromptKit`: nested prompts plus self-evaluation, repair and selection prompts |
| `_prompt_text` | Preserved reference prompt text |
| `pipeline` | Shared generation, voting, repair, selection and scoring pipeline |
| `fewshot` | Self-contained BM25 example retrieval |
| `sft` | Rejection-sampling data and LoRA/TrainingArguments configuration |
| `stats` | Exact paired McNemar tests and bootstrap confidence intervals |
| `io_utils` | Read and write per-configuration results |
| `stages` | Canonical configuration IDs and legacy lookup for predictions, ACE playbooks and checkpoints |
| `ace/` | Error clusters, playbooks, retrieval, quality gates, reflection and training |

## Design principles

**Inject generation through `generate_fn`.** `run_pipeline` and `AceTrainer`
receive a function that accepts prompts and returns model outputs. The library
can therefore be tested with a fake generator on CPU.
`tools/smoke_test_notebooks.py` exercises seven generation/training notebooks;
the analysis part of notebook 06 is checked separately by `validate_project.py`.

**Fail closed on malformed programs.** `execute_program` returns `None` for an
invalid program, `normalize_program_strict` returns `""`, and `_day_phep` returns
an empty list. A malformed gold label should not terminate an entire run.

**Use executable evidence at inference time.** Voting, execution-error repair
and the second-pass gate consult the executor rather than gold answers.

**Store enough information for CPU analysis.** K-sample configurations retain
`cac_program` and `cac_gia_tri`, enabling sample-count curves, alternative voting
rules and candidate selection without regenerating the original solutions.

## Quick example

Run from the repository root after installing `requirements.txt`:

```python
from vinumqa import data, dsl, pipeline
from vinumqa.prompts import PromptKit

splits = data.load_all("data")
prompt_kit = PromptKit()
sample = splits["test"][0]  # Gold program: add(30, 1) → 31.0

value = dsl.execute_program(sample["qa"]["program"], sample["table"])
assert dsl.check_ea(value, sample["qa"]["exe_ans"])
assert dsl.check_pa("add(1, 30)", sample["qa"]["program"]) == (True, True)
assert dsl.check_pa("subtract(30, 1)", sample["qa"]["program"]) == (False, False)
```

Exercise the pipeline with a fake generator:

```python
def generate(prompts, sp=None, desc=None, batch_size=None):
    return ["```plaintext\nprogram: add(1, 2)\nanswer: 3\n```"] * len(prompts)

rows = pipeline.run_pipeline(splits["test"][:5], prompt_kit, generate)
pipeline.print_summary(pipeline.summarize(rows, "example"))
```

## Validation

```bash
python -m pytest tests/ -q
python tools/validate_project.py --full
```
