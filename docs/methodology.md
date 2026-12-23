# Experimental methodology

**English** · [Tiếng Việt](methodology.vi.md)

This document describes how each method is implemented and evaluated. Numerical
results are reported in [Results](results.md).

## 1. Experimental principles

**Assign an explicit comparison parent to each configuration.** Other conditions
are held fixed where possible. The sampling configuration changes K, temperature
and repair together; the retrieval configuration changes both example selection
and example count. Their differences measure the combined changes rather than
the isolated contribution of each component.

**Evaluate the same 497 test questions in the same order.** Comparisons are
paired, allowing McNemar tests on per-example correctness.

**The experiment structure branches.** Self-evaluation and sampling build on the
engineered prompt rather than on SFT:

```text
01_basic_prompt
  └─ 02_engineered_prompt
       ├─ 03_sft
       ├─ 04_self_evaluation ─ 05_ace
       ├─ 06_prompt_ace
       └─ 08_self_consistency ─ 09_example_retrieval ─ 10_candidate_selection
```

The base generation settings are `temperature = 0.1`, `max_tokens = 4096`,
`max_seq_length = 17000` and a fixed seed. The sampling branch intentionally
changes the number of solutions and temperature; these settings are recorded
in its metadata.

Stored configurations use A100-40GB with `max_num_seqs = 48`. Notebook 09 compares
available metadata and reports differences in hardware, token limits and
thinking mode, as well as missing declarations.

## 2. Nested prompts

The three prompt levels are nested: each level inserts text into the previous
one, preserving shared text character for character.

| Level | Added content | Used by |
| --- | --- | --- |
| `basic` | Operation list and output-format requirements | `01_basic_prompt`, `05_basic_ace` |
| `no_fewshot` | Keyword-to-operation guidance | Intermediate construction |
| `engineered` | Two fixed examples | Configuration 2 and its descendants |

Check 3 in `tools/validate_project.py` verifies that each transition consists
only of an insertion.

Three corrections in the engineered prompt were informed by gold-label
statistics over **all 4,074 train, validation and test examples**, as documented
in `vinumqa/prompts.py`:

- All 618 inspected `table_*` arguments match row labels.
- 2,053 references point to the immediately preceding operation; 109 point
  further back.
- For the inspected decrease-rate questions, 61 of 74 labels subtract the old
  value from the new value.

This limits evaluation independence: test-label statistics informed prompt
design. Results are exploratory. Independent generalization claims require a
new evaluation set unused during prompt design or configuration selection.

## 3. Methods

### 3.1 Supervised fine-tuning: configuration 3

Rejection sampling runs the base model on 2,000 training examples and retains
solutions correct under PA or EA. The model's own solutions become training
targets. LoRA uses rank 16, alpha 32, effective batch size 16 and three epochs.
Filtering noisy gold labels and overly long records leaves 1,251 examples.

Targets retain the **`<think>…</think>` reasoning block**. An earlier implementation
removed it, causing the Qwen3 chat template to construct an empty
`<think></think>` assistant prefix. That diagnostic run produced two-character
thinking blocks on all 497 test examples, reduced inference time from 10.1 to
1.4 minutes and lost 11.27 EA points. Preserving reasoning recovered 11.07 points.

### 3.2 Self-evaluation: configuration 4

Each question receives two generation passes. The second prompt includes the
first solution and its **actual executed value**, then asks the model to review
the solution.

A gated variant accepts the second program only if it executes successfully or
the first program also failed. Stored JSONL records allow this gate to be
evaluated on CPU.

Alongside comparison with configuration 2, the report compares first-pass and
final solutions from the same run. This avoids introducing a separate
first-pass decoding run into that comparison.

### 3.3 Agentic Context Engineering: engineered and basic prompts

ACE learns a playbook through three roles on training data:

1. **Generator:** run the model on a batch of 32 examples.
2. **Reflector:** use `gpt-4o-mini` to inspect errors and propose strategies.
3. **Curator:** apply quality gates before inserting strategies into the playbook.

Quality gates reject semantic duplicates at similarity 0.98, structural
duplicates, strategies with no operation and strategies that fail to repair
the example that motivated them. The playbook holds at most 30 bullets and
three bullets per error cluster.

At inference time, retrieval selects up to seven bullets: three from Tier 1
(previously useful strategies) and four from Tier 2.

Playbook snapshots are selected using `0.6·EA + 0.4·PA` on 240 development
examples from **`valid.json`**, evaluated every five rounds. Validation data have
therefore participated in selection and should not be pooled with test data as
a larger independent benchmark.

`RandomRetriever` draws bullets **from the same learned playbook**:

| Comparison | What changes |
| --- | --- |
| No playbook → random bullets | Add playbook content with random selection |
| Random bullets → retrieved bullets | Change bullet selection within the same playbook |

Each control has one run, so generation variation remains part of the measured
differences. With the engineered prompt, the no-playbook baseline is
`04_self_evaluation`, preserving self-evaluation in both conditions.

The control requires more than seven available bullets. Both stored playbooks
meet this condition, with 12 and 16 bullets. The notebook warns otherwise.

`05_basic_ace` repeats playbook learning with the basic prompt. It examines
whether ACE can recover knowledge already supplied explicitly by the engineered
prompt's keyword guidance.

### 3.4 Self-consistency: configuration 8

Generate five solutions at `temperature = 0.7`, execute them and vote by
**executed value**. Different program strings producing the same value count
toward the same answer.

A higher temperature encourages distinct candidates. The report also compares
K=1 across temperatures to help separate this change from voting.
All candidates are retained in `cac_program` and `cac_gia_tri`, allowing
sample-count curves and alternative voting rules to be recomputed on CPU.

**Execution-error repair:** after choosing a solution, regenerate a rejected
program once with the executor's error message. Only failing examples take
this additional pass.

### 3.5 BM25 example retrieval: configuration 9

Replace two fixed examples with three BM25-retrieved training examples. The
deterministic example store retains 2,888 of 2,993 training records after noisy
gold-label filtering and requires no external embedding service. For `table_*`
examples, only the row label is included to reduce token use.

This comparison also changes the example count from two to three. There is no
equal-count control isolating retrieval from example count.

### 3.6 Model-based candidate selection: configuration 10

Group the five stored solutions into distinct candidates by executed value.
A new prompt presents their programs and computed values; the model selects one.

- **Run only when at least two valid values exist.** Of 497 examples, 379 have
  one value and three have none, leaving 115 selection prompts.
- **Hide vote counts.** Candidates are ordered by first appearance, avoiding
  reuse of the majority signal that the selection method is intended to improve.
- **Fall back safely.** Unreadable or out-of-range choices, and cases with fewer
  than two candidates, retain the previous answer.

The original five solutions are read from configuration 9 rather than generated
again. Gold labels are used for evaluation, not inference-time selection.

## 4. Combination matrix: configuration 6

A 2×2 matrix measures main effects and interactions of self-evaluation × ACE,
using one solution, temperature 0.1 and fixed examples throughout.

| Cell | Self-evaluation | ACE | Configuration |
| --- | :---: | :---: | --- |
| E | · | · | `02_engineered_prompt` |
| E+A | · | ✓ | `06_prompt_ace` |
| E+S | ✓ | · | `04_self_evaluation` |
| E+S+A | ✓ | ✓ | `05_ace` |

Each main effect averages the two pairs differing only in that factor, with
paired bootstrap confidence intervals. E+A reuses a playbook learned with
self-evaluation; separate playbooks were not learned for each matrix cell.

A separate extended run evaluates the selected matrix configuration with K=5,
temperature 0.7, retrieved examples and repair. Distinct output IDs prevent
these results from overwriting the fixed-generation matrix.

## 5. Statistical analysis

**Paired McNemar tests** compare correctness on the same questions. Report `b`
(only the baseline is correct) and `c` (only the variant is correct) alongside
the aggregate difference.

The **approximate 95% threshold**, `1.96·√(b+c)/n`, illustrates the scale of paired
variation; it does not replace the exact McNemar p-value. Multiply by 100 for
percentage points.

**Paired bootstrap confidence intervals** resample question indices jointly.
A pair is described as significant only when p < 0.05 **and** its confidence
interval excludes zero.

The 38 reported test rows, covering EA and PA, have no multiple-comparison
adjustment. Significance is nominal for each pair and does not control error
over the full family of comparisons. Resampling questions also does not measure
variation across seeds or repeated model runs.

## 6. Gold-label quality

The following label groups are excluded from SFT and the example store:

| Group | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| `multiply(#n, 100)` for percentages | 100 | 1 | 0 |
| Non-executable programs | 5 | 0 | 0 |

Five training labels end with truncated syntax such as
`subtract(a, b), divide(#0, b`. Adding a closing parenthesis does not repair the
label: the resulting value disagrees with `exe_ans`.

## 7. Validation

`python tools/validate_project.py --full` runs nine groups:

| Check | Scope |
| ---: | --- |
| 1 | Valid notebooks, compilable cells, no committed outputs or Colab widget state |
| 2 | Shared configuration ladder, token limits and context budgets |
| 3 | Prompt levels differ only by insertion |
| 4 | Unused public declarations and imports |
| 5 | Notebook names used without any definition |
| 6 | Execute notebook 09 with synthetic stored configurations |
| 7 | Execute notebook 06's analysis using its own matrix declaration |
| 8 | Exercise seven notebooks with a fake model, excluding real GPU/API operations |
| 9 | Documentation links, notebook order, labels, EA/PA, comparison parents and stored tests |

The fake-model check skips installation, package checks, model loading, training
and real API calls. It injects a model, tokenizer and generator that returns the
queried example's gold program. This checks control flow and scoring on real
data, not model quality or GPU compatibility.

Synthetic data and validation reports use temporary directories rather than
the user's experiment output folders.
