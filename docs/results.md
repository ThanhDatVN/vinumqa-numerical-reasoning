# Results

**English** · [Tiếng Việt](results.vi.md)

Qwen3-8B · ViNumQA test, 497 examples · A100-40GB · `temperature = 0.1`
unless otherwise stated. See the [methodology](methodology.md).

EA, PA and error rates are percentages; differences are percentage points.
These results are exploratory: prompt design used label statistics from all
three splits, each configuration has one stored run, and p-values have no
multiple-comparison adjustment.

## 1. Main configurations

| Configuration | Description | EA | PA_strict | PA_loose | No program | No executed value | Minutes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_basic_prompt` | Basic prompt | 43.46 | 40.44 | 34.41 | 0.20 | 39.44 | 9.5 |
| `02_engineered_prompt` | Engineered prompt | 68.01 | 63.98 | 60.36 | 0.20 | 1.21 | 9.7 |
| `03_sft` | + SFT | 70.02 | 64.19 | 61.77 | 0.80 | 2.62 | 12.6 |
| `04_self_evaluation` | + Self-evaluation | 69.82 | 63.58 | 59.96 | 0.20 | 1.81 | 20.1 |
| `05_ace` | + ACE | 69.82 | 64.39 | 59.15 | 0.20 | 2.01 | 21.9 |
| `06_prompt_ace` | Prompt + ACE, without self-evaluation | 66.80 | 62.37 | 58.55 | 0.00 | 1.81 | 10.9 |
| `08_self_consistency` | K=5, temperature 0.7 and repair | 73.24 | 67.81 | 63.38 | 0.00 | 0.00 | 32.6 |
| `09_example_retrieval` | + BM25 example retrieval | 77.87 | 72.43 | 69.22 | 0.00 | 0.00 | 29.1 |
| **`10_candidate_selection`** | **+ Model-based selection** | **79.28** | **73.64** | **70.42** | 0.00 | 0.00 | 3.0 |

*No program* means the model produced no extractable program. *No executed value*
means `pred_value = None`, including missing programs; the columns overlap.
Prompt engineering reduces the latter rate from 39.44% to 1.21%. Sampling with
repair reduces both rates to zero in the stored run.

The configurations form separate branches. Use the
[parent-configuration table](../README.md#main-results) to identify comparison
baselines; “+” does not mean adding a method to the preceding row.

![Results by configuration](figures/en/01_experiment_tree.png)

### Controls and extended configuration

| Configuration | Description | EA | PA_strict |
| --- | --- | ---: | ---: |
| `04_self_evaluation_sampling` | Self-evaluation with the best sampling/retrieval settings | 76.46 | 71.63 |
| `05_ace_random_control` | Random bullets, engineered prompt | 67.61 | 62.78 |
| `05_basic_ace` | ACE with the basic prompt | 62.17 | 57.34 |
| `05_basic_ace_random_control` | Random bullets, basic prompt | 59.96 | 55.73 |

## 2. Paired method comparisons

McNemar comparisons use the same 497 examples. *Broken* counts examples correct
only in the baseline; *fixed* counts examples correct only in the variant.
The reference threshold is `1.96·√(broken+fixed)/497 × 100`.
✅ denotes nominal pairwise significance: exact McNemar p<0.05 and a bootstrap
confidence interval excluding zero.

| Change | Baseline | Δ EA | Broken | Fixed | Approx. threshold | Significant |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| Prompt engineering | `01_basic_prompt` | **+24.55** | 33 | 155 | 5.41 | ✅ |
| ACE on the basic prompt | `01_basic_prompt` | **+18.71** | 26 | 119 | 4.75 | ✅ |
| K=5 + higher temperature + repair | `02_engineered_prompt` | **+5.23** | 12 | 38 | 2.79 | ✅ |
| BM25 retrieval + example count 2 → 3 | `08_self_consistency` | **+4.63** | 19 | 42 | 3.08 | ✅ |
| Supervised fine-tuning | `02_engineered_prompt` | +2.01 | 39 | 49 | 3.70 | — |
| Self-evaluation | `02_engineered_prompt` | +1.81 | 24 | 33 | 2.98 | — |
| Model-based selection | `09_example_retrieval` | +1.41 | 10 | 17 | 2.05 | — |
| ACE added to self-evaluation | `04_self_evaluation` | 0.00 | 32 | 32 | 3.15 | — |
| ACE without self-evaluation | `02_engineered_prompt` | −1.21 | 36 | 30 | 3.20 | — |
| Self-evaluation on the best sampling settings | `09_example_retrieval` | −1.41 | 13 | 6 | 1.72 | — |
| **Overall: configuration 10 vs. 2** | `02_engineered_prompt` | **+11.27** | 18 | 74 | 3.78 | ✅ |

![EA differences by comparison pair](figures/en/02_method_effects.png)

## 3. ACE decomposition

Random controls draw bullets from **the same learned playbook**. They allow two
comparisons: adding randomly selected content, and replacing random selection
with retrieval. With the engineered prompt, both conditions retain
self-evaluation and use `04_self_evaluation` as the no-playbook baseline.

| Component | Comparison | Basic prompt | Engineered prompt |
| --- | --- | ---: | ---: |
| Add randomly selected playbook content | No playbook → random bullets | **+16.50** ✅ | −2.21 |
| Retrieval | Random bullets → retrieved bullets | +2.21 | +2.21 |
| Total | | **+18.71** ✅ | 0.00 |

Neither −2.21 nor +2.21 on the engineered prompt is statistically significant.
The +1.81 between `02_engineered_prompt` and `05_ace` also includes self-evaluation,
so it is not an isolated ACE effect. Differences between these single runs can
also include generation variation.

![Playbook content, retrieval and development learning curves](figures/en/04_context_engineering.png)

Development learning curves use 240 examples and the composite score
`0.6·EA + 0.4·PA`, measured every five rounds:

| Setting | Empty playbook | Round 5 | Round 10 | Round 15 | Round 19 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Basic prompt, 16 bullets | 0.4583 | 0.5383 | 0.5617 | 0.5692 | **0.6083** |
| Engineered prompt, 12 bullets | 0.6717 | 0.6442 | 0.6900 | 0.6667 | 0.6892 |

The basic-prompt score increases at every recorded checkpoint; the engineered
prompt fluctuates around its starting level. Learned strategies include using
`subtract(new, old), divide(#0, old)` for change rates and `table_max` or
`table_min` with the row label for extrema. The engineered prompt already
provides this type of guidance explicitly.

## 4. Combination matrix

Self-evaluation × ACE, with the base generation settings held fixed:

| Cell | Self-evaluation | ACE | EA | PA_strict |
| --- | :---: | :---: | ---: | ---: |
| E | · | · | 68.01 | 63.98 |
| E+A | · | ✓ | 66.80 | 62.37 |
| E+S | ✓ | · | 69.82 | 63.58 |
| E+S+A | ✓ | ✓ | 69.82 | 64.39 |

Main effects average two paired differences, with bootstrap confidence intervals:

| Factor | Δ EA | 95% CI | CI excludes zero |
| --- | ---: | --- | :---: |
| Self-evaluation | +2.41 | [+0.30, +4.63] | ✅ |
| ACE | −0.60 | [−3.02, +1.71] | — |

The self-evaluation × ACE interaction is +1.21 EA points, CI [−3.02, +5.23].
This sample does not provide sufficient evidence of an interaction.

## 5. Self-consistency

Recompute the K curve on CPU from configuration 9's five stored candidates:

| K | 1 | 2 | 3 | 4 | 5 | Best-of-5 ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EA | 74.65 | 75.25 | 75.86 | **77.26** | 77.26 | 85.31 |
| PA_strict | 69.42 | 70.02 | 70.82 | **72.03** | 71.83 | 80.08 |

EA is equal at K=4 and K=5 within the measured range. There are no K>5 results
supporting a broader saturation claim. Pure voting at K=5 achieves 77.26%; the
final configuration after repair achieves 77.87%. Their gaps to the best-of-5
ceiling are 8.05 and 7.44 points, respectively. This ceiling uses gold labels
after the run and is not a deployable selection method.

![Voting before repair across K=1…5](figures/en/03_sample_count.png)

| Comparison | Δ EA | Nominal significance |
| --- | ---: | :---: |
| Voting K=1 → K=5, fixed examples | +3.62 | ✅ |
| Voting K=1 → K=5, retrieved examples | +2.62 | ✅ |
| Retrieved examples at K=1 | +5.03 | ✅ |
| Retrieved examples at K=5 | +4.02 | ✅ |

The two mechanisms partly overlap: retrieval gains +5.03 at K=1 but +4.02 at
K=5, consistent with correcting some of the same examples.

## 6. Model-based candidate selection

Distinct executed values among configuration 9's five candidates:

| Values | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Questions | 3 | 379 | 88 | 23 | 4 |

The 382 cases with fewer than two valid values retain their previous answer.
Selection therefore acts on **115 questions**:

| Method | Correct | Accuracy |
| --- | ---: | ---: |
| Voting by executed value | 48/115 | 41.7% |
| **Model-based selection** | **55/115** | **47.8%** |
| Ceiling: a correct candidate exists | 88/115 | 76.5% |

The selector closes about 18% of this group's gap to the ceiling. The overall
+1.41 EA-point gain has McNemar p≈0.248 and a 95% CI of [−0.60, +3.42] points,
so it is not statistically significant. Choices are readable on 110 of 115
questions; the remaining five fall back to voting. Answers change on 43 questions.

All 40 cases where voting is wrong despite an available correct candidate have
a minority correct answer: 23 with one correct candidate and 17 with two.
This describes the failures of the current voting rule; it does not establish
that every possible tie-breaking rule must fail.

![Candidate counts and selector accuracy](figures/en/06_candidate_selection.png)

### Alternative voting rules

These use the same stored candidates and require no additional inference:

| Rule | EA | PA_strict |
| --- | ---: | ---: |
| **Value voting; most common program within the winning value (current)** | **77.26** | 71.83 |
| Vote by program structure | 76.86 | 71.63 |
| Value voting; first program within the winning value | 77.26 | 71.83 |
| Value voting; shortest program within the winning value | 77.26 | **72.84** |

Value-count ties use the earliest candidate. The current rule then chooses the
most common normalized program within the winning value, breaking remaining
ties by first appearance. The shortest-program variant chooses the shortest
program within that value. None of these alternatives improves EA over the
current rule; its K=5 PA_strict is 71.83%, matching the sample-count table above.

## 7. Error distribution

Examples assigned to the structural category *correct operations, wrong values*:

| Configuration | 02 | 03 | 04 | 05 | 08 | 09 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Category count | 67 | 52 | 61 | 65 | 58 | 60 | 56 |
| All EA errors | 159 | 149 | 150 | 150 | 133 | 110 | 103 |
| Share of EA errors | 42% | 35% | 41% | 43% | 44% | 55% | 54% |

![Structural program-error categories](figures/en/05_error_analysis.png)

This category decreases from 67 to 56 examples while total EA errors decrease
from 159 to 103, increasing its relative share. Program structure is an indicator
of value-selection errors, not proof that every case arises from table reading.
There is insufficient manual annotation to establish causes or a significant
reduction in this category.

For example, a question about expected net-profit growth in 2020 versus 2019
has the same operation sequence but different selected values:

```text
prediction: subtract(30854, 19296), divide(#0, 19296)
gold:       subtract(19296, 18511), divide(#0, 18511)
```

## 8. Cost

| Configuration | GPU minutes | Δ EA vs. parent | EA points/minute |
| --- | ---: | ---: | ---: |
| `02_engineered_prompt` | 9.7 | +24.55 | 2.53 |
| `08_self_consistency` | 32.6 | +5.23 | 0.16 |
| `09_example_retrieval` | 29.1 | +4.63 | 0.16 |
| `10_candidate_selection` | 3.0 | +1.41 | 0.47 |

Prompt engineering yields the largest gain per recorded inference minute among
these comparisons. Selection is inexpensive because it generates 115 choices
over existing candidates rather than generating new solutions.

These are recorded inference timings, not comparable incremental end-to-end
costs for every method. The selector's full cost also includes generating its
input candidates. SFT training, playbook learning and API fees are excluded.
The original workflow, including controls and SFT, used approximately 15 GPU hours.

## 9. Result artifacts

Each configuration writes `<stage>.jsonl` with predictions and
`<stage>_meta.json` with aggregate metrics, generation settings and environment
provenance. K-sample records retain all five candidates.

Notebook 09 exports timestamped `metrics_*.csv`, `statistical_tests_*.csv` and
`report_*.png`. Published [`results/metrics.csv`](../results/metrics.csv) contains
nine main configurations; four control/extended configurations remain available
in `results/stages/` and the relevant analyses.
[`results/statistical_tests.csv`](../results/statistical_tests.csv) contains
38 test rows covering EA and PA. Rebuild the report with:

```bash
python tools/rebuild_report.py --output outputs/report
```

The old 32-row CSV is retained in [`results/archive/`](../results/archive/).
Three adjacent comparisons in that report did not follow the experimental
branches. Current reports use the correct parents and additional controls;
original predictions and per-configuration EA/PA are preserved.

Stored candidates support K curves, alternative voting rules and configuration
10 without regenerating the original five solutions. The retrospective
analyses in sections 5 and 6 use those stored outputs on CPU.
