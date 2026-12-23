# Original reports: September 22, 2026

**English** · [Tiếng Việt](README.vi.md)

These artifacts preserve the original report contents:

- [`metrics_20260922_1922.csv`](metrics_20260922_1922.csv): nine main configurations.
- [`statistical_tests_20260922_1922.csv`](statistical_tests_20260922_1922.csv): 32 paired-test rows.
- [`report_20260922_1922.png`](report_20260922_1922.png): original report image.

The old tests use adjacent pairs `03_sft → 04_selfeval_base`,
`05_ace_base → 06_comb_E_A` and `06_comb_E_A → 08_tu_nhat_quan`.
These compare genuine predictions, but their differences do not isolate the
addition of the method being discussed.

The current [`../statistical_tests.csv`](../statistical_tests.csv) uses the correct
parents, adds controls and includes candidate selection
`09_vidu_dong → 10_bo_chon`. It contains 38 test rows, all calculated from the same
13 original prediction configurations in [`../stages/`](../stages/), without new
model inference.

Per-configuration EA and PA are unchanged. The revised report corrects comparison
pairs, adds comparisons and clarifies statistical interpretation.
