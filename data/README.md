# ViNumQA data

**English** · [Tiếng Việt](README.vi.md)

These JSON files are the original inputs used for the stored experiment results.

| File | Samples | Use in this project |
| --- | ---: | --- |
| [`train.json`](train.json) | 2,993 | SFT data, ACE playbook learning and example retrieval |
| [`valid.json`](valid.json) | 584 | Label audit and a 240-sample ACE development subset |
| [`test.json`](test.json) | 497 | Evaluation and paired configuration comparisons |

Notebook 05 samples its 240-example development set from `valid.json`. Validation
data participate in playbook selection and cannot be pooled with test data as a
larger independent evaluation set.

## Record schema

Each file contains a JSON array. This abbreviated example keeps the Vietnamese
question and context used by the task:

```json
{
  "id": "sample_id",
  "pre_text": ["Văn bản trước bảng"],
  "table": [["Chỉ tiêu", "Năm A", "Năm B"], ["Doanh thu", "120", "100"]],
  "post_text": ["Văn bản sau bảng"],
  "qa": {
    "question": "Doanh thu tăng bao nhiêu?",
    "program": "subtract(120, 100)",
    "exe_ans": "20.0"
  }
}
```

`exe_ans` can be a numeric string. Table cells and surrounding text retain their
original representation. `vinumqa.data.source_of` infers a source group from
`id`; this is a code convention rather than an independently annotated field.

## Label quality and evaluation scope

`is_noisy_gold` excludes 100 training examples that multiply by 100 to express
percentages and five examples with non-executable programs from SFT and the
example store. Original JSON labels are preserved for inspection.

Some statistics used to revise prompts were calculated across all three splits.
Independent generalization claims therefore require a new evaluation set unused
during design. See the [methodology](../docs/methodology.md).

ViNumQA was introduced in [VLSP 2025 challenge: Numerical Reasoning Question and
Answer](https://aclanthology.org/2025.vlsp-1.25/), combining Vietnamese translations
of FinQA with questions from domestic financial reports. This repository does
not contain a checksum manifest linking these JSON files to a specific official
release or its separate data terms. The software's MIT license does not establish
the dataset license. See the [provenance notes](../docs/references.md).
