# Configuration names

**English** · [Tiếng Việt](stage_names.vi.md)

Configuration IDs and result filenames now use descriptive English names. Numeric
prefixes retain the experiment's original numbering; notebook numbers describe
reading order. A notebook can produce multiple configurations.

| Previous ID | Current ID |
| --- | --- |
| `01_basic` | `01_basic_prompt` |
| `02_prompt_eng` | `02_engineered_prompt` |
| `03_sft` | `03_sft` |
| `04_selfeval_base` | `04_self_evaluation` |
| `04_selfeval_base_moi` | `04_self_evaluation_sampling` |
| `05_ace_base` | `05_ace` |
| `05_ace_random_base` | `05_ace_random_control` |
| `05c_ace_basic_base` | `05_basic_ace` |
| `05c_ace_basic_random_base` | `05_basic_ace_random_control` |
| `06_comb_E_A` | `06_prompt_ace` |
| `08_tu_nhat_quan` | `08_self_consistency` |
| `09_vidu_dong` | `09_example_retrieval` |
| `10_bo_chon` | `10_candidate_selection` |

Each configuration has `<current_id>.jsonl` and `<current_id>_meta.json` in
`results/stages/`. The 13 JSONL files were renamed without changing their bytes.
Metadata stage references and aggregate reports use current IDs. Existing output
folders on Drive remain readable through legacy-name fallback; new results are
written using current IDs.

[`results/stage_names.json`](../results/stage_names.json) records the previous
revision, aliases and prediction hashes. `vinumqa/stages.py` defines loader aliases.
Archived reports retain their original IDs as historical records.

ACE artifacts follow the same convention:

| Previous filename | Current filename |
| --- | --- |
| `playbook_ace_base.txt` | `playbook_ace_engineered.txt` |
| `playbook_ace_basic_base.txt` | `playbook_ace_basic.txt` |
| `progress_ace_base.json` | `progress_ace_engineered.json` |
| `progress_ace_basic_base.json` | `progress_ace_basic.json` |

Notebooks 05 and 06 can read these previous names on Drive. Checkpoint tags are
normalized before comparison; configuration checks still apply before resuming.
New playbooks and checkpoints use current names, with current files preferred
when both versions exist. Checkpoints remain outside Git.

Run `python tools/audit_repository.py` to check these hashes, metadata IDs,
reported metrics, comparison parents and documentation links.
