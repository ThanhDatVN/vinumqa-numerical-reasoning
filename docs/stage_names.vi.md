# Tên cấu hình thí nghiệm

[English](stage_names.md) · **Tiếng Việt**

Mã cấu hình và tên file kết quả được chuẩn hóa sang tiếng Anh. Tiền tố số giữ thứ
tự của thí nghiệm gốc; số notebook thể hiện thứ tự đọc. Một notebook có thể tạo
nhiều cấu hình.

| Tên cũ | Tên hiện tại |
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

Mỗi cấu hình gồm `<tên_hiện_tại>.jsonl` và `<tên_hiện_tại>_meta.json` trong
`results/stages/`. Nội dung 13 file JSONL không đổi sau khi đổi tên. Các tham chiếu
tên cấu hình trong metadata và báo cáo tổng hợp dùng tên mới. Bộ nạp vẫn đọc tên
cũ trên Drive khi chưa có file tên mới; kết quả chạy mới luôn ghi theo tên chuẩn.

[`results/stage_names.json`](../results/stage_names.json) lưu phiên bản trước đổi
tên, bảng đối chiếu và mã băm dự đoán. `vinumqa/stages.py` định nghĩa các tên mà bộ
nạp hỗ trợ. Báo cáo trong `archive/` giữ nguyên tên lịch sử để truy nguyên.

Các file ACE tuân theo cùng quy ước:

| Tên file trước đây | Tên file hiện tại |
| --- | --- |
| `playbook_ace_base.txt` | `playbook_ace_engineered.txt` |
| `playbook_ace_basic_base.txt` | `playbook_ace_basic.txt` |
| `progress_ace_base.json` | `progress_ace_engineered.json` |
| `progress_ace_basic_base.json` | `progress_ace_basic.json` |

Notebook 05 và 06 vẫn đọc các tên cũ này trên Drive. Tag checkpoint được chuẩn hóa
trước khi so sánh; vẫn kiểm tra cấu hình trước khi nối tiếp. Playbook và checkpoint
mới ghi theo tên chuẩn, được ưu tiên khi cả hai tên cùng tồn tại. Checkpoint không
được đưa vào Git.

Chạy `python tools/audit_repository.py` để kiểm tra mã băm, tên trong metadata,
chỉ số, mốc so sánh và liên kết tài liệu.
