# Kết quả thực nghiệm đã lưu

[English](README.md) · **Tiếng Việt**

Thư mục này chứa kết quả gốc để kiểm tra số liệu trên CPU. Dữ liệu từng mẫu và metadata
được giữ nguyên. Báo cáo tổng hợp hiện tại được dựng lại trên CPU với đúng cây so sánh;
báo cáo cũ được giữ nguyên trong `archive/`.

## Các nhóm file

| File | Nội dung |
| --- | --- |
| [`stages/`](stages/) | 13 cặp `<stage>.jsonl` và `<stage>_meta.json`, mỗi cấu hình 497 mẫu |
| [`metrics.csv`](metrics.csv) | Chỉ số tổng hợp của 9 cấu hình chính; đối chứng xem `stages/` |
| [`statistical_tests.csv`](statistical_tests.csv) | 38 dòng kiểm định ghép cặp, gồm EA và PA |
| [`report.png`](report.png) | Ảnh báo cáo dựng lại từ notebook 09 |
| [`report_metadata.json`](report_metadata.json) | Phiên bản môi trường, hash mã nguồn và đầu vào của báo cáo |
| [`archive/`](archive/) | Ba báo cáo gốc ngày 22/09/2026, không dùng làm cây so sánh hiện tại |
| [`playbook_ace_engineered.txt`](playbook_ace_engineered.txt) | Playbook học trên prompt có hướng dẫn |
| [`playbook_ace_basic.txt`](playbook_ace_basic.txt) | Playbook học trên prompt cơ bản |
| [`commit_map.json`](commit_map.json) | Đối chiếu mã commit gốc trong metadata với lịch sử Git hiện tại |
| [`stage_names.json`](stage_names.json) | Tên cấu hình cũ–mới và mã băm các file dự đoán |

Mã `stage`, ví dụ `09_example_retrieval`, xác định cấu hình thí nghiệm, khác số thứ tự
notebook. Xem [bảng notebook → cấu hình](../notebooks/README.vi.md) và
[bảng tên cũ–mới](../docs/stage_names.vi.md). Bộ nạp vẫn đọc được file trên Drive dùng tên cũ.

## Định dạng dữ liệu

Mỗi dòng JSONL là một mẫu. Những trường chính:

| Trường | Ý nghĩa |
| --- | --- |
| `id`, `question` | Định danh và câu hỏi |
| `gold_program`, `gold_answer` | Chương trình và đáp án vàng |
| `program_step1`, `program_step2`, `final_program` | Các bước sinh và chương trình cuối |
| `pred_value` | Kết quả thực thi |
| `ea`, `pa_strict`, `pa_loose` | Cờ đúng/sai theo từng thước đo |
| `outcome` | Nhóm kết quả do bộ chấm gán |
| `cac_program`, `cac_gia_tri` | Danh sách ứng viên và giá trị, chỉ có ở cấu hình K mẫu |
| `cac_ea`, `cac_pa` | Cờ chấm từng ứng viên để phân tích hậu nghiệm, không dùng để chọn lúc suy luận |

File metadata ghi chỉ số tổng hợp, cấu hình, môi trường, phần cứng và mã commit lúc
chạy. Mã commit cũ được giữ trong metadata; `commit_map.json` dẫn tới commit có
**cùng cây mã nguồn** sau khi bảo trì thông tin commit. Bản đồ đầy đủ và Git bundle
trước đợt bảo trì được giữ ngoài repository trên máy làm việc.

## Dựng lại hình

Từ thư mục gốc, sau khi cài `requirements.txt`:

```bash
python tools/generate_figures.py --source results/stages --output outputs/figures
python tools/rebuild_report.py --source results/stages --output outputs/report
```

Đối chiếu với [kết quả chi tiết](../docs/results.vi.md). Ảnh có thể khác byte khi thay
phiên bản Matplotlib hoặc phông chữ; các tệp kết quả gốc vẫn là nguồn đối chiếu số liệu.
`rebuild_report.py` thực thi các ô CPU của notebook 09 trên bản sao tạm của đầu vào.
Các báo cáo công bố dùng tên ổn định; notebook chạy trực tiếp vẫn dùng tên có timestamp.
Xem [ghi chú lưu trữ](archive/README.vi.md) về những cặp so sánh đã được sửa.

Adapter, checkpoint, dữ liệu SFT và log thô dung lượng lớn không được đưa vào Git.
Lần chạy mới ghi vào `runs/` ở máy hoặc thư mục Drive; không ghi đè các kết quả này.
