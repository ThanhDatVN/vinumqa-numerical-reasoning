# Tái lập và phát triển

[English](reproduction.md) · **Tiếng Việt**

[Tổng quan](../README.vi.md) · [Notebook](../notebooks/README.vi.md) · [Kết quả đã lưu](../results/README.vi.md)

## 1. Chọn mức tái lập

| Mục tiêu | Dữ liệu đầu vào | Tài nguyên |
| --- | --- | --- |
| Kiểm tra mã nguồn | Mã nguồn và `data/` | CPU |
| Dựng hình, tính lại báo cáo | `results/stages/` | CPU |
| Sinh lại dự đoán | Dữ liệu và mô hình Qwen3-8B | GPU |
| Chạy lại toàn bộ SFT và ACE | Train, mô hình, API Reflector | GPU + API |

Kiểm tra logic bằng mô hình giả không chứng minh chất lượng mô hình hay tính tương
thích CUDA. Chạy lại GPU cũng không bảo đảm dự đoán khớp từng token với lần chạy gốc.

## 2. Môi trường CPU

Dùng Python 3.11 trở lên. Từ thư mục gốc:

```bash
python -m venv .venv
```

| Shell | Kích hoạt môi trường |
| --- | --- |
| PowerShell | `.venv\Scripts\Activate.ps1` |
| Bash/zsh | `source .venv/bin/activate` |

Trên PowerShell, chạy thêm `$env:PYTHONUTF8 = "1"` trước các lệnh dưới đây để đầu ra
tiếng Việt dùng UTF-8.

Nếu không kích hoạt môi trường, gọi trực tiếp `.venv\Scripts\python.exe` trên Windows
hoặc `.venv/bin/python` trên Linux/macOS thay cho `python`.

```bash
python -m pip install -r requirements.txt
python -m pytest tests/ -q -W error
python tools/validate_project.py --full
python tools/check_notebook_names.py
python tools/generate_figures.py --output outputs/figures
python tools/rebuild_report.py --output outputs/report
```

`requirements.txt` phục vụ kiểm tra và phân tích CPU. Các thư viện GPU được cài riêng
theo phiên bản trong từng notebook; không cài chồng môi trường GPU vào `.venv` này.

## 3. Đọc kết quả đã lưu trên máy

Dựng sáu hình bằng `generate_figures.py` như trên; dùng `--language vi` cho nhãn tiếng
Việt (mặc định) hoặc `--language en` cho tiếng Anh. Hình tiếng Anh nằm trong
`docs/figures/en/`, hình tiếng Việt nằm trong `docs/figures/`.
`rebuild_report.py` tự thực thi
các ô CPU của notebook 09 trên bản sao tạm, rồi xuất `metrics.csv`,
`statistical_tests.csv`, `report.png` và `report_metadata.json` vào thư mục đầu ra.
Không cần cài Jupyter để dùng công cụ này.

Để mở và chạy trực tiếp notebook
[`09_final_report`](../notebooks/09_final_report.ipynb) với kết quả có sẵn, sao chép
`results/stages/` sang `runs/stages/` rồi mở notebook từ thư mục gốc. Notebook mặc định
dùng `runs/` khi phát hiện đang chạy trong bản sao local của repository.

Cũng có thể đặt biến môi trường `VINUMQA_OUTPUT_DIR` trỏ tới một thư mục chứa
`stages/` trước khi chạy ô cấu hình. Đây vừa là nơi đọc các cấu hình vừa là nơi ghi
báo cáo mới, nên dùng bản sao làm việc thay vì thư mục kết quả gốc.
`VINUMQA_CONFIG_PATH` cho phép chỉ định file ghi nhớ cấu hình riêng.

Một số bảng đối chiếu lịch sử cần các CSV tham chiếu ngoài cây hiện tại. Khi không có
những file này, notebook bỏ qua phần chấm lại dự đoán tham chiếu;
13 cấu hình hiện tại không phụ thuộc vào chúng.

## 4. Chạy thực nghiệm trên Colab

1. Mở [notebook 00](../notebooks/00_data_audit.ipynb), kiểm tra dữ liệu trên CPU.
2. Chọn notebook trong [bảng lộ trình](../notebooks/README.vi.md), mở bằng liên kết Colab.
3. Với notebook 01–08, chọn GPU. Kết quả gốc dùng **A100-40GB**; GPU khác có thể cần
   cấu hình lô khác và không được mặc nhiên coi là phép lặp cùng điều kiện.
4. Chạy các ô cài đặt và tự kiểm gói trước khi nạp mô hình. Kết quả mặc định ghi xuống
   `/content/drive/MyDrive/vinumqa_runs` để giữ qua các lần đổi runtime.
5. Làm theo cổng kiểm và hướng dẫn restart trong notebook. Riêng notebook 03 gồm ba
   pha với vòng đời mô hình khác nhau; không dùng “Run all” xuyên qua các lần restart.
6. Với notebook 05, thêm `OPENAI_API_KEY` vào Colab Secrets cho Reflector; notebook
   có thể gọi API tính phí. Trường backend/model trong metadata cho biết cấu hình đã dùng.
7. Sau khi đủ các nhánh, chạy notebook 09 trên CPU để xuất báo cáo.

Notebook 06 tái sử dụng playbook từ 05. Notebook 08 tái sử dụng năm ứng viên của
`09_example_retrieval` do notebook 07 tạo ra. Thiếu kết quả đầu vào thì cần chạy nhánh tương ứng.

## 5. Hồ sơ môi trường của lần chạy gốc

Ví dụ từ [`09_example_retrieval_meta.json`](../results/stages/09_example_retrieval_meta.json):

| Thành phần | Phiên bản/giá trị đã lưu |
| --- | --- |
| Python | 3.13.15 |
| GPU | NVIDIA A100-SXM4-40GB |
| PyTorch | 2.11.0+cu128 |
| Transformers | 4.57.6 |
| vLLM | 0.23.0 |
| Unsloth | 2026.9.4 |
| TRL / PEFT | 0.24.0 / 0.20.0 |
| Sentence Transformers | 5.7.0 |
| `max_tokens` / `max_seq_length` | 4096 / 17000 |

Đây là hồ sơ của kết quả đã lưu, không phải khẳng định tương thích với mọi image
Colab mới. Mỗi file metadata là nguồn đối chiếu cho chính cấu hình đó.
Thời gian GPU toàn lộ trình khoảng 15 giờ là ước lượng ghi nhận của dự án, không phải
cam kết thời gian chạy lại.

## 6. Quy ước khi thay đổi dự án

- Tên file Python, tài liệu và hình dùng tiếng Anh `snake_case`; `README.md`,
  `LICENSE`, `CITATION.cff` giữ tên theo quy ước của GitHub.
- Mỗi trang tài liệu có bản tiếng Anh (`*.md`) và tiếng Việt (`*.vi.md`), có liên kết
  chuyển ngôn ngữ và trỏ tới các trang liên quan cùng ngôn ngữ.
- Mã cấu hình hiện tại dùng tiếng Anh; tên lịch sử được đối chiếu trong
  [bảng đổi tên](stage_names.vi.md) và được hỗ trợ khi đọc kết quả cũ.
- Tách logic dùng chung vào `vinumqa/`; notebook điều phối thí nghiệm và ghi cấu hình.
- Giữ nguyên prompt tham chiếu trong `_prompt_text.py`; thử prompt mới bằng cấu hình
  hoặc hằng số mới và ghi rõ dữ liệu đã dùng để thiết kế.
- Đặt kết quả mới trong thư mục chạy riêng. Không sửa dữ liệu hay metadata cũ để làm
  khớp một kết luận mới.
- Trước commit, chạy các lệnh kiểm tra ở mục 2 và xóa output notebook.

## 7. Các công cụ kiểm tra

| Công cụ | Phạm vi |
| --- | --- |
| `validate_project.py` | Notebook hợp lệ, cấu hình, prompt, tên và khai báo |
| `validate_project.py --full` | Thêm báo cáo CPU, phân tích ma trận và logic notebook bằng mô hình giả |
| `audit_repository.py` | Đối chiếu liên kết, 13 cấu hình từng mẫu và các dòng kiểm định đã lưu |
| `smoke_test_notebooks.py` | Chạy riêng logic các notebook GPU, bỏ phần cần mô hình thật |
| `check_notebook_names.py` | Phát hiện tên được dùng ở ô trước khi có định nghĩa |
| `measure_notebook_coverage.py` | Đo độ phủ dòng phần phân tích của notebook 06 và 09 |
| `generate_figures.py` | Dựng hình từ JSONL và metadata đã lưu |
| `rebuild_report.py` | Chạy báo cáo CPU trên kết quả thật, ghi kèm hash đầu vào/mã nguồn |

Ví dụ chạy riêng logic notebook chọn ứng viên:

```bash
python tools/smoke_test_notebooks.py 08
```
