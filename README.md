# ViNumQA · Suy luận số học trên báo cáo tài chính tiếng Việt

[![Kiểm thử](https://github.com/ThanhDatVN/vinumqa-numerical-reasoning/actions/workflows/tests.yml/badge.svg)](https://github.com/ThanhDatVN/vinumqa-numerical-reasoning/actions/workflows/tests.yml)
[![Giấy phép MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Nghiên cứu thực nghiệm với **Qwen3-8B** trên bài toán hỏi–đáp tài chính có bảng biểu.
Mô hình sinh một **chương trình DSL**; bộ thực thi tính đáp án và chấm độ chính xác.
Dự án so sánh thiết kế prompt, tinh chỉnh có giám sát (SFT), tự đánh giá,
Agentic Context Engineering (ACE), lấy mẫu nhiều lời giải và chọn ứng viên.

**Tác giả dự án:** [ThanhDatVN](https://github.com/ThanhDatVN)<br>
**Dữ liệu:** 2.993 train · 584 valid · 497 test<br>
**Kết quả tốt nhất đã lưu:** EA **79,28%** · PA_strict **73,64%** trên test.

[Bắt đầu](#bắt-đầu-trên-cpu) · [Kết quả](#kết-quả-chính) ·
[Notebook](notebooks/README.md) · [Phương pháp](docs/methodology.md) ·
[Tái lập](docs/reproduction.md) · [Mã nguồn](vinumqa/README.md)

## Bài toán và cách tiếp cận

Đầu vào gồm câu hỏi, bảng số liệu và văn bản xung quanh bảng. Đầu ra gồm các phép
toán nối nhau qua tham chiếu `#N`, ví dụ:

```text
program: subtract(19296, 18511), divide(#0, 18511)
answer: 0.0424
```

DSL hỗ trợ `add`, `subtract`, `multiply`, `divide`, `exp`, `greater` và bốn phép
đọc theo nhãn hàng: `table_max`, `table_min`, `table_sum`, `table_average`.

```mermaid
flowchart LR
    A[Câu hỏi + bảng + văn bản] --> B[Dựng prompt]
    B --> C[Qwen3-8B sinh chương trình]
    C --> D[Thực thi DSL]
    D --> E[Đáp án số]
    E --> F[Chấm EA và PA]
```

| Thước đo | Ý nghĩa |
| --- | --- |
| **EA** | So sánh giá trị thực thi với đáp án vàng; thước đo chính |
| **PA_strict** | So sánh chương trình sau chuẩn hóa chặt |
| **PA_loose** | Một quy tắc chuẩn hóa khác để đối chiếu mốc tham chiếu cũ |

PA_loose không nhất thiết cao hơn PA_strict vì hai quy tắc chuẩn hóa khác nhau.
Xem định nghĩa trong [`vinumqa/dsl.py`](vinumqa/dsl.py).

## Bắt đầu trên CPU

Chạy từ thư mục gốc của repository, với Python 3.11 trở lên:

```bash
git clone https://github.com/ThanhDatVN/vinumqa-numerical-reasoning.git
cd vinumqa-numerical-reasoning
python -m venv .venv
```

Kích hoạt môi trường bằng `source .venv/bin/activate` trên Linux/macOS hoặc
`.venv\Scripts\Activate.ps1` trên PowerShell, rồi chạy:

```bash
python -m pip install -r requirements.txt
python -m pytest tests/ -q
python tools/validate_project.py --full
python tools/generate_figures.py --output outputs/figures
python tools/rebuild_report.py --output outputs/report
```

Hai lệnh cuối dựng sáu hình và báo cáo tổng hợp từ **13 cấu hình đã lưu** trong
[`results/stages/`](results/stages/).
Các bước này không cần GPU, tải mô hình hay khóa API. Môi trường dựng hình khác phiên
bản có thể tạo ảnh khác byte; số liệu đầu vào vẫn giữ nguyên.

Để chạy lại suy luận và huấn luyện trên GPU, xem [hướng dẫn tái lập](docs/reproduction.md).

## Kết quả chính

Tất cả cấu hình dưới đây chấm trên cùng 497 câu. EA và PA tính bằng phần trăm;
`Δ EA` tính bằng **điểm phần trăm so với cấu hình cha**, không phải dòng liền trước.

| Mã cấu hình | Thay đổi | Cấu hình cha | EA (%) | PA_strict (%) | Δ EA |
| --- | --- | --- | ---: | ---: | ---: |
| `01_basic` | Prompt cơ bản | — | 43,46 | 40,44 | — |
| `02_prompt_eng` | Hướng dẫn và ví dụ cố định | `01_basic` | 68,01 | 63,98 | +24,55 |
| `03_sft` | SFT với LoRA | `02_prompt_eng` | 70,02 | 64,19 | +2,01 |
| `04_selfeval_base` | Tự đánh giá ở lượt hai | `02_prompt_eng` | 69,82 | 63,58 | +1,81 |
| `05_ace_base` | Thêm playbook ACE | `04_selfeval_base` | 69,82 | 64,39 | 0,00 |
| `08_tu_nhat_quan` | K=5, nhiệt độ 0,7 và sửa khi lỗi | `02_prompt_eng` | 73,24 | 67,81 | +5,23 |
| `09_vidu_dong` | Thay ví dụ cố định bằng truy hồi BM25 | `08_tu_nhat_quan` | 77,87 | 72,43 | +4,63 |
| **`10_bo_chon`** | **Mô hình chọn giữa các ứng viên** | `09_vidu_dong` | **79,28** | **73,64** | **+1,41** |

![Kết quả theo cấu hình và quan hệ so sánh](docs/figures/01_experiment_tree.png)

**Cách đọc:** thiết kế prompt cho mức tăng lớn nhất trong các phép so sánh đã chạy.
Lấy mẫu nhiều lời giải và truy hồi ví dụ tiếp tục nâng EA. Mức tăng riêng của SFT,
tự đánh giá và bộ chọn chưa đạt ý nghĩa thống kê ở ngưỡng 0,05.
Các phép kiểm định hiện chưa hiệu chỉnh cho so sánh nhiều lần.

Mức tăng **+5,23** là hiệu ứng của cả cấu hình K=5, tăng nhiệt độ và sửa khi lỗi;
không thể quy riêng toàn bộ cho bỏ phiếu. Mức tăng **+4,63** đồng thời thay đổi cách
chọn ví dụ và số ví dụ (2 → 3).

Xem [bảng đầy đủ, đối chứng, khoảng tin cậy và chi phí](docs/results.md),
[CSV chỉ số](results/metrics.csv) và [CSV kiểm định](results/statistical_tests.csv).

## Cấu trúc dự án

```text
.
├── README.md               Tổng quan, bắt đầu nhanh, kết quả chính
├── CITATION.cff            Thông tin trích dẫn dự án
├── requirements.txt        Gói cần cho kiểm thử và phân tích trên CPU
├── vinumqa/                Thư viện: dữ liệu, DSL, prompt, pipeline, SFT, ACE, thống kê
├── notebooks/              10 notebook, đánh số liên tục 00–09
├── data/                   Dữ liệu ViNumQA và mô tả cấu trúc
├── results/                Kết quả từng mẫu, metadata, playbook và báo cáo đã lưu
├── docs/                   Phương pháp, kết quả chi tiết, hướng dẫn và hình
├── tools/                  Kiểm tra dự án, chạy thử notebook và dựng hình
├── tests/                  Kiểm thử thư viện và hồi quy trên dữ liệu thật
└── .github/workflows/      Kiểm tra tự động trên GitHub Actions
```

Tên file dùng tiếng Anh dạng `snake_case`; tài liệu và phần giải thích dùng tiếng Việt
có dấu. Mã cấu hình thí nghiệm và các khóa dữ liệu lịch sử được giữ để đọc lại kết quả
cũ. **Số notebook chỉ thứ tự trình bày; mã cấu hình chỉ kết quả thí nghiệm.**

## Lộ trình notebook

| Notebook | Nội dung | Môi trường |
| --- | --- | --- |
| [`00_data_audit`](notebooks/00_data_audit.ipynb) | Kiểm tra dữ liệu và nhãn | CPU |
| [`01_baseline_basic`](notebooks/01_baseline_basic.ipynb) | Prompt cơ bản | GPU |
| [`02_prompt_engineering`](notebooks/02_prompt_engineering.ipynb) | Prompt có hướng dẫn và ví dụ | GPU |
| [`03_sft_qwen3`](notebooks/03_sft_qwen3.ipynb) | Dựng dữ liệu SFT, huấn luyện, đánh giá | GPU |
| [`04_self_evaluation`](notebooks/04_self_evaluation.ipynb) | Tự kiểm tra lời giải | GPU |
| [`05_ace`](notebooks/05_ace.ipynb) | Học playbook và chạy đối chứng | GPU + API Reflector |
| [`06_combination`](notebooks/06_combination.ipynb) | Ma trận tự đánh giá × ACE | GPU |
| [`07_sampling_and_retrieval`](notebooks/07_sampling_and_retrieval.ipynb) | K=5, sửa lỗi, truy hồi ví dụ | GPU |
| [`08_candidate_selection`](notebooks/08_candidate_selection.ipynb) | Chọn từ các ứng viên đã lưu | GPU |
| [`09_final_report`](notebooks/09_final_report.ipynb) | Tổng hợp và kiểm định | CPU |

Quan hệ phụ thuộc, liên kết Colab và mã kết quả đầu ra nằm trong
[`notebooks/README.md`](notebooks/README.md).

## Giới hạn của nghiên cứu

- **Tính độc lập của test:** một số quy tắc prompt dựa trên thống kê nhãn của cả
  train, valid và test. Kết quả hiện tại mang tính thăm dò; cần tập đánh giá chưa từng
  được dùng để thiết kế prompt trước khi khẳng định khả năng khái quát.
- **Độ bất định:** mỗi cấu hình chỉ có một lượt chạy được lưu trên 497 câu. Khoảng tin
  cậy theo mẫu chưa đo biến thiên giữa nhiều seed hoặc nhiều lần chạy mô hình.
- **Phần cứng:** các kết quả đã lưu dùng A100-40GB. Cùng seed và tham số vẫn có thể
  sinh khác khi đổi môi trường, cách chia lô hoặc kernel GPU.
- **Chi phí ngoài:** ACE dùng `gpt-4o-mini` qua API cho Reflector. Thời gian suy luận
  trong bảng không bao gồm toàn bộ chi phí huấn luyện, học playbook và API.
- **Phân tích lỗi:** nhãn lỗi tự động dựa trên cấu trúc chương trình là dấu hiệu chẩn
  đoán; cần kiểm tra thủ công để xác nhận nguyên nhân lấy sai số liệu.

## Trích dẫn và giấy phép

Thông tin trích dẫn nằm trong [`CITATION.cff`](CITATION.cff). Phần mềm được phân phối
theo [MIT](LICENSE), giữ thông báo bản quyền có sẵn từ nguồn kế thừa.
Thông tin về dữ liệu và tư liệu gốc được ghi riêng trong
[`data/README.md`](data/README.md) và [nguồn tham khảo](docs/references.md).
