# ViNumQA

**Suy luận số học trên báo cáo tài chính tiếng Việt**

[English](README.md) · **Tiếng Việt**

[![Kiểm thử](https://github.com/ThanhDatVN/vinumqa-numerical-reasoning/actions/workflows/tests.yml/badge.svg)](https://github.com/ThanhDatVN/vinumqa-numerical-reasoning/actions/workflows/tests.yml)
[![Giấy phép MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Nghiên cứu thực nghiệm với **Qwen3-8B** trên bài toán hỏi–đáp tài chính có bảng biểu.
Mô hình sinh một **chương trình DSL**; bộ thực thi tính đáp án và chấm độ chính xác.
Dự án so sánh thiết kế prompt, tinh chỉnh có giám sát (SFT), tự đánh giá,
Agentic Context Engineering (ACE), lấy mẫu nhiều lời giải và chọn ứng viên.

| Mô hình | Các tập dữ liệu | Kết quả test tốt nhất đã lưu |
| --- | --- | --- |
| Qwen3-8B · 4-bit · vLLM | 2.993 train · 584 valid · 497 test | **EA 79,28% · PA_strict 73,64%** |

**Tác giả dự án:** [ThanhDatVN](https://github.com/ThanhDatVN)

[Bắt đầu](#bắt-đầu-trên-cpu) · [Kết quả](#kết-quả-chính) ·
[Notebook](notebooks/README.vi.md) · [Phương pháp](docs/methodology.vi.md) ·
[Tái lập](docs/reproduction.vi.md) · [Mã nguồn](vinumqa/README.vi.md)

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
`.venv\Scripts\Activate.ps1` trên PowerShell. Với PowerShell, chạy thêm
`$env:PYTHONUTF8 = "1"` để hiển thị tiếng Việt đúng mã hóa. Sau đó chạy:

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

Để chạy lại suy luận và huấn luyện trên GPU, xem [hướng dẫn tái lập](docs/reproduction.vi.md).

## Kết quả chính

Tất cả cấu hình dưới đây chấm trên cùng 497 câu. EA và PA tính bằng phần trăm;
`Δ EA` tính bằng **điểm phần trăm so với cấu hình cha**, không phải dòng liền trước.

| Mã cấu hình | Thay đổi | Cấu hình cha | EA (%) | PA_strict (%) | Δ EA |
| --- | --- | --- | ---: | ---: | ---: |
| `01_basic_prompt` | Prompt cơ bản | — | 43,46 | 40,44 | — |
| `02_engineered_prompt` | Hướng dẫn và ví dụ cố định | `01_basic_prompt` | 68,01 | 63,98 | +24,55 |
| `03_sft` | SFT với LoRA | `02_engineered_prompt` | 70,02 | 64,19 | +2,01 |
| `04_self_evaluation` | Tự đánh giá ở lượt hai | `02_engineered_prompt` | 69,82 | 63,58 | +1,81 |
| `05_ace` | Thêm playbook ACE | `04_self_evaluation` | 69,82 | 64,39 | 0,00 |
| `08_self_consistency` | K=5, nhiệt độ 0,7 và sửa khi lỗi | `02_engineered_prompt` | 73,24 | 67,81 | +5,23 |
| `09_example_retrieval` | Thay ví dụ cố định bằng truy hồi BM25 | `08_self_consistency` | 77,87 | 72,43 | +4,63 |
| **`10_candidate_selection`** | **Mô hình chọn giữa các ứng viên** | `09_example_retrieval` | **79,28** | **73,64** | **+1,41** |

![Kết quả theo cấu hình và quan hệ so sánh](docs/figures/01_experiment_tree.png)

**Cách đọc:** thiết kế prompt cho mức tăng lớn nhất trong các phép so sánh đã chạy.
Lấy mẫu nhiều lời giải và truy hồi ví dụ tiếp tục nâng EA. Mức tăng riêng của SFT,
tự đánh giá và bộ chọn chưa đạt ý nghĩa thống kê ở ngưỡng 0,05.
Các phép kiểm định hiện chưa hiệu chỉnh cho so sánh nhiều lần.

Mức tăng **+5,23** là hiệu ứng của cả cấu hình K=5, tăng nhiệt độ và sửa khi lỗi;
không thể quy riêng toàn bộ cho bỏ phiếu. Mức tăng **+4,63** đồng thời thay đổi cách
chọn ví dụ và số ví dụ (2 → 3).

Xem [bảng đầy đủ, đối chứng, khoảng tin cậy và chi phí](docs/results.vi.md),
[CSV chỉ số](results/metrics.csv) và [CSV kiểm định](results/statistical_tests.csv).

## Cấu trúc dự án

```text
.
├── README.md / README.vi.md Tổng quan bằng tiếng Anh và tiếng Việt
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

Tên file và mã cấu hình dùng tiếng Anh dạng `snake_case`. Tài liệu có bản tiếng Anh
(`*.md`) và tiếng Việt (`*.vi.md`), với liên kết chuyển ngôn ngữ ở đầu mỗi trang.
[Bảng đối chiếu tên cấu hình](docs/stage_names.vi.md) ghi lại tên cũ–mới; bộ nạp vẫn
đọc được kết quả trên Drive dùng tên cũ. Khóa dữ liệu và nội dung thí nghiệm tiếng
Việt được giữ để đối chiếu. **Số notebook chỉ thứ tự trình bày; mã cấu hình chỉ kết quả thí nghiệm.**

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
[`notebooks/README.vi.md`](notebooks/README.vi.md).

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
[`data/README.vi.md`](data/README.vi.md) và [nguồn tham khảo](docs/references.vi.md).
