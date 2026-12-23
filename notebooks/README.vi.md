# Lộ trình notebook

[English](README.md) · **Tiếng Việt**

Mười notebook được đánh số liên tục **00–09** theo thứ tự đọc. Một notebook có thể
tạo nhiều cấu hình. Mã cấu hình đã được chuẩn hóa sang tiếng Anh; bộ nạp hỗ trợ
[tên lịch sử](../docs/stage_names.vi.md) để đọc kết quả cũ trên Drive.
Nội dung thí nghiệm trong notebook dùng tiếng Việt để bám sát dữ liệu.

## Nội dung và đầu ra

| Notebook | Kết quả ghi ra | Mở trên Colab |
| --- | --- | --- |
| [00 · Kiểm tra dữ liệu](00_data_audit.ipynb) | Báo cáo chất lượng nhãn | [Colab](https://colab.research.google.com/github/ThanhDatVN/vinumqa-numerical-reasoning/blob/main/notebooks/00_data_audit.ipynb) |
| [01 · Prompt cơ bản](01_baseline_basic.ipynb) | `01_basic_prompt` | [Colab](https://colab.research.google.com/github/ThanhDatVN/vinumqa-numerical-reasoning/blob/main/notebooks/01_baseline_basic.ipynb) |
| [02 · Thiết kế prompt](02_prompt_engineering.ipynb) | `02_engineered_prompt` | [Colab](https://colab.research.google.com/github/ThanhDatVN/vinumqa-numerical-reasoning/blob/main/notebooks/02_prompt_engineering.ipynb) |
| [03 · Tinh chỉnh Qwen3](03_sft_qwen3.ipynb) | `03_sft`, dữ liệu SFT và adapter | [Colab](https://colab.research.google.com/github/ThanhDatVN/vinumqa-numerical-reasoning/blob/main/notebooks/03_sft_qwen3.ipynb) |
| [04 · Tự đánh giá](04_self_evaluation.ipynb) | `04_self_evaluation` | [Colab](https://colab.research.google.com/github/ThanhDatVN/vinumqa-numerical-reasoning/blob/main/notebooks/04_self_evaluation.ipynb) |
| [05 · Học playbook ACE](05_ace.ipynb) | `05_ace`, `05_basic_ace` và hai đối chứng ngẫu nhiên | [Colab](https://colab.research.google.com/github/ThanhDatVN/vinumqa-numerical-reasoning/blob/main/notebooks/05_ace.ipynb) |
| [06 · Tổ hợp phương pháp](06_combination.ipynb) | `06_prompt_ace`, `04_self_evaluation_sampling` và bảng ma trận | [Colab](https://colab.research.google.com/github/ThanhDatVN/vinumqa-numerical-reasoning/blob/main/notebooks/06_combination.ipynb) |
| [07 · Lấy mẫu và truy hồi](07_sampling_and_retrieval.ipynb) | `08_self_consistency`, `09_example_retrieval` | [Colab](https://colab.research.google.com/github/ThanhDatVN/vinumqa-numerical-reasoning/blob/main/notebooks/07_sampling_and_retrieval.ipynb) |
| [08 · Chọn ứng viên](08_candidate_selection.ipynb) | `10_candidate_selection` | [Colab](https://colab.research.google.com/github/ThanhDatVN/vinumqa-numerical-reasoning/blob/main/notebooks/08_candidate_selection.ipynb) |
| [09 · Báo cáo cuối](09_final_report.ipynb) | `metrics_*.csv`, `statistical_tests_*.csv`, `report_*.png` | [Colab](https://colab.research.google.com/github/ThanhDatVN/vinumqa-numerical-reasoning/blob/main/notebooks/09_final_report.ipynb) |

## Quan hệ phụ thuộc

```mermaid
flowchart TD
    N00[00 · Kiểm tra dữ liệu] --> N01[01 · Prompt cơ bản]
    N01 --> N02[02 · Thiết kế prompt]
    N02 --> N03[03 · SFT]
    N02 --> N04[04 · Tự đánh giá]
    N04 --> N05[05 · ACE]
    N05 --> N06[06 · Ma trận tổ hợp]
    N02 --> N07[07 · Lấy mẫu và truy hồi]
    N07 --> N08[08 · Chọn ứng viên]
    N03 --> N09[09 · Báo cáo]
    N06 --> N09
    N08 --> N09
```

Các mũi tên biểu diễn thứ tự để có đủ dữ liệu đối chiếu hoặc đầu vào. SFT là nhánh
riêng: các notebook 04–08 dùng mô hình gốc, không chồng lên adapter SFT.
Notebook 06 cần playbook của 05; notebook 08 cần năm lời giải đã lưu ở cấu hình
`09_example_retrieval`. Nhánh lấy mẫu ở 07 có thể chạy sau 02 mà không chờ SFT hay ACE.

Notebook 09 đọc mọi cấu hình có sẵn và bỏ qua cấu hình còn thiếu. Muốn có đủ báo cáo
thì phải cung cấp đủ kết quả của các nhánh, không chỉ chạy notebook 09 trên Drive trống.

## Cách chạy

- Notebook **00 và 09** chạy trên CPU; **01–08** cần GPU để chạy thực nghiệm thật.
- Notebook 03 có ba pha: dựng dữ liệu → huấn luyện → đánh giá; làm theo các ô yêu cầu
  khởi động lại runtime, không chạy lại pha huấn luyện ngoài ý muốn.
- Notebook 05 dùng API Reflector. Đặt `OPENAI_API_KEY` trong Colab Secrets; không ghi
  khóa vào notebook hay commit.
- Kết quả trên Colab mặc định ghi vào `/content/drive/MyDrive/vinumqa_runs`.
- File notebook trong Git không chứa output. Kết quả có thể đối chiếu nằm riêng trong
  [`../results/`](../results/).

Xem [hướng dẫn tái lập](../docs/reproduction.vi.md) để chạy trên CPU, cấu hình đường dẫn
và kiểm tra trước khi dùng GPU.
