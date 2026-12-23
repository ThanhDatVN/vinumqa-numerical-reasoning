# Nguồn tham khảo và xuất xứ

[English](references.md) · **Tiếng Việt**

## Thành phần phương pháp

- **ViNumQA:** Le Ngoc Toan, Ha My Linh, Pham Thi Duc, Ngo The Quyen và Nguyen Thi
  Minh Huyen (2025), [VLSP 2025 challenge: Numerical Reasoning Question and
  Answer](https://aclanthology.org/2025.vlsp-1.25/), VLSP 2025, trang 187–196.
  Đây là nguồn công bố về bộ dữ liệu và bài toán.
- **Qwen3-8B:** [model card của Qwen](https://huggingface.co/Qwen/Qwen3-8B).
  Đây là mô hình nền được dùng trong các thí nghiệm.
- **Agentic Context Engineering:** [Agentic Context Engineering: Evolving Contexts
  for Self-Improving Language Models](https://arxiv.org/abs/2510.04618).
  Dự án triển khai vòng Generator–Reflector–Curator và điều chỉnh cho DSL cùng dữ liệu
  tiếng Việt; không coi bản triển khai này là bản sao chuẩn của mọi thiết lập trong bài báo.

## Tư liệu kế thừa trong lịch sử dự án

Tư liệu tham chiếu công khai cùng hướng nghiên cứu:
[`hoangbuituananh132109/Numerical-Reasoning-QA-for-Vietnamese-Finance`](https://github.com/hoangbuituananh132109/Numerical-Reasoning-QA-for-Vietnamese-Finance),
có notebook suy luận, prompt, dữ liệu và các chỉ số mốc được đối chiếu trong dự án.

Commit đầu tiên đã chứa thư mục `reference/` với prompt, notebook và dự đoán từ một
lần nghiên cứu trước. Thư mục đó đã được loại khỏi cây làm việc khi chốt kết quả;
vẫn có thể đọc trong lịch sử Git. Các tên dưới đây là đường dẫn lịch sử, không phải
file bắt buộc trong bản hiện tại:

| Đường dẫn lịch sử | Vai trò |
| --- | --- |
| `reference/original_notebooks/prompt_builder.py` | Nguồn hai system prompt tham chiếu |
| `reference/original_notebooks/inference_with_difference_models.ipynb` | Thiết lập suy luận tham chiếu |
| `reference/original_notebooks/finetune_phi4.ipynb` | Tham khảo cấu hình LoRA |
| `reference/original_notebooks/02_ace_finqa_ENGLISH.ipynb` | Bản ACE tham chiếu cho FinQA |
| `reference/baseline_results/` | Dự đoán của năm mô hình dùng đối chiếu lịch sử |

`vinumqa/_prompt_text.py` giữ văn bản prompt tham chiếu. `vinumqa/prompts.py` tạo các
biến thể dùng trong thí nghiệm. Các chỉ số mô hình tham chiếu trong `BASELINE_RESULTS`
không phải các mô hình đã được chạy lại trong bộ kết quả 13 cấu hình hiện tại.

## Dữ liệu và bản quyền

Các file ViNumQA được kế thừa từ dữ liệu đã có trong repository. Bài báo VLSP ở trên
cung cấp xuất xứ học thuật; repository chưa có manifest đối chiếu ba JSON với một bản
phát hành chính thức cụ thể và điều khoản riêng của bản phát hành đó.
Xem [mô tả dữ liệu](../data/README.vi.md).

File [`LICENSE`](../LICENSE) có thông báo `Copyright (c) 2025 hoangbuituananh` từ nguồn
kế thừa và được giữ nguyên. Thông tin tác giả dự án hiện tại nằm trong README và
`CITATION.cff`; nó không thay thế ghi nhận bản quyền của thành phần đã kế thừa.
