# Dữ liệu ViNumQA

[English](README.md) · **Tiếng Việt**

Ba file JSON giữ nguyên dữ liệu đầu vào của các kết quả đã lưu:

| File | Số mẫu | Cách dùng trong dự án |
| --- | ---: | --- |
| [`train.json`](train.json) | 2.993 | Dữ liệu SFT, học playbook ACE, kho ví dụ truy hồi |
| [`valid.json`](valid.json) | 584 | Kiểm tra nhãn; lấy 240 mẫu để chọn playbook ACE |
| [`test.json`](test.json) | 497 | Chấm và so sánh các cấu hình thí nghiệm |

Tập dev 240 mẫu của ACE được lấy từ `valid.json` trong notebook 05. Valid đã tham gia
chọn mô hình/ngữ cảnh, nên không phải một tập giữ kín có thể gộp vào test để tăng cỡ mẫu.

## Cấu trúc bản ghi

Mỗi file là một mảng JSON. Ví dụ rút gọn về hình dạng dữ liệu:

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

`exe_ans` có thể là chuỗi biểu diễn số; bảng và văn bản vẫn được giữ ở dạng gốc.
Hàm `vinumqa.data.source_of` suy ra nhóm nguồn từ `id`; đây là quy ước phân nhóm của
mã nguồn, không phải một trường nguồn đã được chú giải độc lập.

## Chất lượng nhãn và phạm vi sử dụng

Bộ lọc `is_noisy_gold` loại khỏi SFT và kho ví dụ 100 mẫu train có phép nhân 100 để
biểu diễn phần trăm cùng 5 mẫu train có chương trình không thực thi được.
Dữ liệu JSON gốc vẫn được giữ để kiểm tra và đối chiếu; không tự sửa nhãn vàng.

Một số thống kê dùng để điều chỉnh prompt được tính trên cả ba tập. Vì thế cần một
tập đánh giá mới, chưa dùng trong quá trình thiết kế, cho kết luận khái quát độc lập.
Xem [phương pháp và giới hạn](../docs/methodology.vi.md).

ViNumQA được giới thiệu trong [VLSP 2025 challenge: Numerical Reasoning Question and
Answer](https://aclanthology.org/2025.vlsp-1.25/), kết hợp FinQA dịch sang tiếng Việt
với câu hỏi từ báo cáo tài chính trong nước. Repository hiện chưa lưu hồ sơ đối chiếu
checksum với một bản phát hành dữ liệu chính thức hoặc điều khoản riêng của bản phát
hành đó. Không suy diễn giấy phép dữ liệu từ giấy phép phần mềm MIT ở thư mục gốc.
Xem [hồ sơ nguồn](../docs/references.vi.md).
