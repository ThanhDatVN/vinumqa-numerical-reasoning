# Báo cáo gốc ngày 22/09/2026

[English](README.md) · **Tiếng Việt**

Ba file được giữ nguyên nội dung để truy nguyên lần chạy cũ:

- [`metrics_20260922_1922.csv`](metrics_20260922_1922.csv): 9 cấu hình chính.
- [`statistical_tests_20260922_1922.csv`](statistical_tests_20260922_1922.csv): 32 dòng kiểm định.
- [`report_20260922_1922.png`](report_20260922_1922.png): ảnh báo cáo gốc.

CSV kiểm định cũ dùng các cặp liền kề `03_sft → 04_selfeval_base`,
`05_ace_base → 06_comb_E_A` và `06_comb_E_A → 08_tu_nhat_quan`. Các hiệu số đó là
phép so hai dự đoán có thật, nhưng không đo việc thêm đúng cơ chế đang được diễn giải.

Báo cáo hiện tại trong [`../statistical_tests.csv`](../statistical_tests.csv) dùng
đúng cấu hình cha, bổ sung đối chứng và giữ phép so bộ chọn `09_vidu_dong → 10_bo_chon`.
Nó có 38 dòng kiểm định. Không cần chạy lại mô hình: mọi phép so được tính từ cùng
13 cấu hình dự đoán gốc trong `stages/`.

Các chỉ số EA/PA của từng cấu hình không đổi. Việc sửa báo cáo chỉ thay cách chọn cặp
so sánh, bổ sung các phép đối chiếu và diễn giải thống kê.
