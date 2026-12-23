# Kết quả

[English](results.md) · **Tiếng Việt**

Qwen3-8B · ViNumQA test 497 mẫu · A100-40GB · `temperature = 0.1` trừ nơi ghi rõ.

Thiết kế thực nghiệm: [`methodology.vi.md`](methodology.vi.md).

EA, PA và tỷ lệ lỗi tính bằng phần trăm; Δ tính bằng điểm phần trăm. Đây là kết quả
thăm dò: prompt từng được điều chỉnh từ thống kê nhãn cả ba tập, mỗi cấu hình có một
lượt chạy, và p-value chưa hiệu chỉnh cho nhiều phép so sánh.

---

## 1. Thang bậc chính

| nấc | cấu hình | EA | PA_strict | PA_loose | không sinh được | không chạy được | phút |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 01_basic_prompt | prompt cơ bản | 43,46 | 40,44 | 34,41 | 0,20 | 39,44 | 9,5 |
| 02_engineered_prompt | prompt hoàn chỉnh | 68,01 | 63,98 | 60,36 | 0,20 | 1,21 | 9,7 |
| 03_sft | + SFT | 70,02 | 64,19 | 61,77 | 0,80 | 2,62 | 12,6 |
| 04_self_evaluation | + self-evaluation | 69,82 | 63,58 | 59,96 | 0,20 | 1,81 | 20,1 |
| 05_ace | + ACE | 69,82 | 64,39 | 59,15 | 0,20 | 2,01 | 21,9 |
| 06_prompt_ace | prompt + ACE | 66,80 | 62,37 | 58,55 | 0,00 | 1,81 | 10,9 |
| 08_self_consistency | K=5, nhiệt độ 0,7, sửa khi lỗi | 73,24 | 67,81 | 63,38 | 0,00 | 0,00 | 32,6 |
| 09_example_retrieval | + ví dụ truy hồi BM25 | 77,87 | 72,43 | 69,22 | 0,00 | 0,00 | 29,1 |
| **10_candidate_selection** | **+ bộ chọn bằng mô hình** | **79,28** | **73,64** | **70,42** | 0,00 | 0,00 | 3,0 |

Cột *không sinh được* là tỷ lệ câu mô hình không xuất ra chương trình; *không chạy được*
là tỷ lệ `pred_value = None`, gồm cả câu không có chương trình. Hai cột không phải hai
nhóm tách rời. Prompt engineering đưa tỷ lệ thứ hai từ 39,44 % xuống 1,21 %;
cấu hình lấy mẫu kèm sửa khi lỗi đưa cả hai về 0 trong lần chạy đã lưu.

Các cấu hình là những nhánh khác nhau. Xem [bảng cấu hình cha](../README.vi.md#kết-quả-chính)
để xác định mốc so sánh; dấu “+” không có nghĩa cộng lên dòng ngay trước.

![Thang bậc](figures/01_experiment_tree.png)

### Nhánh đối chứng và cấu hình mở rộng

| nấc | mô tả | EA | PA_strict |
| --- | --- | ---: | ---: |
| 04_self_evaluation_sampling | self-eval trên cấu hình tốt nhất | 76,46 | 71,63 |
| 05_ace_random_control | bullet ngẫu nhiên, prompt hoàn chỉnh | 67,61 | 62,78 |
| 05_basic_ace | ACE trên prompt cơ bản | 62,17 | 57,34 |
| 05_basic_ace_random_control | bullet ngẫu nhiên, prompt cơ bản | 59,96 | 55,73 |

---

## 2. Đóng góp của từng cơ chế

McNemar ghép cặp trên cùng 497 mẫu. *Hỏng* và *sửa* là số câu chỉ một bên làm đúng;
*ngưỡng* là xấp xỉ `1,96·√(hỏng+sửa)/497 × 100` để tham khảo.
✅ chỉ ý nghĩa danh nghĩa của từng cặp (McNemar p<0,05 và KTC không chứa 0).

| cơ chế | so với | Δ EA | hỏng | sửa | ngưỡng | |
| --- | --- | ---: | ---: | ---: | ---: | :-: |
| Prompt engineering | 01_basic_prompt | **+24,55** | 33 | 155 | 5,41 | ✅ |
| ACE trên prompt cơ bản | 01_basic_prompt | **+18,71** | 26 | 119 | 4,75 | ✅ |
| K=5 + tăng nhiệt độ + sửa khi lỗi | 02_engineered_prompt | **+5,23** | 12 | 38 | 2,79 | ✅ |
| Truy hồi BM25 + đổi số ví dụ 2 → 3 | 08_self_consistency | **+4,63** | 19 | 42 | 3,08 | ✅ |
| Supervised fine-tuning | 02_engineered_prompt | +2,01 | 39 | 49 | 3,70 | — |
| Self-evaluation | 02_engineered_prompt | +1,81 | 24 | 33 | 2,98 | — |
| Bộ chọn bằng mô hình | 09_example_retrieval | +1,41 | 10 | 17 | 2,05 | — |
| ACE trên self-evaluation | 04_self_evaluation | ±0,00 | 32 | 32 | 3,15 | — |
| ACE không self-evaluation | 02_engineered_prompt | −1,21 | 36 | 30 | 3,20 | — |
| Self-eval trên cấu hình tốt nhất | 09_example_retrieval | −1,41 | 13 | 6 | 1,72 | — |
| **Tổng: nấc 10 so nấc 2** | 02_engineered_prompt | **+11,27** | 18 | 74 | 3,78 | ✅ |

---

![Đóng góp từng kỹ thuật](figures/02_method_effects.png)

---

## 3. Phân rã ACE

Nhóm đối chứng dùng bullet lấy **ngẫu nhiên từ chính playbook đã học**, nên tách được
hai phép so: thêm bullet ngẫu nhiên và đổi từ lấy ngẫu nhiên sang truy hồi.
Trên prompt hoàn chỉnh, cả hai bên giữ tự đánh giá và lấy `04_self_evaluation` làm mốc.

| thành phần | phép so | trên prompt cơ bản | trên prompt hoàn chỉnh |
| --- | --- | ---: | ---: |
| thêm playbook ngẫu nhiên | không playbook → bullet ngẫu nhiên | **+16,50** ✅ | −2,21 |
| cơ chế truy hồi | bullet ngẫu nhiên → bullet truy hồi | +2,21 | +2,21 |
| tổng | | **+18,71** ✅ | 0,00 |

Cả −2,21 và +2,21 trên prompt hoàn chỉnh đều chưa đạt ý nghĩa thống kê. Mức +1,81
giữa `02_engineered_prompt` và `05_ace` còn bao gồm tự đánh giá, nên không dùng nó làm
đóng góp riêng của ACE. Tương tự, đối chứng ngẫu nhiên không tách hoàn toàn biến thiên
giữa các lần sinh mô hình.

![ACE](figures/04_context_engineering.png)

Đường học trên tập dev (240 mẫu, điểm tổng hợp `0,6·EA + 0,4·PA`, đo mỗi 5 vòng):

| | playbook rỗng | vòng 5 | vòng 10 | vòng 15 | vòng 19 |
| --- | ---: | ---: | ---: | ---: | ---: |
| prompt cơ bản (16 bullet) | 0,4583 | 0,5383 | 0,5617 | 0,5692 | **0,6083** |
| prompt hoàn chỉnh (12 bullet) | 0,6717 | 0,6442 | 0,6900 | 0,6667 | 0,6892 |

Trên prompt cơ bản, điểm tăng đơn điệu qua mọi mốc. Trên prompt hoàn chỉnh nó dao động
quanh mốc xuất phát.

Ví dụ quy tắc ACE học được trên prompt cơ bản:

```text
[db-00001] Khi hỏi TỶ LỆ thay đổi giữa hai kỳ, dùng
           subtract(gia_tri_moi, gia_tri_cu), divide(#0, gia_tri_cu)
[db-00003] Khi hỏi giá trị lớn nhất hoặc nhỏ nhất của một chỉ tiêu trong bảng,
           dùng table_max(ten_chi_tieu, none) hoặc table_min(ten_chi_tieu, none)
```

Đây đúng là nội dung mà prompt hoàn chỉnh đã chứa dưới dạng hướng dẫn viết tay.

---

## 4. Ma trận tổ hợp

Self-evaluation × ACE, giữ nguyên cấu hình sinh của thang bậc.

| ô | self-eval | ACE | EA | PA_strict |
| --- | :-: | :-: | ---: | ---: |
| E | · | · | 68,01 | 63,98 |
| E+A | · | ✓ | 66,80 | 62,37 |
| E+S | ✓ | · | 69,82 | 63,58 |
| E+S+A | ✓ | ✓ | 69,82 | 64,39 |

Tác động chính (trung bình 2 cặp, khoảng tin cậy bootstrap):

| yếu tố | Δ EA | KTC 95 % | |
| --- | ---: | --- | :-: |
| Self-evaluation | +2,41 | [+0,30; +4,63] | ✅ |
| ACE | −0,60 | [−3,02; +1,71] | — |

Tương tác self-evaluation × ACE: +1,21 điểm EA, KTC [−3,02; +5,23]. Không đủ bằng chứng
về tương tác ở cỡ mẫu này.

---

## 5. Self-consistency

Đường cong theo K, tính lại trên CPU từ 5 mẫu đã lưu của nấc 9:

| K | 1 | 2 | 3 | 4 | 5 | trần best-of-5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EA | 74,65 | 75,25 | 75,86 | **77,26** | 77,26 | 85,31 |
| PA_strict | 69,42 | 70,02 | 70,82 | **72,03** | 71,83 | 80,08 |

Trong năm mức K đã đo, EA ở K=4 và K=5 bằng nhau. Chưa có dữ liệu K>5 để kết luận
bão hòa ngoài phạm vi này. Bỏ phiếu thuần ở K=5 đạt 77,26%; cấu hình cuối sau lượt
sửa đạt 77,87%. Khoảng cách tới trần best-of-5 là 8,05 hoặc 7,44 điểm tương ứng;
trần chỉ là chỉ số hậu nghiệm dùng nhãn vàng, không phải bộ chọn có thể triển khai.

![Đường cong K](figures/03_sample_count.png)

Phân tách riêng hai thành phần:

| thành phần | Δ EA | |
| --- | ---: | :-: |
| bỏ phiếu K=1 → K=5 (ví dụ cố định) | +3,62 | ✅ |
| bỏ phiếu K=1 → K=5 (ví dụ truy hồi) | +2,62 | ✅ |
| ví dụ truy hồi tại K=1 | +5,03 | ✅ |
| ví dụ truy hồi tại K=5 | +4,02 | ✅ |

Hai cơ chế chồng lấn một phần: ví dụ truy hồi cho +5,03 khi đứng một mình nhưng +4,02
khi đã có bỏ phiếu, và ngược lại. Chúng sửa một phần cùng nhóm câu.

---

## 6. Bộ chọn bằng mô hình

Phân bố số giá trị phân biệt trong 5 mẫu của nấc 9:

| số giá trị | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| số câu | 3 | 379 | 88 | 23 | 4 |

382 câu có dưới hai giá trị hợp lệ (379 có một, 3 không có) — giữ đáp án trước đó. Phép đo
thực chất diễn ra trên **115 câu còn lại**:

| | số câu đúng | tỷ lệ |
| --- | ---: | ---: |
| bỏ phiếu theo giá trị | 48/115 | 41,7 % |
| **bộ chọn bằng mô hình** | **55/115** | **47,8 %** |
| trần (có mẫu đúng trong 5) | 88/115 | 76,5 % |

Bộ chọn lấp được khoảng 18 % khoảng cách tới trần trong nhóm đang xét. Mức tăng toàn
tập +1,41 có McNemar p≈0,248, KTC 95 % [−0,60; +3,42] điểm, chưa đạt ý nghĩa thống kê.
Mô hình đọc được lựa chọn ở 110/115 câu (5
câu còn lại giữ nguyên đáp án bỏ phiếu) và đổi đáp án ở 43 câu.

Toàn bộ 40 câu mà bỏ phiếu chọn sai trong khi có đáp án đúng đều thuộc trường hợp đáp án
đúng là **thiểu số**: 23 câu chỉ 1/5 mẫu đúng, 17 câu 2/5 mẫu đúng. Đây là mô tả các ca
bỏ phiếu hiện tại chọn sai; không chứng minh mọi quy tắc phá hòa đều không thể chọn đúng.

![Bộ chọn](figures/06_candidate_selection.png)

### Các luật bỏ phiếu thay thế

Thử trên cùng 5 mẫu đã lưu, không tốn thêm suy luận:

| luật | EA | PA_strict |
| --- | ---: | ---: |
| **Theo giá trị; chọn chương trình phổ biến nhất trong nhóm thắng** (đang dùng) | **77,26** | 71,83 |
| bỏ phiếu theo cấu trúc chương trình | 76,86 | 71,63 |
| Theo giá trị; lấy chương trình đầu tiên trong nhóm thắng | 77,26 | 71,83 |
| Theo giá trị; lấy chương trình ngắn nhất trong nhóm thắng | 77,26 | **72,84** |

Nếu các giá trị hòa phiếu, chọn giá trị xuất hiện sớm nhất. Luật hiện tại tiếp tục
chọn chương trình đã chuẩn hóa phổ biến nhất trong nhóm giá trị thắng; nếu vẫn hòa,
chọn chương trình xuất hiện đầu tiên. Biến thể ngắn nhất chọn chương trình ngắn nhất
trong nhóm giá trị thắng. Không luật nào vượt luật hiện tại về EA; PA_strict ở K=5
của luật hiện tại là 71,83 %, khớp bảng số mẫu ở trên.

---

## 7. Phân bố lỗi

Nhóm được bộ phân loại gán *đúng phép toán, sai số liệu* qua các cấu hình:

| nấc | 02 | 03 | 04 | 05 | 08 | 09 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| số câu | 67 | 52 | 61 | 65 | 58 | 60 | 56 |
| tổng số câu sai theo EA | 159 | 149 | 150 | 150 | 133 | 110 | 103 |
| tỷ trọng | 42 % | 35 % | 41 % | 43 % | 44 % | 55 % | 54 % |

![Cơ cấu lỗi](figures/05_error_analysis.png)

Số ca của nhóm này giảm từ 67 xuống 56 khi tổng lỗi EA giảm từ 159 xuống 103.
Tỷ trọng vì thế tăng. Phân loại dựa trên cấu trúc chương trình là dấu hiệu về việc
chọn số liệu, không chứng minh từng ca đều do đọc nhầm bảng; chưa có chú giải thủ công
đủ để kết luận nguyên nhân hoặc mức giảm có ý nghĩa thống kê.

Ví dụ điển hình:

```text
câu hỏi : Tốc độ tăng trưởng lợi nhuận sau thuế dự kiến cho năm 2020 so với 2019?
mô hình : subtract(30854, 19296), divide(#0, 19296)
nhãn vàng: subtract(19296, 18511), divide(#0, 18511)
```

Dãy phép toán đúng hoàn toàn; hai toán hạng lấy sai cột trong bảng.

---

## 8. Chi phí

| nấc | phút GPU | Δ EA so cấu hình cha | điểm EA mỗi phút |
| --- | ---: | ---: | ---: |
| 02_engineered_prompt | 9,7 | +24,55 | 2,53 |
| 08_self_consistency | 32,6 | +5,23 | 0,16 |
| 09_example_retrieval | 29,1 | +4,63 | 0,16 |
| 10_candidate_selection | 3,0 | +1,41 | 0,47 |

Prompt engineering cho mức tăng lớn nhất trên mỗi phút suy luận đã ghi nhận trong
các phép so này. Bộ chọn có thời gian thấp vì chỉ sinh 115 lượt chọn trên các ứng viên
đã có.

Đây là thời gian suy luận đã ghi nhận, không phải chi phí gia tăng đồng nhất giữa
mọi cấu hình. Riêng bộ chọn tái sử dụng kết quả nấc 9; chi phí đầu cuối phải tính cả
việc sinh các ứng viên đó. Bảng chưa cộng huấn luyện SFT, học playbook hoặc phí API.

Tổng thời gian GPU cho toàn bộ nghiên cứu, gồm cả các nhánh đối chứng và SFT, khoảng 15
giờ.

---

## 9. File kết quả

Mỗi nấc ghi ra hai file trên Drive:

| file | nội dung |
| --- | --- |
| `<nấc>.jsonl` | từng mẫu: câu hỏi, chương trình, giá trị, EA/PA, phân loại lỗi, và với nấc K mẫu là cả 5 ứng viên |
| `<nấc>_meta.json` | tổng hợp chỉ số, cấu hình sinh, phiên bản thư viện, commit, GPU |

Notebook `09` tổng hợp các nấc chính đã có thành `metrics_*.csv`, `statistical_tests_*.csv` và
`report_*.png`.

[`results/metrics.csv`](../results/metrics.csv) có 9 cấu hình chính; bốn cấu hình đối
chứng/cấu hình mở rộng nằm trong `results/stages/` và các bảng phân tích riêng.
[`results/statistical_tests.csv`](../results/statistical_tests.csv) có 38 dòng, gồm
EA và PA. Dựng lại cả hai bằng:

```bash
python tools/rebuild_report.py --output outputs/report
```

Bản CSV cũ có 32 dòng được giữ trong [`results/archive/`](../results/archive/).
Ba cặp liền kề ở bản cũ không phản ánh đúng nhánh thiết kế; bản hiện tại dùng đúng
cấu hình cha và bổ sung đối chứng. Dự đoán gốc cùng EA/PA từng cấu hình không đổi.

Việc lưu đủ 5 ứng viên cho phép dựng lại đường cong theo K, thử các luật bỏ phiếu thay
thế, và chạy nấc 10 mà không cần sinh lại — toàn bộ phần 5 và 6 của tài liệu này tính
trên CPU từ một lần chạy GPU duy nhất.
