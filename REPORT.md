# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO), dùng chung cho baseline và cả ba vòng. Cấu hình train giữ cố định: 50 epoch, ảnh 640, `freeze=23`.
- **Số ảnh test và số box theo từng lớp** 30 ảnh test (3 đoạn ghi R04, R05, R06, mỗi đoạn 10 ảnh), 97 box: `car` 82, `truck` 6, `pedestrian` 9. Có 4 ảnh test không có box nào (d19_035, d19_068, d19_139, d19_267).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng nguyên danh sách do `python3 tools/al.py init --seed 42` sinh ra, không sửa tay. Lệnh chọn rải đều các đoạn ghi trong pool: R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh và R10 hai ảnh. Lý do là để tập train đầu có nhiều bối cảnh khác nhau và các ảnh cùng đoạn cách nhau đủ xa. Nhãn vòng 0 gồm 20 ảnh với `car` 30, `truck` 5, `pedestrian` 5 box, nên hai lớp hiếm có rất ít mẫu.
- **Quy ước tôi tự thêm khi gán nhãn** N/A: tôi áp dụng đúng `docs/GUIDELINE.md`, không ghi nhận quy ước nào ngoài bảng hướng dẫn.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.749 | 0.827 | 0.835 | 0.831 | 0.911 | 0.425 | 0.910 |
| round0 | 20 | 0.842 | 0.920 | 0.825 | 0.870 | 0.928 | 0.778 | 0.819 |
| round1 | 35 | 0.841 | 0.869 | 0.887 | 0.878 | 0.959 | 0.635 | 0.930 |
| round2 | 50 | 0.829 | 0.861 | 0.897 | 0.879 | 0.934 | 0.631 | 0.923 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

Số TP / FP / FN theo lớp (từ `metrics.json`):

| Model | car | truck | pedestrian |
|---|---|---|---|
| baseline | 69 / 6 / 13 | 5 / 10 / 1 | 7 / 1 / 2 |
| round0 | 70 / 3 / 12 | 5 / 3 / 1 | 5 / 1 / 4 |
| round1 | 74 / 5 / 8 | 5 / 7 / 1 | 7 / 1 / 2 |
| round2 | 74 / 5 / 8 | 5 / 8 / 1 | 8 / 1 / 1 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 65 / 0 / 0 / 8 / 0 | d19_086 (0,896; 8 box có conf > 0,05), d19_030 (0,856; 7 box), d19_288 (0,855; 6 box). Model từ vòng 0 chỉ thấy 20 ảnh nên phân vân ở những cảnh đông xe, nhiều vật nhỏ và xa. Vòng này kéo thêm nhiều ảnh từ R07 (6 ảnh). |
| round2 | 15 / 15 | 40 / 0 / 0 / 2 / 0 | d19_121 (0,817; 5 box), d19_012 (0,770; 5 box), d19_172 (0,766; 7 box). Điểm bất định thấp hơn vòng 1 (cao nhất 0,82 so với 0,90), nghĩa là model bớt phân vân. Vòng này kéo nhiều ảnh từ R08 (6 ảnh) và R01 (4 ảnh). |

Cả hai vòng tôi không chỉnh, đổi lớp hay xóa box nào của model gợi ý, chỉ thêm 8 và 2 box bị sót. Nghĩa là tôi thấy các box model gợi ý đều phù hợp với guideline, còn lỗi chủ yếu là sót vật.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** mAP50 tăng từ 0,749 lên 0,842 sau vòng 0 và còn 0,829 ở vòng 2, vẫn cao hơn baseline 0,080. Theo lớp, ở round2 so với baseline: `truck` 0,425 → 0,631 (+0,206), `car` 0,911 → 0,934 (+0,023), `pedestrian` 0,910 → 0,923 (+0,013). Phần tăng chủ yếu do giảm nhận nhầm truck: FP truck từ 10 xuống còn 3 ở round0, có thể vì baseline COCO gán nhãn truck cho những xe mà guideline xếp là `car` (giả thuyết, chưa kiểm từng ảnh).
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `truck` cải thiện nhiều nhất so với baseline nhưng cũng kém nhất ở round2 (AP50 0,631) và không ổn định: 0,778 ở round0, 0,635 ở round1, 0,631 ở round2. FP truck tăng từ 3 lên 7 rồi 8 trong khi số TP giữ nguyên 5. Giả thuyết: test chỉ có 6 box truck, nên chỉ cần 1 đến 2 box lệch là AP đổi nhiều. Ngoài ra, các vòng sau thêm nhiều ảnh nhiều xe nên model thấy thêm xe lớn dạng SUV hoặc van và dự đoán nhầm là truck. `pedestrian` giảm ở round0 (0,819, chỉ có 5 box người trong tập train) rồi phục hồi lên 0,930 và 0,923 khi vòng 1 và 2 thêm ảnh có người.
- **Lỗi theo ID ảnh** (dựa trên `results/round2/test_predictions.csv`, đối chiếu thủ công với `labels/test.xml` ở IoU 0,5)
  - *Bỏ sót:* `d19_042.jpg`, box `truck` (296,140)–(319,160) cao 20 px, gần ngưỡng 16 px và không có dự đoán nào trùng. Giả thuyết: vật nhỏ và xa, ít điểm ảnh, model ở mức 640 px không đủ đặc trưng để nhận ra. Một ví dụ khác là `d19_145.jpg`, box `car` cao 17 px bị bỏ sót vì cùng lý do.
  - *Nhận nhầm:* `d19_184.jpg`, dự đoán `truck` conf 0,775 tại (257,130)–(362,203) trùng IoU 0,96 với một box `car` trong nhãn test. Giả thuyết: xe này là SUV hoặc van cỡ lớn, hình dạng gần với truck, và các vòng sau tăng FP truck. Lỗi tương tự lặp lại ở `d19_037.jpg` (truck 0,77, IoU 0,86 với `car`) và `d19_084.jpg`, `d19_266.jpg`. Cũng có thể nhãn test của tôi ở ca biên pickup/van đã chọn `car` còn model nghiêng về `truck`.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 là chọn rải đều 7 đoạn ghi, mỗi đoạn 2 đến 3 ảnh. Model chọn dồn vào một số đoạn: vòng 1 lấy 6 ảnh từ R07, vòng 2 lấy 6 ảnh từ R08, và đều là ảnh có nhiều box với độ tin cậy lưng chừng (5 đến 8 box conf > 0,05), tức cảnh đông xe, vật nhỏ và xa. Ảnh vòng 0 đa dạng nhưng chưa nhắm vào chỗ model yếu.

Lưu ý: các ID lỗi ở trên tôi ghép lại từ `test_predictions.csv` (chỉ gồm dự đoán conf ≥ 0,25) với nhãn test ở IoU 0,5, nên số FN/FP có thể lệch vài box so với `metrics.json`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Chỉ có 6 box truck và 9 box pedestrian, nên AP50 của hai lớp này rất nhiễu: một box đổi kết quả có thể làm AP lệch hơn 0,1. Chênh lệch mAP50 giữa round0, round1, round2 (0,842, 0,841, 0,829) nằm trong mức nhiễu này nên tôi không kết luận được vòng sau tệ hơn hay tốt hơn. Test chỉ lấy từ ba đoạn ghi (R04, R05, R06) khác với các đoạn train, nên kết quả chỉ nói về ba bối cảnh đó.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng sau vòng 2 (model vẫn chọn thêm ảnh cho vòng 3 nhưng tôi không làm). Nếu có thêm hai giờ, tôi sẽ rà lại nhãn test và train các ca biên pickup/van, tăng số ảnh có `truck` và `pedestrian` ở vòng 0 và thử chạy một vòng 3 để xem mAP có phục hồi không.
