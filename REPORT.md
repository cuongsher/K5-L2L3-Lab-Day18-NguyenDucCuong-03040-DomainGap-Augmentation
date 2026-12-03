# Báo cáo Day 18

Mã số: 03040
Link fork GitHub: https://github.com/cuongsher/K5-L2L3-Lab-Day18-NguyenDucCuong-03040-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): máy cá nhân, CPU Intel Core i9-13900H (không có GPU)

Công cụ AI: bài được thực hiện bằng Claude Code, gồm rà nhãn trên ảnh phóng to, thiết kế và chạy thử nghiệm, viết báo cáo. Theo người nộp, lab coach cho phép dùng AI cho toàn bài. Mọi số liệu lấy từ các lượt train thật trong `results/`. Không sửa `scripts/`.

## 1. Dữ liệu và rà nhãn

Từng ảnh trong 54 ảnh thật được mở ở độ phóng 3×, chỗ khó được cắt ra phóng khoảng 7–12× và tăng sáng.

| Tập | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 104 | 29 | 111 | 12 | 10 | 20 |
| real_train (30 ảnh) | 141 | 16 | 139 | 6 | 12 | 32 |

Lỗi gán sẵn hay gặp nhất là nắp capo của chính xe chụp ảnh bị gán thành `car`, có ảnh bị hai box chồng nhau (r047, r058, r064, r019). Lỗi thứ hai là người đi xe đạp bị gán `person` (r011, r018, r025, r031, r033, r034). Ngoài ra có biển hiệu bị gán `car` (r031), bụi cây bị gán `car` (r077) và một xe bị gán hai box (r058, r032). Các vật bị bỏ sót được thêm vào gồm hai người đứng trong bóng cây ở r027, nhóm người đi bộ ở r058 và chiếc xe đầu kéo sau bụi cây ở r053.

Trường hợp khó nhất là r029: một người dừng lại, hai chân chạm đất nhưng vẫn đứng giữa khung xe đạp. Box này bị xóa vì coi là người đi xe; nếu hiểu là "người đứng" thì phải giữ. Ở r014, dáng người cúi về trước giống đang đạp xe nhưng không thấy rõ xe, nên cũng bị xóa. Hai quyết định này có thể khác với nhãn của Coach.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 68.4

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 45.0 | 65.0 | 25.1 | 76.0 |
| synth_only | 31.4 | 48.0 | 14.9 | 99.8 |

Model chỉ học ảnh mô phỏng gần như hoàn hảo trên ảnh mô phỏng nhưng chỉ đạt 31,4 trên ảnh thật. Precision của nó vẫn cao (86,4) còn recall chỉ 28,6, nên lỗi chính là bỏ sót chứ không phải nhận nhầm.

Trong `results/synth_only_misses.jpg`, ảnh r028 bị bỏ sót 10 ô tô và 4 người: dãy xe đỗ ở xa, nhỏ và che nhau. Ảnh r026 bị bỏ sót 5 người, gồm nhóm đứng bên lề trái. Khác biệt đo được giữa hai miền là kích thước người: chiều cao trung vị của `person` là 70 pixel trong ảnh mô phỏng và 31 pixel trong `test_real`. Ảnh mô phỏng cũng thường chỉ có một hai vật tách rời, trong khi đường thật có nhiều xe chen nhau.

## 3. Quá trình thử nghiệm

Lọc ảnh mô phỏng: khi xem 24 ảnh lấy ngẫu nhiên, hơn một nửa có một xe buýt chiếm phần lớn khung hình, gần như không có ô tô. Vì vậy các lượt trộn chỉ lấy ảnh `night=0` và `min_car=1`, còn 116 ảnh, rồi chọn 50 hoặc 100 ảnh. Bộ lọc này giảm nhưng không loại hết ảnh xe buýt (`train-s-03-0073` trong `combo_synth_batch.jpg`).

| Lượt | So với | Thay đổi | AP50 thật | car | person |
|---|---|---|---:|---:|---:|
| mix50 | real_only | +50 ảnh synth | 44.9 | 67.0 | 22.8 |
| mix100 | mix50 | 100 ảnh synth | 46.6 | 70.0 | 23.3 |
| aug_simple | real_only | màu, lật, dịch, thu phóng | 49.9 | 73.8 | 26.0 |
| aug_mosaic | aug_simple | +mosaic | 49.6 | 75.9 | 23.2 |
| aug_640 | aug_simple | imgsz 640 | 56.1 | 75.5 | 36.7 |
| aug_paste | aug_simple | +30 bản sao dán người và xe | 55.5 | 73.8 | 37.3 |
| combo_640 | aug_paste | imgsz 640 | 63.1 | 79.4 | 46.8 |
| combo_long | combo_640 | 800 bước | 67.4 | 79.1 | 55.8 |
| combo_synth | combo_640 | +100 ảnh synth | 70.8 | 82.2 | 59.3 |

**mix50, mix100.** Giả thuyết: thêm ảnh mô phỏng sẽ bù số người quá ít trong tập train. Kết quả gần như không đổi (44,9 và 46,6 so với 45,0), `person` không tăng. Quyết định: chưa thêm synth nữa, xử lý việc học thuộc 30 ảnh thật trước.

**aug_simple.** Giả thuyết: biến đổi màu và hình học giúp model bớt học thuộc. AP50 tăng 4,9 điểm, chủ yếu ở `car`. Trong `aug_simple_batch.jpg`, box vẫn khớp vật sau khi lật và thu nhỏ, kể cả hai người ở r051. Quyết định: giữ làm nền.

**aug_mosaic.** Giả thuyết: ghép bốn ảnh tạo nhiều vật nhỏ hơn. AP50 không tăng (49,6) và `person` giảm. Trong `aug_mosaic_batch.jpg`, box đúng nhưng nhiều ô chỉ còn cây và mặt đường. Quyết định: bỏ mosaic.

**aug_640 và aug_paste.** Giả thuyết: `person` yếu vì vật quá nhỏ và chỉ có 16 người trong tập train. Tăng độ phân giải và dán thêm người cỡ nhỏ đều nâng `person` từ 26 lên khoảng 37. Trong `aug_paste_augmented.jpg`, người dán có cỡ hợp lý nhưng màu hơi rực và có vài người mờ đứng giữa đường. Trong `combo_synth_batch.jpg`, ở r058_c1 có người bị dán đè lên xe phía trước. Quyết định: kết hợp cả hai.

**combo_640, combo_long, combo_synth.** Hai thay đổi cộng dồn được (63,1). Từ đó, tăng số bước lên 800 thêm 4,3 điểm, còn thêm 100 ảnh synth thêm 7,7 điểm. Cùng lượng synth này hầu như vô ích ở `mix100`, nhưng có ích khi đã có thu phóng, dán vật và độ phân giải cao. Chưa thử gộp 800 bước với synth vì hết thời gian.

## 4. Kết quả và kết luận

Cấu hình đã chọn: `combo_synth` (seed 0).

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 45.0 | 65.0 | 25.1 | 54.1 | 70.6 | 76.0 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 31.4 | 48.0 | 14.9 | 28.6 | 86.4 | 99.8 |
| combo_synth | 30+100+30 | 400 | 640 | 10 | 70.8 | 82.2 | 59.3 | 70.7 | 74.0 | 99.9 |
| combo_long | 30+0+30 | 800 | 640 | 10 | 67.4 | 79.1 | 55.8 | 73.7 | 68.5 | 99.8 |
| combo_640 | 30+0+30 | 400 | 640 | 10 | 63.1 | 79.4 | 46.8 | 69.2 | 71.3 | 100.0 |
| aug_640 | 30+0+0 | 400 | 640 | 10 | 56.1 | 75.5 | 36.7 | 64.7 | 73.5 | 79.5 |
| aug_paste | 30+0+30 | 400 | 480 | 10 | 55.5 | 73.8 | 37.3 | 66.2 | 65.2 | 98.8 |
| aug_simple | 30+0+0 | 400 | 480 | 10 | 49.9 | 73.8 | 26.0 | 58.6 | 64.5 | 84.1 |
| aug_mosaic | 30+0+0 | 400 | 480 | 10 | 49.6 | 75.9 | 23.2 | 61.7 | 68.3 | 81.5 |
| mix100 | 30+100+0 | 400 | 480 | 10 | 46.6 | 70.0 | 23.3 | 55.6 | 76.3 | 99.3 |
| mix50 | 30+50+0 | 400 | 480 | 10 | 44.9 | 67.0 | 22.8 | 57.9 | 67.5 | 99.8 |

`combo_synth` đạt 70,8 AP50 trên ảnh thật, cao hơn `real_only` 25,8 điểm. `person` tăng từ 25,1 lên 59,3 và `car` từ 65,0 lên 82,2. Model vẫn bỏ sót vật nhỏ và tối: ở r015 cả 4 người trong bóng cây đều bị bỏ sót, ở r028 còn sót 5 ô tô. Với ngưỡng 0,25, `person` có 20 dự đoán sai so với 17 dự đoán đúng.

Giới hạn của bằng chứng: cả 9 thử nghiệm được so trên cùng 24 ảnh rồi lấy điểm cao nhất, nên 70,8 có thể cao hơn kết quả trên tập chấm riêng. Tập này chỉ có 29 người, mỗi người đúng hay sai làm recall của `person` đổi khoảng 3,4 điểm. Mỗi cấu hình mới chạy một seed, nên chênh lệch vài điểm, như giữa `combo_synth` và `combo_long`, chưa đủ để khẳng định cấu hình nào tốt hơn.
