# Báo cáo tác động của lịch sử giá Copper và xếp hạng phương pháp

## Phạm vi và nguồn dữ liệu

Báo cáo sử dụng hai nguồn trong repo:

- `offical-notebooks/03_nonsa_artifacts/nonsa_holdout_predictions.csv`: chuỗi dự báo theo ngày để kiểm định tác động của kênh Copper bằng Diebold–Mariano.
- `outputs/fs01_fs06_model_metrics/all_metrics_by_seed.csv`: metrics theo seed để xếp hạng phương pháp và kiểm định Wilcoxon ở câu 2.

Phạm vi chỉ gồm Holdout, không gồm Walk-Forward. Metric chính là MAE trên thang giá gốc, vì vậy giá trị thấp hơn thể hiện dự báo chính xác hơn.

Các feature set được phân nhóm như sau:

| Nhóm | Feature set | Biến đầu vào |
| --- | --- | --- |
| Có lịch sử Copper | FS01 | Copper |
| Có lịch sử Copper | FS02 | Copper, WTI, Gold, Silver |
| Không có Copper trong tensor | FS03 | WTI, Gold, Silver |
| Có lịch sử Copper | FS04 | Copper, Aluminium, Tin, Silver, Gold |
| Không có Copper trong tensor | FS05 | Aluminium, Tin, Silver, Gold |
| Có lịch sử Copper | FS06 | Copper, Aluminium, Tin, WTI |

FS02–FS03 và FS04–FS05 là hai cặp ablation chỉ khác nhau ở việc có đưa lịch sử Copper vào tensor hay không. Riêng nhánh Residual vẫn sử dụng `Copper(t−1)` làm giá cơ sở bên ngoài tensor, nên lập luận về việc bài báo bỏ lịch sử Copper được đánh giá chủ yếu trên nhánh Direct.

## 1. Đánh giá quyết định bỏ lịch sử Copper của bài báo gốc

FS03 là bộ biến của bài báo gồm WTI, Gold và Silver. FS02 giữ nguyên ba biến này và bổ sung lịch sử Copper. Vì vậy, FS02–FS03 là đối chứng trực tiếp nhất cho quyết định thiết kế của bài báo.

### Kiểm định phù hợp cho dự báo chuỗi thời gian

Wilcoxon trên các MAE tổng hợp theo cấu hình không phải kiểm định chính cho câu hỏi hai mô hình dự báo có độ chính xác khác nhau hay không. Các dự báo theo ngày có thứ tự thời gian và loss differential có thể tự tương quan. Vì vậy, phần này dùng **Diebold–Mariano với phương sai Newey–West HAC**.

Với mỗi model, split và strategy, hai chuỗi dự báo được ghép đúng timestamp. Loss differential được định nghĩa:

`d_t = |e_without,t| − |e_with,t|`

`d_t > 0` nghĩa là cấu hình có Copper có absolute error thấp hơn. Kiểm định DM hai phía đánh giá giả thuyết `E[d_t] = 0`. Bandwidth Newey–West được chọn bằng `floor(4 × (T/100)^(2/9))`, dùng Bartlett weights và hiệu chỉnh Harvey–Leybourne–Newbold cho dự báo một bước. P-value được hiệu chỉnh Holm trên toàn bộ 48 phép kiểm định.

Dữ liệu gồm hai model Direct có prediction-level đầy đủ là LSTM và GRU, bốn tỷ lệ train và ba strategy. Mỗi cặp feature set có 24 cấu hình.

| So sánh | MAE có Copper | MAE không Copper | Giảm MAE từ trung bình | Có Copper tốt hơn | DM có ý nghĩa theo hướng có Copper tốt hơn | DM có ý nghĩa theo hướng ngược lại |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FS02 so với FS03 | **0.601430** | 0.802182 | **25.03%** | **19/24** | **17/24** | 3/24 |
| FS04 so với FS05 | **0.565560** | 0.712099 | **20.58%** | **18/24** | **14/24** | 3/24 |

Chi tiết cho đúng cặp feature set của bài báo:

| Model Direct | Cấu hình có Copper tốt hơn | DM-HAC có ý nghĩa sau Holm | MAE FS02 | MAE FS03 | Giảm MAE từ trung bình |
| --- | ---: | ---: | ---: | ---: | ---: |
| GRU | **10/12** | **9/12** | **0.376071** | 0.544838 | 30.98% |
| LSTM | **9/12** | **8/12** | **0.826789** | 1.059527 | 21.97% |

### Kết luận cho thiết kế của bài báo

Việc bài báo loại hoàn toàn lịch sử giá Copper khỏi tensor đầu vào là thiếu hợp lý về mặt thiết kế thực nghiệm. Trên đúng nhóm biến của bài báo, FS02 giảm MAE trung bình 25.03% so với FS03. Cấu hình có Copper tốt hơn trong 19/24 trường hợp; 17/24 trường hợp vẫn có ý nghĩa sau kiểm định DM-HAC và hiệu chỉnh Holm trên 48 phép thử. Kết quả cho thấy bài báo đã bỏ qua một tín hiệu tự hồi quy quan trọng mà không cung cấp đối chứng prediction-level cần thiết.

Kết luận này không có nghĩa Copper luôn cải thiện mọi cấu hình. Trong cặp FS02–FS03 vẫn có năm cấu hình mà FS03 có MAE thấp hơn, trong đó ba cấu hình khác biệt có ý nghĩa theo hướng ngược lại. Cách diễn đạt phù hợp là:

- Không hợp lý khi loại Copper mặc định mà không thực hiện ablation.
- Bằng chứng mạnh nhất nằm ở cặp FS02–FS03, tức thiết kế của bài báo so với cùng thiết kế có thêm lịch sử Copper, và được xác nhận trên chuỗi loss theo timestamp bằng DM-HAC.
- Không nên khẳng định việc thêm Copper luôn tốt trong mọi feature set và mọi kiến trúc.

## 2. Phương pháp tốt nhất trên các feature set có Copper

Phần này chỉ xét FS01, FS02, FS04 và FS06. Panel cân bằng gồm:

- 8 phương pháp có đủ 5 seed.
- 6 tổ hợp split–strategy chung.
- 4 feature set có Copper.
- 24 cấu hình sau khi lấy MAE trung bình qua 5 seed.

Tám phương pháp gồm SA-LSTM Direct/Residual, TPE-LSTM Direct/Residual, iTransformer Direct/Residual, GRU Direct và Hybrid ARIMA-GRU.

### Xếp hạng mô tả

| Hạng | Phương pháp | MAE trung bình | Trung vị MAE | Hạng trung bình | Số cấu hình tốt nhất |
| ---: | --- | ---: | ---: | ---: | ---: |
| **1** | **PP3 iTransformer Residual** | **0.077976** | 0.077066 | **2.125** | **12/24** |
| 2 | PP5 Hybrid ARIMA-GRU | 0.078643 | 0.077907 | 2.500 | 3/24 |
| 3 | PP2 TPE-LSTM Residual | 0.078743 | 0.078931 | 2.708 | 4/24 |
| 4 | PP2 SA-LSTM Residual | 0.081705 | 0.078234 | 2.667 | 5/24 |
| 5 | PP5 GRU Direct | 0.310902 | 0.306020 | 5.417 | 0/24 |
| 6 | PP2 TPE-LSTM Direct | 0.457048 | 0.450115 | 6.167 | 0/24 |
| 7 | PP2 SA-LSTM Direct | 0.515551 | 0.492418 | 6.417 | 0/24 |
| 8 | PP3 iTransformer Direct | 1.388134 | 1.365422 | 8.000 | 0/24 |

Trên 120 lượt seed×cấu hình trước khi gộp seed, iTransformer Residual đứng đầu 48 lượt.

### Wilcoxon của iTransformer Residual

Kiểm định Wilcoxon signed-rank được thực hiện hai phía trên 24 cặp MAE theo cùng feature set, split và strategy. P-value được hiệu chỉnh Holm cho bảy phép so sánh.

| Đối thủ | Thắng–thua | Mức giảm MAE của iTransformer | p Holm | Kết luận ở mức 5% |
| --- | ---: | ---: | ---: | --- |
| PP2 SA-LSTM Residual | **16–8** | 4.56% | **0.0451** | iTransformer thắng có ý nghĩa |
| PP5 Hybrid ARIMA-GRU | **16–8** | 0.85% | 0.1575 | Chưa có khác biệt có ý nghĩa |
| PP2 TPE-LSTM Residual | **13–11** | 0.97% | 0.1688 | Chưa có khác biệt có ý nghĩa |
| Mỗi phương pháp Direct | **24–0** | 74.92%–94.38% | **< 0.000001** | iTransformer thắng rõ ràng |

iTransformer Residual dẫn đầu theo MAE trung bình, hạng trung bình và số cấu hình thắng. Tuy nhiên, Wilcoxon chưa chứng minh phương pháp này vượt trội rõ ràng so với Hybrid ARIMA-GRU và TPE-LSTM Residual. Vì vậy, kết luận phù hợp là **iTransformer Residual dẫn đầu thực nghiệm**, không phải **tốt nhất tuyệt đối**.

### Phương pháp dẫn đầu theo từng feature set

| Feature set | Phương pháp có MAE trung bình thấp nhất | MAE |
| --- | --- | ---: |
| FS01 | PP2 SA-LSTM Residual | 0.075174 |
| FS02 | PP3 iTransformer Residual | 0.078983 |
| FS04 | PP3 iTransformer Residual | 0.075670 |
| FS06 | PP2 SA-LSTM Residual | 0.075681 |

## 3. Phân tích độ nhạy khi đưa các phương pháp PP1 vào

Các phương pháp PP1 GRU/LSTM/Ridge chỉ có seed 42 trên toàn bộ sáu cấu hình chung. Khi hạ panel về seed 42 để đưa các phương pháp này vào, iTransformer Residual vẫn có MAE trung bình thấp nhất (`0.074921`) và đứng đầu 9/24 cấu hình.

Tuy nhiên, iTransformer Residual không khác có ý nghĩa so với:

- PP1 LSTM Residual: thắng–thua 12–12, Wilcoxon `p = 0.345`.
- PP1 GRU Residual: thắng–thua 14–10, Wilcoxon `p = 0.705`.

Phân tích độ nhạy này củng cố kết luận rằng iTransformer Residual là phương pháp dẫn đầu về mô tả, nhưng chưa đủ bằng chứng để tuyên bố thắng tuyệt đối nhóm Residual mạnh nhất.

## 4. Giới hạn diễn giải

- Ở câu 1, các split test lồng nhau nên 48 kiểm định DM không phải 48 thí nghiệm độc lập. Holm kiểm soát multiplicity nhưng không loại bỏ hoàn toàn sự phụ thuộc giữa các split.
- DM-HAC kiểm định trung bình loss differential theo thời gian, không chứng minh quan hệ nhân quả của riêng biến Copper.
- Ở câu 2, Wilcoxon đánh giá tính nhất quán của chênh lệch MAE theo cấu hình, không kiểm định chuỗi error theo timestamp.
- So sánh chính dùng giao các cấu hình có đủ dữ liệu để tránh phương pháp có nhiều lượt chạy hơn được lợi trong xếp hạng.
- Nếu cần độ bền cao hơn cho câu 1, có thể bổ sung stationary/block bootstrap trên loss differential; đây là kiểm tra độ nhạy, không thay thế DM-HAC chính.

## 5. Tái lập kết quả

Notebook `offical-notebooks/06_Copper_Input_Method_Ranking_Wilcoxon.ipynb` đọc prediction-level data để chạy DM-HAC cho câu 1; sau đó đọc bảng metrics tổng hợp để xếp hạng và chạy Wilcoxon exact signed-rank cho câu 2. Các p-value multiple-comparison được hiệu chỉnh Holm và các kết quả chính được khóa bằng assertion.
