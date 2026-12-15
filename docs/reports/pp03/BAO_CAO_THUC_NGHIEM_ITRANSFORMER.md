# Báo cáo thực nghiệm iTransformer dự báo giá Copper

## 1. Tóm tắt

Kết quả được tổng hợp từ sáu ZIP 5 seed (41–45). Cả sáu run đều hoàn tất 120/120 lượt iTransformer và 12/12 baseline Naive, không còn job thiếu. Mỗi ZIP có 132 dòng metrics, 38.049 dòng dự báo và 120 phép DM-HAC.

FS01–FS05 dùng cùng fingerprint dữ liệu. Nhóm này có MAE trung bình Direct 1,473960, Residual 0,075502 và Naive 0,073498. Residual thắng Naive ở 62/300 lượt seed–cấu hình. FS06 dùng fingerprint khác nên được báo cáo riêng: Direct 1,225048, Residual 0,079050, Naive 0,073498; Residual thắng 16/60 lượt.

## 2. Dữ liệu và phạm vi

Dữ liệu trong cấu hình chạy là `dataset_9_commodities_daily.csv`, 2.710 phiên từ 13/01/2016 đến 13/11/2026. FS01–FS05 có SHA-256 `a761a9082de36ad8724597ff1518e24bbf1a61676bd3164676e7f4218d275d83`; FS06 có SHA-256 `9580ede12d474c8f990556842d551dac176b3c16b2d6a4bffb7dc41dd54bf600`. Vì fingerprint FS06 khác, kết quả FS06 không được gộp vào trung bình/xếp hạng FS01–FS05. Dataset CSV không được lưu trong repository.

Mỗi mẫu dùng các phiên `t−22 … t−1` để dự báo Copper ở `t`. Dữ liệu chia theo thời gian, không shuffle; validation lấy 10% cuối của đoạn trước test; scaler fit trên train. Bốn tỷ lệ test là 80%, 90%, 92,5% và 95%; các chiến lược là `expanding`, `rolling_756` và `recency_weighted`.

## 3. Feature set

| FS | Biến đầu vào X | K |
|---|---|---:|
| FS01_CU | Copper | 1 |
| FS02_PAPER_CU | Copper, WTI, Gold, Silver | 4 |
| FS03_PAPER_EXO | WTI, Gold, Silver | 3 |
| FS04_METALS_CU | Copper, Aluminium, Tin, Silver, Gold | 5 |
| FS05_METALS_EXO | Aluminium, Tin, Silver, Gold | 4 |
| FS06_WTI_CU | Copper, Aluminium, Tin, WTI | 4 |

FS03 và FS05 không có Copper trong tensor X. Ở nhánh Residual, Copper tại `t−1` vẫn được dùng để khôi phục dự báo mức giá.

## 4. Cấu hình mô hình và huấn luyện

Lookback 22, horizon 1, inverted embedding 48; hai encoder, mỗi encoder có 4 attention head (key dimension 12) và FFN Dense(96, GELU) → Dense(48). Prediction head là Flatten → Dense(32, GELU) → Dropout(0,1) → Dense(1, linear).

Mỗi FS chạy năm seed (41–45), hai nhánh Direct/Residual, bốn tỷ lệ và ba chiến lược: 120 lượt neural. Mỗi cấu hình tỷ lệ–chiến lược có một baseline Naive, tổng 12 baseline/FS. Optimizer Adam dùng learning rate 0,0003 và clipnorm 1,0; loss MSE, batch size 64, tối đa 65 epochs, EarlyStopping patience 9.

## 5. Kết quả trên cùng fingerprint FS01–FS05

MAE Direct/Residual là trung bình 60 lượt mỗi nhánh (12 cấu hình × 5 seed); Naive là trung bình 12 cấu hình. “Residual thắng Naive” là số lượt có MAE Residual thấp hơn Naive trên cùng cấu hình.

| FS | Direct MAE | Residual MAE | Naive MAE | Residual thắng Naive |
|---|---:|---:|---:|---:|
| FS01_CU | 1,518896 | 0,073989 | 0,073498 | 23/60 |
| FS02_PAPER_CU | 1,400761 | 0,077296 | 0,073498 | 7/60 |
| FS03_PAPER_EXO | 1,484225 | 0,077026 | 0,073498 | 4/60 |
| FS04_METALS_CU | 1,489792 | 0,074665 | 0,073498 | 14/60 |
| FS05_METALS_EXO | 1,476126 | 0,074533 | 0,073498 | 14/60 |

Trên toàn bộ 300 lượt của năm FS, MAE Direct trung bình là 1,473960, Residual 0,075502 và Naive 0,073498. Residual giảm MAE khoảng 94,88% so với Direct, nhưng vẫn cao hơn Naive khoảng 2,73% và chỉ thắng baseline ở 62/300 lượt (20,7%). Do đó, kết quả cho thấy Residual cải thiện lớn so với Direct nhưng chưa vượt Naive một cách ổn định.

## 6. Kết quả FS06 trên fingerprint riêng

| FS | Direct MAE | Residual MAE | Naive MAE | Residual thắng Naive |
|---|---:|---:|---:|---:|
| FS06_WTI_CU | 1,225048 | 0,079050 | 0,073498 | 16/60 |

Residual trên FS06 cao hơn Naive khoảng 7,55% theo MAE trung bình. Vì dữ liệu có fingerprint riêng, không so sánh trực tiếp con số FS06 với thứ hạng FS01–FS05.

## 7. Metrics và kiểm định

ZIP cung cấp MAE, RMSE, MSE, MAPE, R², Directional Accuracy, metric baseline/skill, raw predictions, histories và thông tin scaler/split. `dm_vs_naive_by_seed.csv` chứa DM-HAC cho sai số L1 và L2 cùng p-value theo từng cấu hình, nhánh và seed. Đây là các phép so sánh nhiều cấu hình; diễn giải p-value cần tính đến phạm vi kiểm định, không suy rộng một kết quả riêng lẻ thành kết luận chung.

- [Metrics theo seed, đủ sáu FS](../../../results/pp03/tables/five_seed/metrics_by_seed_all_fs.csv)
- [DM-HAC theo seed, đủ sáu FS](../../../results/pp03/tables/five_seed/dm_vs_naive_by_seed_all_fs.csv)
- [Tổng hợp MAE](../../../results/pp03/tables/five_seed/feature_set_summary_all_fs.csv)
- [Tổng hợp benchmark theo fingerprint](../../../results/pp03/tables/five_seed/benchmark_summary.csv)
- [Trạng thái và kiểm tra ZIP](../../../results/pp03/tables/five_seed/run_status.csv)
- [Sáu ZIP có raw predictions và histories](../../../results/pp03/archives)

## 8. Kết luận

Trong FS01–FS05, Direct yếu hơn rõ so với Naive. Residual là cách biểu diễn mục tiêu phù hợp hơn Direct cho bài toán này, nhưng MAE trung bình vẫn nhỉnh hơn Naive và số lần thắng theo cấu hình còn thấp. Các bảng, hình và file chi tiết có thể tái tạo từ sáu ZIP bằng `python scripts/export_fiveseed_results.py`; thao tác này chỉ tổng hợp kết quả đã lưu, không train lại.
