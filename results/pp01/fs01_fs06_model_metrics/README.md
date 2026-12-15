# Tổng hợp metrics FS01–FS06

- Phạm vi: 2,355 dòng kết quả chuẩn hóa từ PP1–PP5; giữ từng seed và từng cấu hình ratio/scheme.
- Đã loại toàn bộ kết quả có `protocol = walk_forward`. Các đối chứng Static Holdout của PP4 vẫn được giữ.
- Cấu hình Residual tốt nhất tại 90/10 Expanding: **PP1 GRU Residual — FS04**, MAE trung bình **0.07695** (1 seed).
- Model Residual phủ đủ 6 FS tốt nhất theo MAE trung bình qua FS: **PP1 LSTM Residual**, MAE **0.07700**, best FS **FS03**.
- `Diff-LSTM` so với LSTM Residual cùng fixed HP: cải thiện **2/6 FS**, thắng **10/30** cặp seed×FS; MAE tổng thể thay đổi **-3.40%** (dương là tốt hơn).
- Xếp hạng chính tách `direct` và `residual`, chỉ dùng các kết quả không thuộc Walk-Forward.
- `iTransformer` FS01–FS05 chỉ có MAE trong log notebook; RMSE/MAPE/R²/DA để trống. FS06 có đủ metrics từ archive hoàn chỉnh.
- Baseline deterministic dùng seed `shared`. ARIMA/Naive không gắn feature set trong nguồn được quy về FS01 vì chỉ dùng chuỗi Copper.

## Tệp xuất

- `all_metrics_by_seed.csv`: toàn bộ metrics chi tiết theo seed.
- `ranking_90_expanding_by_fs.csv`: xếp hạng model trong từng FS.
- `model_ranking_90_expanding.csv`: xếp hạng model theo MAE trung bình qua các FS.
- `metric_coverage.csv`: kiểm tra độ phủ metric theo model và FS.
- `diff_lstm_comparison.csv`: đối chiếu paired Diff-LSTM với LSTM Residual cùng fixed HP.
