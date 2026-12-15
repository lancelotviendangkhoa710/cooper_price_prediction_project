# PP5 — Hybrid ARIMA–GRU

**Phụ trách:** Phan Ngọc Đức Huy — MSSV 24520695.

[Notebook chính](notebooks/copper_hybrid_arima_gru_huy.ipynb) kết hợp ARIMA trên Copper với GRU học phần dư, cùng đối chứng Naive, ARIMA và GRU Direct. Phạm vi Holdout/Walk-Forward, FS01–FS06, split và seed nằm trong cấu hình notebook.

## Đầu vào và môi trường

Local tự dùng [CSV raw](../../data/raw/dataset_9_commodities_daily.csv) từ gốc repo hoặc thư mục notebook. Trên Kaggle, gắn dataset 9 hàng hóa và chọn GPU trước Run All.

Thư viện: TensorFlow, pmdarima, statsmodels, NumPy, pandas, SciPy, scikit-learn và matplotlib. Cell đầu có thể cài pmdarima khi thiếu; chưa khóa phiên bản chung. Nếu thiếu TensorFlow, notebook có nhánh Ridge thay thế: kết quả này không được trình bày là GRU.

## Đầu ra và báo cáo

- Kết quả local mới: `results/pp05/runs/t003/`; Kaggle giữ `/kaggle/working/t003`.
- [Kết quả lưu sẵn](../../results/pp05/): giữ tên CSV và biểu đồ gốc.
- [Báo cáo thực nghiệm](../../results/pp05/hybrid_arima_gru_summary_report.md).

Kiểm tra `QUICK`, seed và giao thức trước khi chạy. Chuyển thư mục không phải một lần xác minh lại chất lượng mô hình. FS03/FS05 không dùng Copper trong X của GRU nhưng vẫn dùng lịch sử Copper ở nhánh ARIMA.
