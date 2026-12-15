# Chuẩn bị dữ liệu hàng hóa

[extract_data.ipynb](extract_data.ipynb) đọc 9 CSV từ [data/raw](../../data/raw/), đồng bộ ngày và ghi vào [data/processed](../../data/processed/).

Mở từ gốc repo hoặc thư mục notebook, dùng NumPy, pandas, matplotlib và seaborn. Notebook tự tìm repo qua thư mục cha. Kiểm tra `START_DATE`, `END_DATE`, `MAX_FFILL` và quy tắc làm sạch trước khi chạy.

Đầu ra gồm `dataset_9_commodities_daily.csv`, `13-11-2026_correlation_summary.csv` và `13-11-2026_data_coverage.csv`. Chạy lại có thể ghi đè dữ liệu xử lý; lưu fingerprint và so sánh trước khi thay bản chuẩn. Không tự thay bản raw mà notebook thực nghiệm đang khóa hash.

Xem [danh mục dữ liệu](../../data/README.md) để đối chiếu nguồn và các bản CSV.
