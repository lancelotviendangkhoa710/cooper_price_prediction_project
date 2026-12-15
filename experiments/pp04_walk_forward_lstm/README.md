# PP4 — Rolling & Expanding Walk-Forward LSTM

**Phụ trách:** Lê Anh Quân — MSSV 24521430.

## Mã nguồn và kết quả

- [Notebook chính](notebooks/copper_rolling_expanding_quan.ipynb): Walk-Forward Expanding/Rolling, đối chứng Static Train-Only/Train+Val và Naive; Direct/Residual, FS01–FS06.
- [Notebook 80/20 bổ sung](notebooks/phase2d_80_20_kaggle_gpu.ipynb): thực nghiệm đa seed theo giao thức trong notebook.
- [Báo cáo](../../results/pp04/rolling_expanding_summary_report.md).
- [Bảng chỉ số](../../results/pp04/metrics/), [dự báo](../../results/pp04/predictions/), [biểu đồ](../../results/pp04/figures/).
- [Kiểm thử có sẵn](../../tests/pp04/test_rolling_expanding.py).

## Chạy notebook

Dùng TensorFlow, NumPy, pandas, matplotlib, SciPy và scikit-learn; chưa khóa phiên bản chung. Mở từ gốc repo hoặc thư mục notebook. Local tự tìm [CSV dùng chung](../../data/raw/dataset_9_commodities_daily.csv); Kaggle/Colab giữ cơ chế đọc Input tương ứng.

Chọn `QUICK_MODE` hoặc `FULL_RESEARCH_MODE` trước khi chạy. Kết quả local mới ghi vào `results/pp04/runs/`. Kết quả lưu sẵn ở `results/pp04/` được giữ riêng; cell biểu đồ có thể đọc bản lưu nếu chưa có kết quả mới. Output nhúng là kết quả chạy trước, không phải xác nhận đã huấn luyện lại sau khi chuyển thư mục.

## Kiểm thử

Từ gốc repo:

```powershell
python tests/pp04/test_rolling_expanding.py
```

Kiểm tra cấu trúc/cú pháp notebook, thành phần cần có, bất biến chia Walk-Forward chống leakage và dữ liệu 2.710 phiên. Không huấn luyện TensorFlow trong bộ kiểm thử.
