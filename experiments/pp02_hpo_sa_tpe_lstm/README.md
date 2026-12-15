# PP2 — Tối ưu SA/TPE-LSTM

**Phụ trách:** Nguyễn Thành Công — Project Manager (PM), MSSV 24520233.

## Notebook chính

| Feature set | Notebook |
| --- | --- |
| FS01 | [fs01-tpe-lstm.ipynb](notebooks/fs01/fs01-tpe-lstm.ipynb) |
| FS02 | [fs02-tpe-lstm.ipynb](notebooks/fs02/fs02-tpe-lstm.ipynb) |
| FS03 | [fs03-tpe-lstm.ipynb](notebooks/fs03/fs03-tpe-lstm.ipynb) |
| FS04 | [fs04-tpe-lstm.ipynb](notebooks/fs04/fs04-tpe-lstm.ipynb) |
| FS05 | [fs05-tpe-lstm.ipynb](notebooks/fs05/fs05-tpe-lstm.ipynb) |
| FS06 | [fs06-tpe-lstm.ipynb](notebooks/fs06/fs06-tpe-lstm.ipynb) |

Notebook có đối chứng SA-LSTM và nhánh tối ưu TPE, Direct/Residual. Phạm vi split, seed và chiến lược nằm trong cấu hình từng notebook; giữ nguyên khi tái lập kết quả.

## Cách chạy

1. Mở notebook FS từ gốc repo hoặc thư mục chứa notebook.
2. Local tự chọn [CSV dùng chung](../../data/raw/dataset_9_commodities_daily.csv). `CSV_PATH` được ưu tiên nếu chỉ định; Kaggle/Colab vẫn dùng cơ chế Input/upload hiện có.
3. Dùng TensorFlow, NumPy, pandas, SciPy, scikit-learn, matplotlib và các thư viện tối ưu khai báo trong notebook. Kiểm tra cell cài đặt trước Run All; chưa khóa phiên bản chung.
4. Đầu ra local mới ở `results/pp02/runs/`, bên dưới có nhóm feature set/cấu hình. Cloud giữ thư mục Kaggle/Colab.

## Kết quả và bản bổ sung

[Kết quả đã lưu](../../results/pp02/) giữ cây con `fs01/` đến `fs06/`, gồm CSV, tài nguyên HTML và ZIP LFS. Chạy `git lfs pull` trước khi giải nén. Tổng hợp từ `metrics_by_run.csv` của từng lần chạy, ghi rõ split/strategy/objective/seed.

[DiffLSTM ở PP2](notebooks/Copper_DiffLSTM_6FS_Holdout_5Seeds_Kaggle.ipynb) khác nội dung [bản tại PP1](../pp01_baselines_sa_lstm/notebooks/Copper_DiffLSTM_6FS_Holdout_5Seeds_Kaggle.ipynb); cả hai giữ riêng theo nguồn cũ. Không coi đây là notebook trùng hoàn toàn hoặc thay thế benchmark SA/TPE-LSTM.
