# PP1 — Mô hình nền và SA-LSTM

**Phụ trách:** Viên Đăng Khoa — Team Lead, MSSV 24520847.

## Notebook và thứ tự sử dụng

| Notebook | Mục đích |
| --- | --- |
| [01 — EDA](notebooks/01_EDA_va_Kiem_Dinh_Thong_Ke.ipynb) | Kiểm toán dữ liệu và kiểm định thống kê |
| [01A — EDA bổ sung](notebooks/01A_EDA_Bo_Sung_Kaggle.ipynb) | Phân tích bổ sung; có bản script tại scripts/pp01/ |
| [02 — SA-LSTM](notebooks/02_Train_SA_LSTM_Series.ipynb) | Huấn luyện các nhánh SA-LSTM |
| [03 — Non-SA và Walk-Forward](notebooks/03_Train_NonSA_Baselines_va_WalkForward.ipynb) | Mô hình nền và thực nghiệm bổ sung |
| [04 — Đánh giá](notebooks/04_Evaluate_va_Tong_Hop_Ket_Qua.ipynb) | Đọc trọng số/scaler từ 02–03; cần đủ artifact |
| [05 — Ablation](notebooks/05_Ablation_Copper_Input_Holdout.ipynb) | Đọc kết quả các PP, phân tích biến đầu vào |
| [06 — Xếp hạng và Wilcoxon](notebooks/06_Copper_Input_Method_Ranking_Wilcoxon.ipynb) | Đọc bảng chỉ số và dự báo lưu sẵn |
| [DiffLSTM bổ sung](notebooks/Copper_DiffLSTM_6FS_Holdout_5Seeds_Kaggle.ipynb) | Thực nghiệm riêng, không thay notebook chính |

## Đầu vào, môi trường và đầu ra

Dữ liệu local: [CSV dùng chung](../../data/raw/dataset_9_commodities_daily.csv); xem [danh mục dữ liệu](../../data/README.md) để kiểm tra fingerprint. Mở notebook từ gốc repo hoặc thư mục chứa notebook; chạy cell theo thứ tự. Trên Kaggle, gắn dataset chứa CSV; 01A còn dùng 9 CSV raw.

Thư viện tùy notebook: NumPy, pandas, SciPy, matplotlib, seaborn, scikit-learn, statsmodels; notebook huấn luyện/đọc trọng số cần TensorFlow, joblib. Chưa khóa phiên bản chung; dùng môi trường phù hợp với notebook và trọng số nguồn.

- [Kết quả đã lưu](../../results/pp01/): giữ tên từng gói; không coi mọi gói là cùng một lần chạy.
- Kết quả local mới: `results/pp01/runs/`; cloud giữ `/kaggle/working/`.
- [Báo cáo](../../docs/reports/pp01/) và [HTML xuất notebook](../../docs/exports/pp01/).
- [Bản lịch sử](../../archive/pp01/): tư liệu đối chiếu, không thuộc luồng chạy hiện hành.

Notebook 04 dò cả artifact lưu sẵn trong `results/pp01/` và kết quả chạy mới ở bên dưới; sẽ từ chối nếu thiếu model/scaler. Không mặc định repo đã có đủ mọi trọng số để đánh giá lại.

## Script hỗ trợ

Từ gốc repo, dùng môi trường Python phù hợp:

```powershell
python scripts/pp01/export_module1_notebook.py --output-dir <thu_muc_html_rieng>
python scripts/pp01/export_all_repo_metrics.py --output-dir <thu_muc_bang_rieng>
python scripts/pp01/01A_EDA_Bo_Sung.py
```

Script 01A thực hiện phân tích và ghi kết quả mới. Hai script xuất bảng/HTML không huấn luyện mô hình. Công cụ tùy chọn `scripts/pp01/build_metrics_workbook.mjs` cần `@oai/artifact-tool`; chưa đóng gói môi trường Node chung cho nhóm.
