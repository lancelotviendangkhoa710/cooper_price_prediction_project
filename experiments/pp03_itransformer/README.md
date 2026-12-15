# iTransformer dự báo giá Copper

Thư mục này lưu notebook chạy riêng cho FS01–FS06, kết quả 5 seed (41–45), bảng tổng hợp và báo cáo. **Sáu ZIP trong `results/pp03/archives/` là nguồn kết quả chi tiết chính thức**; các bảng CSV trong `results/pp03/tables/five_seed/` được tái tạo từ những ZIP này.

**Phụ trách:** Lê Tấn Vĩ — MSSV 24521985.

Notebook ở `notebooks/`, kết quả lưu ở `results/pp03/` tính từ gốc repo. Local tự tìm CSV trong `data/raw/` từ gốc hoặc thư mục notebook; đầu ra mới ở `results/pp03/runs/`. Kaggle/Colab giữ luồng Input/Drive. Cần TensorFlow, NumPy, pandas, matplotlib, SciPy và scikit-learn theo notebook; chưa khóa môi trường chung. Notebook K=5 fair comparison là thí nghiệm riêng.

Dùng `--output-root <thư_mục_riêng>` khi xuất bảng để đối chiếu mà không ghi đè bản chính thức.

## Trạng thái chạy

Cả sáu ZIP đều ghi trạng thái `complete`. Mỗi feature set có 120/120 lượt huấn luyện iTransformer, 12/12 baseline Naive, 132 dòng metrics, 38.049 dòng dự báo theo ngày và 120 dòng kiểm định Diebold–Mariano (DM-HAC). Tổng cộng là 720 lượt neural, 72 baseline, 792 dòng metrics và 720 dòng DM.

| Feature set | Biến đầu vào X | K | Trạng thái | ZIP kết quả |
|---|---|---:|---|---|
| FS01_CU | Copper | 1 | Hoàn tất | [FS01 ZIP](../../results/pp03/archives/iTransformer_FS01_5Seeds_4085e7f01277.zip) |
| FS02_PAPER_CU | Copper, WTI, Gold, Silver | 4 | Hoàn tất | [FS02 ZIP](../../results/pp03/archives/iTransformer_FS02_5Seeds_06e18a6553db.zip) |
| FS03_PAPER_EXO | WTI, Gold, Silver | 3 | Hoàn tất | [FS03 ZIP](../../results/pp03/archives/iTransformer_FS03_5Seeds_d9a0a45ae284.zip) |
| FS04_METALS_CU | Copper, Aluminium, Tin, Silver, Gold | 5 | Hoàn tất | [FS04 ZIP](../../results/pp03/archives/iTransformer_FS04_5Seeds_3a82eab61566.zip) |
| FS05_METALS_EXO | Aluminium, Tin, Silver, Gold | 4 | Hoàn tất | [FS05 ZIP](../../results/pp03/archives/iTransformer_FS05_5Seeds_ba9f46661575.zip) |
| FS06_WTI_CU | Copper, Aluminium, Tin, WTI | 4 | Hoàn tất | [FS06 ZIP](../../results/pp03/archives/iTransformer_FS06_5Seeds_0bdcbf893b7a.zip) |

FS03 và FS05 không đưa Copper vào X. Nhánh Residual vẫn dùng Copper quan sát tại `t−1` để khôi phục mức giá dự báo.

## Thiết kế thực nghiệm

- Dự báo Copper tại `t` từ 22 phiên quá khứ (`t−22 … t−1`), horizon 1; đầu vào mỗi mẫu có dạng `22 × K`.
- Chia dữ liệu theo thời gian, không shuffle. Validation là 10% cuối của đoạn trước test; scaler chỉ fit trên train.
- Năm seed: 41–45. Bốn tỷ lệ test: 80/20, 90/10, 92,5/7,5 và 95/5.
- Ba chiến lược: `expanding`, `rolling_756` và `recency_weighted`; hai nhánh huấn luyện riêng: Direct và Residual.
- Vì vậy, mỗi FS có `4 tỷ lệ × 3 chiến lược × 2 nhánh × 5 seed = 120` lượt neural. Naive được tính một lần cho mỗi cấu hình chia, tổng cộng 12 baseline/FS.
- Mô hình: lookback 22; inverted embedding 48; hai encoder, mỗi encoder 4 attention head (key dimension 12), FFN 96 → 48; head Flatten → Dense(32, GELU) → Dropout(0,1) → Dense(1, linear). Huấn luyện bằng Adam, learning rate 0,0003, clipnorm 1,0, MSE, batch size 64, tối đa 65 epoch và EarlyStopping patience 9.

## Kết quả MAE

MAE tính trên giá Copper thang gốc. Direct và Residual là trung bình 60 lượt mỗi nhánh trong từng FS (12 cấu hình × 5 seed); Naive là trung bình 12 cấu hình. “Residual thắng Naive” đếm số lượt seed–cấu hình Residual có MAE thấp hơn baseline tương ứng.

| FS | Direct MAE | Residual MAE | Naive MAE | Residual thắng Naive |
|---|---:|---:|---:|---:|
| FS01 | 1,518896 | 0,073989 | 0,073498 | 23/60 |
| FS02 | 1,400761 | 0,077296 | 0,073498 | 7/60 |
| FS03 | 1,484225 | 0,077026 | 0,073498 | 4/60 |
| FS04 | 1,489792 | 0,074665 | 0,073498 | 14/60 |
| FS05 | 1,476126 | 0,074533 | 0,073498 | 14/60 |
| FS06* | 1,225048 | 0,079050 | 0,073498 | 16/60 |

FS01–FS05 có cùng fingerprint dữ liệu SHA-256 `a761a9082de36ad8724597ff1518e24bbf1a61676bd3164676e7f4218d275d83`. Gộp mô tả trên nhóm dữ liệu chung này cho MAE Direct **1,473960**, Residual **0,075502** và Naive **0,073498**; Residual thắng Naive **62/300** lượt (20,7%). Residual giảm MAE rõ so với Direct nhưng trung bình vẫn cao hơn Naive 2,73%.

*FS06 dùng fingerprint khác (`9580ede12d474c8f990556842d551dac176b3c16b2d6a4bffb7dc41dd54bf600`), nên báo cáo riêng, không gộp để xếp hạng với FS01–FS05. Trên FS06, Residual MAE cao hơn Naive trung bình 7,55% và thắng ở 16/60 lượt.

Các số trên là thống kê mô tả; kết quả DM-HAC theo từng cấu hình và seed được cung cấp riêng, không suy rộng một kiểm định đơn lẻ thành kết luận tổng quát.

## Metrics và kết quả chi tiết

Mỗi ZIP chứa `metrics_by_seed.csv` (MAE, RMSE, MSE, MAPE, R², Directional Accuracy và thông tin run), `metrics_mean_std.csv`, `raw_predictions.csv`, predictions/metrics seed 42, `dm_vs_naive_by_seed.csv` (DM-HAC L1/L2 và p-value), bảng DM mô tả, `data_quality.csv`, lịch sử huấn luyện, cấu hình, trạng thái chạy và hình dự báo.

Các bảng gộp toàn bộ sáu FS:

- [Metrics theo seed và cấu hình — 792 dòng](../../results/pp03/tables/five_seed/metrics_by_seed_all_fs.csv)
- [Metrics mean/std](../../results/pp03/tables/five_seed/metrics_mean_std_all_fs.csv)
- [DM-HAC theo seed và cấu hình — 720 dòng](../../results/pp03/tables/five_seed/dm_vs_naive_by_seed_all_fs.csv)
- [Tổng hợp MAE theo FS](../../results/pp03/tables/five_seed/feature_set_summary_all_fs.csv)
- [Tổng hợp benchmark cùng fingerprint FS01–FS05 và FS06 riêng](../../results/pp03/tables/five_seed/benchmark_summary.csv)
- [Trạng thái và kiểm tra từng ZIP](../../results/pp03/tables/five_seed/run_status.csv)
- [Bảng MAE theo từng job](../../results/pp03/tables/five_seed/job_mae_seed41_45.csv)
- [Bảng metrics chi tiết theo FS](../../results/pp03/tables/five_seed)
- [Biểu đồ MAE FS01–FS05](../../results/pp03/figures/five_seed/mean_mae_by_feature_set_fs01_fs05.png)

Raw predictions và histories đầy đủ nằm trong ZIP tương ứng; không gộp chúng vào CSV để tránh lưu trùng dung lượng lớn.

## Notebook và tài liệu

Các notebook bên dưới được cấu hình cho một FS, chạy seeds 41–45 và có thể tiếp tục từ checkpoint ZIP. Cell outputs đã được xóa để tránh giữ lại log cũ; hãy dùng ZIP và CSV ở trên làm kết quả lưu chính thức:

- [Notebook FS01](notebooks/itransformer-fs01-cu-kaggle-final.ipynb)
- [Notebook FS02](notebooks/itransformer-fs02-paper-cu-kaggle-final.ipynb)
- [Notebook FS03](notebooks/itransformer-fs03-paper-exo-kaggle-final.ipynb)
- [Notebook FS04](notebooks/itransformer-fs04-metals-cu-kaggle-final.ipynb)
- [Notebook FS05](notebooks/itransformer-fs05-metals-exo-kaggle-final.ipynb)
- [Notebook FS06](notebooks/itransformer-fs06-wti-cu-kaggle-final.ipynb)

Notebook so sánh iTransformer–SA-LSTM K=5 là thí nghiệm riêng: [iTransformer_vs_SA_LSTM_K5_Fair_FINAL_Colab.ipynb](notebooks/iTransformer_vs_SA_LSTM_K5_Fair_FINAL_Colab.ipynb).

- [Báo cáo thực nghiệm](../../docs/reports/pp03/BAO_CAO_THUC_NGHIEM_ITRANSFORMER.md)
- [Nhận xét kết quả 5 seed](../../docs/reports/pp03/NHAN_XET_iTransformer_5SEEDS.md)
- [Mô tả input, output và kiến trúc](../../docs/reports/pp03/MO_TA_INPUT_OUTPUT_VA_KIEN_TRUC.md)
- [Nhận xét pipeline và input/output](../../docs/reports/pp03/Nhan_xet_iTransformer_Pipeline_Input_Output.md)

## Tạo lại bảng tổng hợp

Từ thư mục gốc repo, chạy:

```powershell
python scripts/pp03/export_fiveseed_results.py
```

Script kiểm tra tính toàn vẹn sáu ZIP, đối chiếu số lượt chạy, các metric, DM-HAC và độ dài raw predictions, rồi tái tạo bảng/biểu đồ tổng hợp. Script không huấn luyện lại mô hình.
