# Nhận xét kết quả iTransformer — sáu FS, năm seed

## Phạm vi

Kết quả lấy trực tiếp từ ZIP của FS01–FS06. Mỗi ZIP ghi hoàn tất 120 lượt neural (hai nhánh × 12 cấu hình × 5 seed) và 12 baseline Naive. Các bảng full metrics, raw predictions, histories và DM-HAC được giữ trong ZIP; CSV gộp được tạo từ chính các file đó.

FS01–FS05 dùng cùng fingerprint `a761a9082de36ad8724597ff1518e24bbf1a61676bd3164676e7f4218d275d83`. FS06 dùng fingerprint `9580ede12d474c8f990556842d551dac176b3c16b2d6a4bffb7dc41dd54bf600`, vì vậy FS06 được phân tích riêng.

## MAE trung bình

MAE được tính trên thang giá Copper gốc. Neural MAE mỗi FS là trung bình 60 lượt mỗi nhánh; Naive là trung bình 12 cấu hình.

| FS | Direct | Residual | Naive | Residual thắng Naive |
|---|---:|---:|---:|---:|
| FS01 | 1,518896 | 0,073989 | 0,073498 | 23/60 |
| FS02 | 1,400761 | 0,077296 | 0,073498 | 7/60 |
| FS03 | 1,484225 | 0,077026 | 0,073498 | 4/60 |
| FS04 | 1,489792 | 0,074665 | 0,073498 | 14/60 |
| FS05 | 1,476126 | 0,074533 | 0,073498 | 14/60 |
| FS06* | 1,225048 | 0,079050 | 0,073498 | 16/60 |

Trên nhóm fingerprint chung FS01–FS05, Direct trung bình đạt 1,473960, Residual 0,075502 và Naive 0,073498. Residual giảm MAE khoảng 94,88% so với Direct, nhưng cao hơn Naive trung bình 2,73%; Residual thắng ở 62/300 lượt seed–cấu hình. FS06 cũng có Residual MAE cao hơn Naive khoảng 7,55%, nhưng không gộp FS06 vào nhóm chung do fingerprint dữ liệu khác.

## Diễn giải

- Mô hình Direct khó cải thiện dự báo mức giá Copper so với việc dùng giá gần nhất.
- Residual giúp giảm mạnh lỗi so với Direct, nhưng kết quả trung bình vẫn chưa vượt Naive.
- FS01 có Residual MAE thấp nhất trong FS01–FS05, song mức Naive vẫn thấp hơn. Chưa đủ cơ sở để kết luận FS01 tổng quát hóa tốt nhất.
- Tỷ lệ test khác nhau có độ dài và giai đoạn đánh giá khác nhau; trung bình qua các tỷ lệ là mô tả của lưới thí nghiệm, không thay cho một kiểm định trên một đoạn test chung.
- DM-HAC L1/L2 được xuất theo từng cấu hình và seed. Do có nhiều phép kiểm định, cần thận trọng với kết luận dựa trên một p-value riêng lẻ.

## File kết quả

- [Tóm tắt MAE sáu FS](../../../results/pp03/tables/five_seed/feature_set_summary_all_fs.csv)
- [Metrics chi tiết theo seed](../../../results/pp03/tables/five_seed/metrics_by_seed_all_fs.csv)
- [DM-HAC theo seed](../../../results/pp03/tables/five_seed/dm_vs_naive_by_seed_all_fs.csv)
- [Trạng thái chạy sáu ZIP](../../../results/pp03/tables/five_seed/run_status.csv)
- [ZIP raw predictions, metrics và histories](../../../results/pp03/archives)
- [Biểu đồ so sánh MAE FS01–FS05](../../../results/pp03/figures/five_seed/mean_mae_by_feature_set_fs01_fs05.png)

*FS06 dùng fingerprint riêng và chỉ được báo cáo độc lập.*
