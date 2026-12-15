# Dữ liệu dùng chung

Nguồn theo tài liệu dự án: Investing.com, tần suất ngày. Bộ hợp nhất lưu 2.710 phiên từ 13/01/2016 đến 13/11/2026, gồm Date, Copper, Aluminium, Nickel, Tin, Iron_Ore_62, Silver, Gold, WTI và Brent. Kiểm tra đơn vị từng hàng hóa từ nguồn trước diễn giải; mục tiêu Copper được báo cáo theo USD/lb.

| Vị trí | Vai trò |
| --- | --- |
| [raw/](raw/) | 9 CSV nguồn, bản hợp nhất đang dùng và bảng mô tả lưu sẵn |
| [processed/](processed/) | Bản hợp nhất đã xử lý; đích ghi của notebook chuẩn bị dữ liệu |
| [Notebook chuẩn bị dữ liệu](../experiments/data_preparation/extract_data.ipynb) | Đọc raw, đồng bộ ngày, xuất processed |

## Fingerprint và lựa chọn đầu vào

Notebook local hiện ưu tiên [raw/dataset_9_commodities_daily.csv](raw/dataset_9_commodities_daily.csv), được bảo toàn byte khi sắp xếp. Bản [processed](processed/dataset_9_commodities_daily.csv) được giữ riêng, không xóa vì gần giống tên.

Tài liệu kết quả ghi nhận SHA-256 bản local CRLF là `9580ede12d474c8f990556842d551dac176b3c16b2d6a4bffb7dc41dd54bf600`, bản Kaggle LF là `a761a9082de36ad8724597ff1518e24bbf1a61676bd3164676e7f4218d275d83`. Khác xuống dòng làm khác hash dù giá trị có thể giống; đối chiếu giá trị và giao thức trước khi gộp. Không thay EXPECTED_SHA để bỏ qua khác biệt chưa kiểm tra.

```powershell
Get-FileHash data/raw/dataset_9_commodities_daily.csv -Algorithm SHA256
Get-FileHash data/processed/dataset_9_commodities_daily.csv -Algorithm SHA256
```

Notebook chuẩn bị dữ liệu dùng pandas, NumPy, matplotlib, seaborn; ghi lại processed nên cần đối chiếu trước khi thay bản chuẩn. Xem [README xử lý dữ liệu](../experiments/data_preparation/README.md). Không tải dữ liệu mới hoặc xử lý lại dữ liệu trong đợt sắp xếp.
