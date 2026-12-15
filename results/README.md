# Kết quả thực nghiệm

| Thư mục | Nguồn |
| --- | --- |
| [pp01/](pp01/) | EDA, mô hình nền, SA-LSTM, DiffLSTM và các hình/bảng bổ sung |
| [pp02/](pp02/) | SA/TPE-LSTM, giữ nhóm fs01–fs06 và tài nguyên HTML gốc |
| [pp03/](pp03/) | iTransformer: archives/, tables/, figures/ |
| [pp04/](pp04/) | Walk-Forward: metrics/, predictions/, figures/ |
| [pp05/](pp05/) | Hybrid ARIMA–GRU và đối chứng |
| [group_benchmark/](group_benchmark/) | Bảng, biểu đồ và kiểm định tổng hợp toàn nhóm |

File đã lưu được giữ nguyên nội dung dữ liệu trong đợt sắp xếp; không phải tất cả đều sinh cùng thời điểm. Nhật ký, manifest và cột source_file của các lần chạy cũ có thể giữ đường dẫn lịch sử. Bảng ánh xạ trong [migration_manifest.csv](../docs/migration_manifest.csv) cho biết vị trí mới mà không sửa bằng chứng nguồn.

Đầu ra local mới của notebook nằm dưới `ppXX/runs/`; chưa tự thay kết quả chính thức. Các script xuất bảng mặc định ghi vào nơi được README phương pháp mô tả; dùng tham số thư mục riêng khi kiểm tra đối chiếu. Không xóa ZIP chính thức chỉ vì đã có CSV; repo dùng Git LFS cho ZIP.

Xem [hồ sơ chuyển đổi](../docs/REORGANIZATION_REPORT.md) về tính toàn vẹn và các bảng lưu sẵn khác kết quả tái tạo hiện tại.
