# Hồ sơ tổ chức lại repository

**Ngày:** 15/12/2026. **Trạng thái:** Đã triển khai theo phê duyệt của người dùng trên worktree riêng; đã push nhánh `codex/reorganize-is403-repository` và tích hợp vào `main` bằng fast-forward (commit tổ chức `817e821`).

## Worktree và phạm vi

- Nhánh: `codex/reorganize-is403-repository`.
- Worktree: `C:\Users\Acer\.codex\worktrees\is403-reorganization\ptdlkd-is403.r11`.
- Checkout gốc: `D:\University\ptdlkd-is403.r11`, được giữ nguyên file và trạng thái làm việc.
- Nền: `4e43187`, gồm 3 commit local vốn đi trước `origin/main` tại lúc khảo sát.
- Đã mang sang các chỉnh sửa/chưa theo dõi thuộc đồ án, gồm dàn ý slide, EDA bổ sung, DiffLSTM, kết quả mô hình, script xuất bảng/workbook và tài liệu phản biện.
- Không mang các CV trong `output/`, nội dung `preview_tmp/`, cache `.playwright-mcp/`, `__pycache__/` hoặc môi trường công cụ; chúng vẫn ở checkout gốc.

## Tổ chức đã áp dụng

| Nguồn | Đích |
| --- | --- |
| Module1: notebook chính | experiments/pp01_baselines_sa_lstm/notebooks/ |
| Module1: kết quả và outputs | results/pp01/ |
| Module1: notebook/kết quả cũ | archive/pp01/ |
| TPE+LSTM: notebook theo FS | experiments/pp02_hpo_sa_tpe_lstm/notebooks/ |
| TPE+LSTM: kết quả theo FS | results/pp02/fs01/ … fs06/ |
| Vi Task | experiments/pp03_itransformer/, results/pp03/, scripts/pp03/, docs/reports/pp03/ |
| quan task | experiments/pp04_walk_forward_lstm/, results/pp04/, tests/pp04/ |
| huy task | experiments/pp05_hybrid_arima_gru/, results/pp05/ |
| group_benchmark_summary | results/group_benchmark/ |
| Pineline | docs/pipelines/ |
| doc | references/ |
| data/extract_data.ipynb | experiments/data_preparation/ |
| Slide, ôn tập và kịch bản | docs/presentation/ |
| main.pdf, góp ý báo cáo | docs/reports/group/ |

README gốc và từng PP mô tả người phụ trách, đầu vào, môi trường, cách chạy và nguồn kết quả. Vai trò đã ghi: **Viên Đăng Khoa — Team Lead**, **Nguyễn Thành Công — PM**; giảng viên **ThS. Dương Phi Long**.

## Bảo toàn và điểm khác biệt có chủ đích

- Lập danh mục **4.991 file** nguồn thuộc phạm vi; kiểm tra hash sau khi sao chép/chuyển khớp toàn bộ trước khi sửa đường dẫn.
- [Manifest](migration_manifest.csv) lưu đường dẫn cũ/mới, kích thước, SHA-256 trước/sau và trạng thái theo dõi ở checkout nguồn. Chênh lệch nội dung được giới hạn ở tài liệu, source notebook, script và ignore; dữ liệu/kết quả số, ZIP, trọng số, PDF, ảnh và HTML lưu sẵn được giữ byte.
- Notebook có sẵn giữ số cell, metadata, output và execution count. Chỉ source cell được cập nhật cho đường dẫn; 11 notebook lịch sử trong archive không sửa.
- Hai notebook DiffLSTM khác hash ở nguồn được giữ riêng trong PP1 và PP2.
- Bốn đường dẫn đã bị xóa ở checkout nguồn không được khôi phục lại từ HEAD trong worktree: HTML notebook 03, ZIP 03_nonsa_artifacts, HTML trực quan hóa cũ và ảnh screenshot trong data. Phiên bản đã commit vẫn nằm trong lịch sử Git; kết quả Non-SA dạng thư mục đang có được bảo toàn.
- Quy tắc `*.zip filter=lfs` trong .gitattributes giữ nguyên. ZIP FS06 trước đây lưu binary trực tiếp trong Git; khi staging theo quy tắc có sẵn, Git chuyển biểu diễn trong index sang pointer LFS, giữ nguyên byte ZIP trên đĩa và lưu đối tượng LFS local. Không viết lại lịch sử hoặc push đối tượng LFS.
- Log, metadata và cột đường dẫn nguồn của kết quả lịch sử không bị thay để tránh sửa bằng chứng thực nghiệm; tra manifest để tìm vị trí mới.
- Các thư mục cũ rỗng sau di chuyển được bỏ khỏi worktree. Không xóa file nguồn tại checkout gốc.

## Kiểm tra đã thực hiện

- 4 kiểm thử PP4 có sẵn: cấu trúc/cú pháp, thành phần, Walk-Forward và dữ liệu.
- 4 kiểm thử tích hợp mới: mọi notebook hiện hành tìm đúng repo từ gốc và thư mục notebook; PP2 tìm CSV và tôn trọng đường dẫn chỉ định; PP4 tìm dữ liệu; cú pháp code cell sau xử lý IPython.
- 26 notebook hiện hành đọc được JSON và kiểm tra cú pháp; không huấn luyện lại.
- PP3: kiểm tra 6 ZIP hoàn tất, xuất **792 dòng metrics**, **720 dòng DM-HAC**; toàn bộ 50 CSV tái tạo khớp giá trị với bản lưu.
- Script tổng hợp: xuất **2.355 dòng**. So sánh kết quả của script gốc và script sau chuyển trên cùng đầu vào: các giá trị giống nhau, ngoại trừ vị trí `source_file` đã đổi.
- Xuất được hai notebook PP1 thành HTML tại thư mục kiểm tra riêng, không thực thi huấn luyện.
- Script Node tạo workbook qua kiểm tra cú pháp; chưa chạy tạo workbook do phụ thuộc môi trường `@oai/artifact-tool`.
- Kiểm tra toàn bộ liên kết Markdown local, hash file nguồn/đích và diff whitespace ở bước bàn giao.

Các đầu ra phục vụ kiểm tra nằm ngoài repo tại `C:\Users\Acer\.codex\worktrees\is403-reorganization\validation\`, không ghi đè kết quả chính thức.

## Những nội dung chưa xác minh lại

Chưa huấn luyện lại TensorFlow, chạy toàn bộ pipeline EDA hoặc chạy trực tiếp trên Kaggle/Colab. Chưa khóa phiên bản môi trường chung. Python 3.14 hiện có được dùng cho kiểm tra và xuất bảng; điều đó không xác nhận tương thích huấn luyện TensorFlow.

Một số CSV trong `results/pp01/fs01_fs06_model_metrics/` là bản lưu cũ, khác kết quả tái tạo từ đầu vào hiện tại: cột MAE của 660 dòng và một số ô của hai bảng xếp hạng. Kết quả script gốc và script sau chuyển khớp nhau trên đầu vào hiện tại; khác biệt đã có trước thay đổi cấu trúc. Bản lưu được giữ nguyên, chưa chọn lại mốc kết quả chính thức.

Tài liệu Mythos tham chiếu 10 hình chưa có trong repo nguồn. Giữ caption và ghi chú thiếu tệp tại từng vị trí; không thay bằng hình khác. Đường dẫn thiếu ban đầu được liệt kê dưới đây để truy tìm:

- `Module1/copper-forecasting/docs/assets/generated/leak_safe_pipeline.svg`
- `Module1/copper-forecasting/docs/assets/v26/02_copper_returns.png`
- `Module1/copper-forecasting/docs/assets/v26/02_copper_returns_hist.png`
- `Module1/copper-forecasting/docs/assets/v26/04_copper_rolling_volatility.png`
- `Module1/copper-forecasting/docs/assets/generated/spearman_levels_heatmap.svg`
- `Module1/copper-forecasting/docs/assets/v26/05_spearman_r_heatmap.png`
- `Module1/copper-forecasting/docs/assets/v26/05_pearson_r_heatmap.png`
- `Module1/copper-forecasting/docs/assets/v21_addon/plots/80_strategy_mae_all_features.png`
- `Module1/copper-forecasting/docs/assets/v21_addon/plots/80_strategy_rmse_all_features.png`
- `Module1/copper-forecasting/docs/assets/generated/sa_search_protocol.svg`
