# Dự báo giá đồng bằng các mô hình chuỗi thời gian

Đồ án môn **Phân tích dữ liệu kinh doanh — IS403.R11**, Nhóm 15, Trường Đại học Công nghệ Thông tin, ĐHQG-HCM.

**Giảng viên hướng dẫn:** ThS. Dương Phi Long.

Dự án nghiên cứu dự báo giá đóng cửa hợp đồng tương lai đồng (Copper) trước một phiên giao dịch, sử dụng dữ liệu hàng hóa và so sánh các phương pháp học máy, học sâu, tối ưu siêu tham số và mô hình lai.

## Thành viên và phân công

| Thành viên | MSSV | Vai trò trong nhóm | Phụ trách chuyên môn | Tài liệu phương pháp |
| --- | --- | --- | --- | --- |
| Viên Đăng Khoa | 24520847 | **Team Lead** | PP1 — EDA, mô hình nền và SA-LSTM | [PP1](experiments/pp01_baselines_sa_lstm/README.md) |
| Nguyễn Thành Công | 24520233 | **Project Manager (PM)** | PP2 — Tối ưu SA/TPE-LSTM | [PP2](experiments/pp02_hpo_sa_tpe_lstm/README.md) |
| Lê Tấn Vĩ | 24521985 | Thành viên | PP3 — iTransformer | [PP3](experiments/pp03_itransformer/README.md) |
| Lê Anh Quân | 24521430 | Thành viên | PP4 — Rolling/Expanding Walk-Forward LSTM | [PP4](experiments/pp04_walk_forward_lstm/README.md) |
| Phan Ngọc Đức Huy | 24520695 | Thành viên | PP5 — Hybrid ARIMA–GRU | [PP5](experiments/pp05_hybrid_arima_gru/README.md) |

Họ tên và MSSV được đối chiếu theo danh sách tác giả nhóm cung cấp; vai trò Team Lead và PM theo phân công của nhóm. Địa chỉ email sinh viên có dạng `<MSSV>@gm.uit.edu.vn`.

Phân công phối hợp đề xuất: Team Lead thống nhất thiết kế thực nghiệm, rà soát kỹ thuật và tích hợp; PM theo dõi tiến độ, đầu việc, lịch bàn giao và việc hoàn thiện hồ sơ nộp bài. Mỗi thành viên chịu trách nhiệm notebook, kết quả và tài liệu của phương pháp mình phụ trách.

## Tổng quan thực nghiệm

- Chuỗi mục tiêu: giá Copper theo ngày; dữ liệu chung gồm 9 hàng hóa.
- Sáu tập đặc trưng FS01–FS06 để khảo sát vai trò của lịch sử Copper và biến ngoại sinh.
- Các mốc chia thời gian: 80/20, 90/10, 92,5/7,5 và 95/5; không xáo trộn chuỗi thời gian.
- Các hướng đánh giá gồm Direct/Residual, Holdout/Walk-Forward và đối chứng Naive; phạm vi cụ thể tùy phương pháp.
- Chỉ số và kiểm định được lưu kèm cấu hình thực nghiệm. Cần đối chiếu dữ liệu, seed, tập đặc trưng và giao thức trước khi so sánh kết quả.

Không coi mọi phương pháp là đã chạy chung một giao thức hoặc cùng số seed. Đọc README/báo cáo của từng phương pháp và nguồn kết quả tương ứng trước khi diễn giải bảng tổng hợp.

## Cấu trúc repository

```text
.
├── data/                           # raw/ và processed/
├── experiments/                    # data_preparation/ và notebook PP1–PP5
├── results/                        # pp01/ … pp05/ và group_benchmark/
├── scripts/                        # pp01/ và pp03/: xuất bảng, HTML, workbook
├── tests/                          # kiểm tra đường dẫn và kiểm thử PP4
├── docs/                           # báo cáo, thuyết trình, pipeline và hồ sơ nhóm
├── references/                     # bài báo tham khảo
└── archive/pp01/                   # notebook và kết quả lịch sử
```

| Nơi tra cứu | Nội dung |
| --- | --- |
| [Dữ liệu](data/README.md) | Nguồn, fingerprint, dữ liệu nguồn và dữ liệu đã xử lý |
| [Xử lý dữ liệu](experiments/data_preparation/README.md) | Notebook thu thập/chuẩn hóa 9 hàng hóa |
| [PP1 — Baselines & SA-LSTM](experiments/pp01_baselines_sa_lstm/README.md) | EDA, mô hình nền, SA-LSTM, đánh giá và DiffLSTM bổ sung |
| [PP2 — SA/TPE-LSTM](experiments/pp02_hpo_sa_tpe_lstm/README.md) | Notebook riêng cho FS01–FS06 và bản DiffLSTM riêng |
| [PP3 — iTransformer](experiments/pp03_itransformer/README.md) | Notebook 5 seed, ZIP chính thức và hướng dẫn tái tạo bảng |
| [PP4 — Walk-Forward LSTM](experiments/pp04_walk_forward_lstm/README.md) | Notebook chính, notebook 80/20 bổ sung và kiểm thử |
| [PP5 — Hybrid ARIMA–GRU](experiments/pp05_hybrid_arima_gru/README.md) | Mô hình lai và đối chứng |
| [Kết quả toàn nhóm](results/group_benchmark/THONG_KE_CHISO_SIGNIFICANCE_ABLATION.md) | Bảng, biểu đồ và kiểm định tổng hợp |
| [Sơ đồ pipeline](docs/pipelines/README.md) | Kiến trúc các phương pháp |
| [Phân công và bàn giao](docs/team/README.md) | Vai trò Team Lead, PM, người phụ trách và quy trình làm việc |
| [Hồ sơ chuyển đổi](docs/REORGANIZATION_REPORT.md) | Bảng chuyển đổi, kiểm tra bảo toàn và giới hạn xác minh |
| [Đề xuất đã duyệt](docs/REPOSITORY_ORGANIZATION_PROPOSAL.md) | Thiết kế ban đầu và phạm vi được chấp thuận |

## Bắt đầu sử dụng

### Lấy mã nguồn và kết quả LFS

```powershell
git clone https://github.com/lancelotviendangkhoa710/cooper_price_predcition_project.git
Set-Location cooper_price_predcition_project
git lfs install
git lfs pull
```

Repo cấu hình Git LFS cho `*.zip`. File pointer không phải nội dung ZIP; cần tải LFS trước khi đọc kết quả. Một ZIP FS06 đã được lịch sử lưu trực tiếp trong Git, được bảo toàn khi chuyển thư mục; xem hồ sơ chuyển đổi.

Với checkout đã có sẵn, kiểm tra `git status` trước khi `git pull --ff-only`. Cấu trúc tổ chức đã được tích hợp vào `main`; nhánh `codex/reorganize-is403-repository` lưu thay đổi triển khai.

### Chọn môi trường và chạy notebook

1. Mở README của PP cần chạy, rồi chọn notebook chính hoặc feature set tương ứng.
2. Dữ liệu local chuẩn là [data/raw/dataset_9_commodities_daily.csv](data/raw/dataset_9_commodities_daily.csv). Giữ bản [processed](data/processed/dataset_9_commodities_daily.csv) và kiểm tra fingerprint trước khi đổi đầu vào.
3. Notebook đang dùng tự dò repo từ thư mục hiện tại và các thư mục cha; có thể khởi động Jupyter từ gốc repo hoặc thư mục chứa notebook. Đầu ra local mới nằm trong `results/ppXX/runs/`.
4. Với Kaggle/Colab, gắn dataset và thiết lập GPU theo notebook. Nhánh cloud giữ vị trí làm việc tương ứng; các notebook tải riêng vẫn chứa cấu hình đường dẫn cần thiết.
5. Khi bàn giao, ghi notebook/commit nguồn, fingerprint dữ liệu, feature set, split, strategy, objective và seed. Kết quả chạy mới chưa tự trở thành kết quả chính thức.

Repo chưa có môi trường chung khóa phiên bản. Notebook dùng TensorFlow và các thư viện theo từng phương pháp; xem README tương ứng. Python 3.14 trên máy đã được dùng để kiểm tra cấu trúc, đường dẫn và tái tạo bảng, không dùng để xác nhận huấn luyện TensorFlow. Không có lệnh huấn luyện toàn repo đã được kiểm chứng.

Notebook xử lý dữ liệu ghi vào `data/processed/`; đọc hướng dẫn trước khi chạy vì có thể ghi lại bản dữ liệu xử lý. Notebook trong `archive/` được giữ làm tư liệu lịch sử, không thuộc luồng chạy hiện hành.

### Các lệnh hỗ trợ

Chạy từ gốc worktree bằng môi trường Python phù hợp (trên Windows có thể thay `python` bằng `py -3.14` cho các bước kiểm tra/tổng hợp đã nêu):

```powershell
python -m unittest discover -s tests -p "test_repository_paths.py" -v
python tests/pp04/test_rolling_expanding.py

# Tái tạo bảng từ 6 ZIP PP3, không huấn luyện lại
python scripts/pp03/export_fiveseed_results.py

# Tổng hợp chỉ số từ kết quả có sẵn của các PP
python scripts/pp01/export_all_repo_metrics.py

# Xuất notebook PP1 sang HTML, không thực thi notebook; cần nbconvert
python scripts/pp01/export_module1_notebook.py
```

Mặc định các script xuất bảng/HTML ghi lại thư mục đích chính thức. Khi đối chiếu, dùng `--output-root <thư_mục_riêng>` cho script PP3, `--output-dir <thư_mục_riêng>` cho hai script PP1 để không ghi đè bản lưu. Script `scripts/pp01/build_metrics_workbook.mjs` tùy chọn tạo workbook và cần `@oai/artifact-tool`; chưa có môi trường Node chung được đóng gói cho nhóm.

### Báo cáo và thuyết trình

- [Báo cáo PP1](docs/reports/pp01/BAO_CAO_COPPER_INPUT_VA_XEP_HANG_WILCOXON.md).
- [Báo cáo iTransformer](docs/reports/pp03/BAO_CAO_THUC_NGHIEM_ITRANSFORMER.md) và [nhận xét 5 seed](docs/reports/pp03/NHAN_XET_iTransformer_5SEEDS.md).
- [Báo cáo Walk-Forward](results/pp04/rolling_expanding_summary_report.md).
- [Báo cáo Hybrid ARIMA–GRU](results/pp05/hybrid_arima_gru_summary_report.md).
- [Báo cáo nhóm PDF](docs/reports/group/main.pdf) và [góp ý báo cáo](docs/reports/group/feedback_bao_cao_do_an.md).
- [Dàn ý slide](docs/presentation/CAU_TRUC_SLIDE_THUYET_TRINH.md), [kịch bản bảo vệ](docs/presentation/SCRIPT_THUYET_TRINH_BAO_VE_IS403.md) và [góp ý slide](docs/presentation/feedback.md).

Các bảng tổng hợp được tạo ở các thời điểm khác nhau. Khi có khác biệt, đối chiếu gói nguồn, cấu hình và mốc cập nhật; không tự chọn một con số làm kết quả chính thức. HTML và kết quả chạy lưu sẵn là ảnh chụp lịch sử, có thể còn hiển thị đường dẫn cũ trong log.

## Quy ước cộng tác

- Team Lead thống nhất thiết kế, rà soát mã và tích hợp; PM theo dõi tiến độ, đầu việc và lịch bàn giao. Người phụ trách PP duy trì README và nguồn kết quả của mình.
- Dùng nhánh riêng cho từng đầu việc; nhánh do Codex tạo có tiền tố `codex/`. Mỗi thay đổi ghi mục đích, phạm vi, đầu vào và cách kiểm tra.
- Giữ tên file kết quả gốc và các ZIP chính thức. Không nhập chung hai lần chạy hoặc xóa bản gần giống nếu chưa đối chiếu nội dung.
- Khi đổi đường dẫn, cập nhật notebook, script, kiểm thử và liên kết tài liệu trong cùng thay đổi.
- Không đưa cache, môi trường ảo và file tạm vào Git. Không ignore toàn bộ CSV/PNG/ZIP hoặc `results/` vì có kết quả cần nộp.
