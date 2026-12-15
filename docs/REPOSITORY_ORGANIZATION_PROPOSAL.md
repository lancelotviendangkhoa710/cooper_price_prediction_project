# Đề xuất tổ chức repository — Nhóm 15, IS403.R11

**Ngày khảo sát:** 15/12/2026.

**Trạng thái:** Đã được người dùng duyệt ngày 15/12/2026 và triển khai trên worktree riêng. Đã được tích hợp vào `main` sau khi người dùng yêu cầu push và merge.

Tài liệu bên dưới giữ thiết kế ban đầu để đối chiếu; xem [hồ sơ triển khai](REORGANIZATION_REPORT.md) và README gốc cho cấu trúc hiện hành.

**Giảng viên:** ThS. Dương Phi Long.

**Team Lead:** Viên Đăng Khoa. **PM:** Nguyễn Thành Công.

## 1. Hiện trạng đã kiểm tra

- Remote: `https://github.com/lancelotviendangkhoa710/cooper_price_predcition_project.git`.
- Đã chạy `git fetch origin --prune` và `git pull --ff-only origin main`: không có commit mới cần kéo về.
- Tại thời điểm khảo sát, `main` ở `4e43187`, đi trước `origin/main` (`430d395`) 3 commit, không đi sau. Chưa push các commit này.
- Checkout hiện có file sửa, file xóa và nhiều file chưa được Git theo dõi. Trong đó có notebook, dữ liệu kết quả, tài liệu và thư mục tạm; không được tự coi tất cả là rác.
- Tên thư mục đang trộn người phụ trách (`Vi Task`, `quan task`, `huy task`), mô hình (`TPE+LSTM`), module (`Module1`) và loại tài liệu (`Pineline`, `doc`).
- Kết quả CSV/PNG/ZIP/HTML nằm lẫn với notebook. Có cả kết quả chính thức, thí nghiệm bổ sung và notebook cũ.
- Có đường dẫn cố định cần sửa cùng lúc khi chuyển file: `Module1/export_module1_notebook.py`, `quan task/tests/test_rolling_expanding.py` và các đường dẫn đọc/ghi trong notebook. Script PP3 suy ra thư mục đầu ra từ vị trí script nên cũng phải cập nhật.
- Git LFS đang áp dụng cho `*.zip`. Không giải nén, bỏ theo dõi hoặc xóa ZIP chính thức chỉ để giảm số file.

## 2. Cấu trúc đích đề xuất

Tổ chức theo phương pháp để tên thư mục ổn định khi thay đổi người phụ trách. Quyền sở hữu chuyên môn được ghi trong README.

```text
ptdlkd-is403.r11/
├── README.md
├── .gitignore
├── .gitattributes
├── data/
│   ├── README.md                   # Danh mục, nguồn và bản dữ liệu dùng chung
│   ├── raw/                        # Giữ dữ liệu nguồn
│   └── processed/                  # Giữ dữ liệu đã xử lý
├── experiments/
│   ├── data_preparation/           # Notebook xử lý dữ liệu
│   ├── pp01_baselines_sa_lstm/
│   │   ├── README.md
│   │   └── notebooks/
│   ├── pp02_hpo_sa_tpe_lstm/
│   │   ├── README.md
│   │   └── notebooks/              # Giữ các nhóm fs01–fs06
│   ├── pp03_itransformer/
│   │   ├── README.md
│   │   └── notebooks/
│   ├── pp04_walk_forward_lstm/
│   │   ├── README.md
│   │   └── notebooks/
│   └── pp05_hybrid_arima_gru/
│       ├── README.md
│       └── notebooks/
├── results/
│   ├── pp01/                       # Giữ nguyên từng gói/kết quả con ban đầu
│   ├── pp02/                       # Giữ nhánh fs01–fs06 và nội dung results/
│   ├── pp03/                       # Giữ archives/, tables/, figures/ hiện có
│   ├── pp04/                       # Giữ metrics/, predictions/, figures/
│   ├── pp05/                       # Giữ tên file gốc ở đợt chuyển đầu tiên
│   └── group_benchmark/            # CSV, biểu đồ, báo cáo tổng hợp toàn nhóm
├── scripts/
│   ├── pp01/                       # Xuất notebook, tổng hợp chỉ số
│   └── pp03/                       # Xuất bảng 5 seed từ ZIP
├── tests/
│   └── pp04/                       # Kiểm thử đang có
├── docs/
│   ├── REPOSITORY_ORGANIZATION_PROPOSAL.md
│   ├── team/                       # Phân công và quy trình bàn giao nếu cần
│   ├── reports/                    # Báo cáo, nhận xét theo phương pháp
│   ├── presentation/               # Dàn ý slide, kịch bản và tài liệu bảo vệ
│   ├── pipelines/                  # Sơ đồ và README từ Pineline/
│   └── exports/pp01/               # HTML xuất từ notebook, nếu tiếp tục lưu Git
├── references/                     # Bài báo và tài liệu tham khảo
└── archive/
    └── pp01/                       # Notebook/kết quả lịch sử được xác nhận
```

Chỉ tạo thư mục khi có nội dung. Chưa tạo `src/`, gói Python hay một bộ `requirements.txt` chung khi chưa kiểm chứng các môi trường khác nhau. Ở đợt đầu, ưu tiên giữ tên file và cấu trúc bên trong gói kết quả; chuẩn hóa chi tiết sau khi kiểm tra nguồn gốc.

## 3. Bảng chuyển đổi

| Nguồn hiện tại | Đích đề xuất | Cách xử lý |
| --- | --- | --- |
| `data/raw/`, `data/processed/` | Giữ nguyên | Viết danh mục dữ liệu; không xóa bản trùng theo tên |
| `data/extract_data.ipynb` | `experiments/data_preparation/` | Sửa đường dẫn dữ liệu sau khi chuyển |
| `Module1/offical-notebooks/*.ipynb` | `experiments/pp01_baselines_sa_lstm/notebooks/` | Phân biệt notebook chính thức và bổ sung |
| Kết quả trong `Module1/offical-notebooks/` | `results/pp01/` | Giữ tên từng gói, không nhập chung các lần chạy |
| `Module1/old-notebooks/` | `archive/pp01/` | Giữ cả kết quả lịch sử và README đi kèm |
| `Module1/html/`, các HTML xuất cạnh notebook | `docs/exports/pp01/` | Đối chiếu notebook nguồn và phiên bản trước khi gộp |
| Báo cáo/ghi chú trong `Module1/*.md` | `docs/reports/pp01/` | Tách tài liệu trình bày sang hàng tiếp theo |
| Dàn ý, kịch bản, ôn tập bảo vệ trong `Module1/` | `docs/presentation/` | Cập nhật liên kết ảnh và kết quả |
| `Module1/export_module1_notebook.py` | `scripts/pp01/` | Cập nhật nguồn notebook và đích HTML |
| `TPE+LSTM/fsXX/*ipynb` | `experiments/pp02_hpo_sa_tpe_lstm/notebooks/fsXX/` | Giữ phân nhóm theo feature set |
| `TPE+LSTM/fsXX/results/` | `results/pp02/fsXX/` | Giữ cây con, gồm tài nguyên của HTML nếu có |
| `Vi Task/notebooks/`, notebook ở gốc `Vi Task/` | `experiments/pp03_itransformer/notebooks/` | Ghi rõ benchmark chính và thí nghiệm fair comparison riêng |
| `Vi Task/outputs/` | `results/pp03/` | Giữ 6 ZIP chính thức và quan hệ với bảng xuất |
| `Vi Task/scripts/` | `scripts/pp03/` | Thay cách xác định root, đường dẫn ZIP và thư mục ghi |
| `Vi Task/docs/`, báo cáo Markdown tại gốc | `docs/reports/pp03/` | README phương pháp ở thư mục experiments tương ứng |
| `quan task/*.ipynb`, `quan task/notebooks/` | `experiments/pp04_walk_forward_lstm/notebooks/` | Giữ phân biệt notebook chính và notebook chạy bổ sung |
| `quan task/result/` | `results/pp04/` | Giữ cấu trúc metrics/predictions/figures và báo cáo đi kèm |
| `quan task/tests/` | `tests/pp04/` | Sửa root và đường dẫn notebook trong kiểm thử |
| `huy task/*.ipynb` | `experiments/pp05_hybrid_arima_gru/notebooks/` | Cập nhật đọc dữ liệu và ghi kết quả |
| `huy task/result/` | `results/pp05/` | Giữ tên file và báo cáo đi kèm |
| `group_benchmark_summary/` | `results/group_benchmark/` | Giữ báo cáo cùng các CSV/ảnh mà báo cáo tham chiếu |
| `Pineline/` | `docs/pipelines/` | Giữ tên ảnh trong đợt đầu, cập nhật link nguồn mã |
| `doc/` | `references/` | Giữ tên tài liệu tham khảo |
| File chưa theo dõi ở root, `output/`, `preview_tmp/`, `.playwright-mcp/` | Phân loại trước, chưa chuyển/xóa | Có thể chứa nội dung ngoài đồ án và công việc chưa lưu |

Notebook `Copper_DiffLSTM_6FS_Holdout_5Seeds_Kaggle.ipynb` hiện xuất hiện ở hai thư mục dưới dạng chưa theo dõi. Cần đối chiếu nội dung và chủ sở hữu trước khi chọn vị trí chính thức; không tự xóa một bản.

## 4. Worktree đề xuất

- Nhánh: `codex/reorganize-is403-repository`.
- Đường dẫn: `C:\Users\Acer\.codex\worktrees\is403-reorganization\ptdlkd-is403.r11`.
- Điểm bắt đầu đề xuất: `HEAD` hiện tại, sau khi rà soát lại trạng thái lúc triển khai, để bao gồm 3 commit local đang có.
- Worktree tách biệt thay đổi sắp xếp với checkout đang làm việc. Sau khi tạo, gắn worktree vào cuộc trò chuyện để có thể mở và xem diff.

Lệnh dự kiến **sau khi duyệt**, chạy tại repo gốc:

```powershell
git worktree add -b codex/reorganize-is403-repository "C:\Users\Acer\.codex\worktrees\is403-reorganization\ptdlkd-is403.r11" HEAD
```

**Điểm cần xử lý:** worktree từ `HEAD` chỉ có nội dung đã commit. Các chỉnh sửa, file xóa và file chưa theo dõi trong checkout hiện tại — bao gồm README/đề xuất đang soạn — không tự đi theo. Trước khi chuyển cấu trúc, lập danh mục và bản sao các thay đổi cần mang sang; chỉ đưa phần thuộc đồ án vào worktree sau khi xác minh. Không `reset`, `clean`, tự stash toàn bộ hoặc tự commit mọi file để làm sạch checkout.

Không chọn `origin/main` làm nền mặc định vì sẽ bỏ sót 3 commit local trong phương án hiện tại. Không push, hợp nhất hoặc sửa lịch sử chỉ để đồng bộ nhánh trong bước đề xuất.

## 5. Trình tự triển khai sau khi duyệt

1. **Lập danh mục:** ghi đường dẫn, trạng thái Git, kích thước/hash và phương pháp sở hữu. Phân loại file chính thức, lịch sử, bản sinh lại được và file tạm. Kiểm tra nội dung LFS đã tải.
2. **Tạo worktree:** dùng nhánh/đường dẫn trên; bảo toàn các thay đổi chưa commit cần mang sang và kiểm tra bản sao. Không sửa dữ liệu ở checkout gốc.
3. **Chuyển theo từng PP:** dùng `git mv` cho file đã theo dõi trong worktree, giữ nguyên nội dung ở bước chuyển. Cập nhật đường dẫn notebook, script, kiểm thử và README trong cùng phạm vi. Với file local được sao chép bổ sung, kiểm tra hash trước/sau.
4. **Chuẩn hóa tài liệu:** README gốc làm cổng tra cứu; mỗi PP có README mô tả người phụ trách, notebook chính, đầu vào, môi trường, cách chạy, kết quả chính thức và cách tái tạo. PM rà soát phân công; Team Lead rà soát kỹ thuật.
5. **Kiểm tra và bàn giao:** đối chiếu danh mục, liên kết, notebook và các kiểm thử hiện có; xem diff chỉ gồm phạm vi đã duyệt. Tạo các commit nhỏ theo tài liệu, từng PP và tài nguyên chung. Báo lại kết quả trước khi hợp nhất/push nếu chưa được yêu cầu.

## 6. Quy ước dữ liệu, kết quả và file tạm

- Dữ liệu nguồn không bị ghi đè bởi kết quả xử lý. Mô tả rõ nguồn, phạm vi ngày, định dạng, đơn vị và notebook tạo dữ liệu.
- Mỗi gói kết quả ghi được notebook/commit nguồn, fingerprint dữ liệu, feature set, split, strategy, objective và seed. Không thay đổi số liệu khi chỉ sắp xếp repo.
- Kết quả PP3 giữ 6 ZIP làm nguồn chi tiết theo README hiện có; không tự bỏ ZIP vì đã có CSV tổng hợp.
- Đường dẫn mới dùng chữ thường, không dấu, dấu gạch dưới và mã PP. Nội dung Markdown vẫn viết tiếng Việt có dấu.
- Đề xuất bổ sung ignore cho `__pycache__/`, `*.py[cod]`, `.ipynb_checkpoints/`, môi trường ảo và cache công cụ. Chỉ áp dụng sau khi kiểm tra file đã theo dõi; không ignore toàn bộ `outputs/`, `results/`, `*.csv`, `*.png` hay `*.zip` vì có kết quả cần bàn giao.
- Chưa đặt quy tắc xóa `preview_tmp/` hoặc `output/`; tên thư mục không đủ xác định nội dung có thể bỏ.

## 7. Điều kiện hoàn tất

- Mọi file trong phạm vi chuyển có vị trí mới hoặc lý do giữ lại; không mất file hoặc thay nội dung dữ liệu/kết quả ngoài ý muốn.
- Notebook vẫn đọc được JSON; đường dẫn local chạy từ vị trí được README mô tả. Luồng Kaggle/Colab vẫn nhận đúng dữ liệu đầu vào.
- Kiểm thử PP4 chạy được sau khi sửa đường dẫn. Với PP3, tái tạo bảng từ ZIP trong vùng đầu ra riêng để đối chiếu giá trị và số dòng với bản lưu; không ghi đè nguồn trước khi so sánh.
- Script xuất HTML PP1 tìm đúng notebook và ghi đúng đích. Không cần huấn luyện lại mô hình chỉ để kiểm tra thao tác chuyển thư mục.
- Liên kết Markdown và tài nguyên HTML/ảnh còn hợp lệ; bảng thành viên, vai trò và mã PP thống nhất.
- `git diff --check` không báo lỗi. Diff phân biệt được đổi vị trí với sửa nội dung; thay đổi `.gitattributes` hoặc LFS, nếu phát sinh, phải có lý do cụ thể.
- Chỉ báo các kiểm tra thực sự đã chạy. Môi trường khảo sát hiện không gọi được `python` từ PATH; khi triển khai cần tìm hoặc thiết lập môi trường phù hợp để chạy các kiểm tra Python.

## 8. Phạm vi cần duyệt

Đề nghị duyệt **cấu trúc ở mục 2, bảng chuyển đổi ở mục 3 và worktree ở mục 4**. Khi được duyệt sẽ triển khai theo từng PP, đồng thời cập nhật đường dẫn và tài liệu. Việc duyệt cấu trúc không bao gồm xóa dữ liệu/kết quả, push hoặc hợp nhất nhánh.
