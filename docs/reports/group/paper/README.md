# Báo cáo LaTeX đồ án IS403 (Nhóm 15 – IS403.R11)

Báo cáo trình bày theo chuẩn **Springer LNCS** (`llncs.cls` v2.24, `splncs04.bst`, 1 cột 12.2\,cm), tiếng Việt, biên dịch bằng **XeLaTeX + BibTeX** trên MiKTeX (hoặc Overleaf với trình biên dịch XeLaTeX).

## Cấu trúc thư mục
- `llncs.cls`, `splncs04.bst`: lớp văn bản và kiểu tài liệu tham khảo chính thức từ bộ template Springer LNCS của giảng viên (`docs/inputs/templates/`).
- `main.tex`: tệp gốc, tiêu đề, thông tin 5 tác giả, tóm tắt, từ khóa, lời cảm ơn, tuyên bố xung đột lợi ích và ghép 6 mục.
- `sections/01_intro.tex` … `sections/06_conclusion.tex`: nội dung 6 mục của báo cáo (gắn `\label`/`\ref` tự động, 15 bảng, 9 hình).
- `figures/`: 9 hình chọn lọc từ `reports/eda/`, `reports/evaluation/grouped_comparison/figures/` và `reports/hybrid_arima_gru/`.
- `references.bib`: 21 tài liệu tham khảo chuẩn BibTeX (`splncs04.bst`, sắp xếp theo bảng chữ cái).
- `main.pdf`: bản PDF hoàn chỉnh đã biên dịch (0 lỗi, 0 `Overfull \hbox`, 0 cảnh báo `undefined`). Số liệu bổ sung theo phản biện (khoảng trống ngày và tác động, bootstrap theo cửa sổ, số tham số) lấy từ `reports/evaluation/paper_checks/`.

## Biên dịch lại trên máy (Windows PowerShell + MiKTeX)
```powershell
cd paper
xelatex --disable-installer -interaction=nonstopmode main.tex
bibtex main
xelatex --disable-installer -interaction=nonstopmode main.tex
xelatex --disable-installer -interaction=nonstopmode main.tex
```

## Dùng trên Overleaf
Nén toàn bộ thư mục `paper/` (trừ các tệp tạm `.aux`, `.log`, `.bbl`, `.blg`, `.out`) thành `.zip`, tải lên Overleaf và chọn **Menu → Compiler → XeLaTeX**. Nếu môi trường Linux trên Overleaf không có font `Times New Roman`, đổi `\setmainfont{Times New Roman}` thành `\setmainfont{TeX Gyre Termes}` hoặc `\setmainfont{Liberation Serif}`.
