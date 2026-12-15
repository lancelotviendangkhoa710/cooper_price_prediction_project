# Mô tả Input, Output và kiến trúc iTransformer

## 1. Bài toán

Mục tiêu là dự báo giá Copper ở phiên kế tiếp. Mỗi mẫu dùng 22 phiên quá khứ (`t−22 … t−1`):

- X có kích thước `(số mẫu, 22, K)`; K là số biến đầu vào của feature set.
- Target là Copper tại thời điểm `t`; horizon bằng 1.
- Chuỗi được giữ theo thứ tự thời gian; scaler fit trên train trước khi transform validation/test.

## 2. Feature set

| FS | Biến trong X | K | Target |
|---|---|---:|---|
| FS01_CU | Copper | 1 | Copper(t) |
| FS02_PAPER_CU | Copper, WTI, Gold, Silver | 4 | Copper(t) |
| FS03_PAPER_EXO | WTI, Gold, Silver | 3 | Copper(t) |
| FS04_METALS_CU | Copper, Aluminium, Tin, Silver, Gold | 5 | Copper(t) |
| FS05_METALS_EXO | Aluminium, Tin, Silver, Gold | 4 | Copper(t) |
| FS06_WTI_CU | Copper, Aluminium, Tin, WTI | 4 | Copper(t) |

FS03 và FS05 không có Copper trong X. Nhánh Residual vẫn sử dụng Copper quan sát tại `t−1` để dựng lại mức giá dự báo.

## 3. Inverted embedding và encoder

Input `(batch, 22, K)` được hoán đổi thành `(batch, K, 22)`. Mỗi biến là một token mang lịch sử 22 phiên; Dense dùng chung chiếu vector 22 chiều thành embedding 48 chiều. Attention học tương tác giữa các token/biến.

Hai encoder giống nhau, mỗi encoder gồm Multi-Head Attention 4 head (key dimension 12), dropout 0,1, residual connection và LayerNormalization; sau đó là Feed-Forward Dense(96, GELU) → Dropout(0,1) → Dense(48), tiếp tục residual và LayerNormalization. Output mỗi encoder có dạng `(batch, K, 48)`. Với FS01, K=1 nên attention không mô hình hóa được quan hệ giữa nhiều biến.

## 4. Prediction head

Sau encoder thứ hai, tensor được Flatten thành `K × 48`, rồi qua Dense(32, GELU), Dropout(0,1) và Dense(1, linear).

| FS | K | Encoder output | Flatten |
|---|---:|---:|---:|
| FS01_CU | 1 | 1 × 48 | 48 |
| FS02_PAPER_CU | 4 | 4 × 48 | 192 |
| FS03_PAPER_EXO | 3 | 3 × 48 | 144 |
| FS04_METALS_CU | 5 | 5 × 48 | 240 |
| FS05_METALS_EXO | 4 | 4 × 48 | 192 |
| FS06_WTI_CU | 4 | 4 × 48 | 192 |

## 5. Direct, Residual và Naive

- **Direct:** mạng dự báo trực tiếp mức Copper(t) sau chuẩn hóa; dự báo được inverse-transform về thang giá ban đầu.
- **Residual:** mạng dự báo `Δzₜ = zₜ − zₜ₋₁`. Khi suy luận, cộng phần thay đổi dự báo vào Copper quan sát gần nhất để khôi phục mức giá. Đây là model được huấn luyện riêng với Direct.
- **Naive:** không huấn luyện mạng; lấy giá Copper gần nhất làm dự báo cho phiên tiếp theo, `ŷₜ = yₜ₋₁`.

## 6. Huấn luyện và đánh giá

Sáu FS đều có ZIP kết quả 5 seed (41–45), trạng thái complete. Mỗi FS chạy bốn tỷ lệ test (80%, 90%, 92,5%, 95%), ba chiến lược (`expanding`, `rolling_756`, `recency_weighted`) và hai mục tiêu Direct/Residual: 120 lượt neural, cộng 12 baseline Naive.

Optimizer Adam dùng learning rate cố định 0,0003, clipnorm 1,0; loss MSE, batch 64, tối đa 65 epochs và EarlyStopping patience 9. Bộ metrics gồm MAE, RMSE, MSE, MAPE, R², Directional Accuracy và so sánh Naive. DM-HAC cho sai số L1/L2 và p-value được lưu trong bảng riêng theo cấu hình/seed.

## 7. Kết quả đã lưu

Mỗi ZIP trong [outputs/archives](../../../results/pp03/archives) chứa metrics theo seed, mean/std, raw predictions, lịch sử huấn luyện, DM-HAC, cấu hình và trạng thái run. Các bảng gộp hiện hành nằm trong [outputs/tables/five_seed](../../../results/pp03/tables/five_seed). FS01–FS05 cùng fingerprint dữ liệu; FS06 có fingerprint khác và được tổng hợp riêng.
