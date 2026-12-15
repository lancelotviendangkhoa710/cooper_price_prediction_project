# Phản biện và đề xuất chỉnh sửa báo cáo đồ án

**Tài liệu được rà soát:** `docs/reports/group/main.pdf`, 13 trang.

**Phạm vi:** nội dung PDF và các điểm đối chiếu được nêu bên dưới; chưa chạy lại mã nguồn, kiểm toán dữ liệu gốc hay kiểm chứng toàn bộ tài liệu tham khảo.

**Quy ước vị trí:** số trang là số trang của file PDF, tính trang đầu tiên là trang 1.

## 1. Định hướng chung

Báo cáo có một hướng nghiên cứu rõ ràng và có giá trị: thu thập dữ liệu giá hàng hóa, khảo sát cách dự báo biến động giá đồng bằng **Residual**, rồi đối chiếu các kiến trúc và cách tối ưu, trong đó **TPE-LSTM và iTransformer** là hai điểm nhấn. Các kết quả trái với kỳ vọng ban đầu vẫn có giá trị vì giúp nhận diện giới hạn của bài toán và điều kiện áp dụng mô hình.

Các góp ý dưới đây nhằm làm cho bằng chứng, cách diễn giải và trọng tâm trình bày chặt chẽ hơn. Không nên hiểu chúng là phủ nhận toàn bộ phương pháp hoặc kết quả. Cần phân biệt:

- **Lỗi cần sửa:** diễn đạt hoặc lập luận có vấn đề ngay trong báo cáo.
- **Điểm cần kiểm tra:** PDF chưa đủ thông tin để xác nhận đúng hay sai; cần đối chiếu dữ liệu, mã nguồn hoặc kết quả chạy.
- **Đề xuất nâng chất lượng:** giúp người đọc hiểu rõ và tái lập nghiên cứu hơn, có thể ưu tiên tùy thời gian.

### Những điểm nên giữ và phát huy

1. **Câu hỏi thực nghiệm có ý nghĩa:** đối chiếu dự báo giá trực tiếp và học thay đổi giá, đồng thời kiểm tra liệu kiến trúc hoặc bộ tối ưu mới có tạo lợi ích thực tế.
2. **Có so sánh Direct và Residual:** thiết kế này làm rõ vai trò của cách biểu diễn mục tiêu trong dự báo giá đồng.
3. **Có quan tâm chống rò rỉ:** chia theo thời gian, nêu việc fit scaler trên train và khảo sát EDA trước các vùng validation/test là những lựa chọn đúng hướng. Cần bổ sung chi tiết để kiểm chứng, không nên mặc nhiên kết luận toàn bộ quy trình sai.
4. **Không chỉ chọn một kết quả đẹp:** báo cáo tổng hợp nhiều bộ biến, bối cảnh và seed, đồng thời nhận diện hạn chế của các tập test lồng nhau.
5. **Đã tách kết quả validation và test của TPE:** phát hiện cải thiện trên validation không luôn chuyển thành lợi thế trên test là kết quả có ích.
6. **Đã thừa nhận hạn chế:** khoảng trống dữ liệu, khác biệt số seed, chu kỳ walk-forward và tiêu chí kinh tế đều đã được nêu. Các phần này cần gắn trực tiếp hơn với mức độ chắc chắn của kết luận.

## 2. Thứ tự ưu tiên chỉnh sửa

| Ưu tiên | Nội dung | Việc cần làm |
|---|---|---|
| Rất cao | Dữ liệu và định nghĩa một phiên kế tiếp | Kiểm tra các khoảng trống 19, 28, 66 ngày; làm rõ lịch giao dịch và cách tạo nhãn. |
| Rất cao | Diễn giải Residual và Direct | Sửa nhận định sai về MinMax; tách kết quả quan sát được khỏi nguyên nhân được giả định. |
| Rất cao | Kiểm định và kết luận | Phân biệt thắng theo MAE với có ý nghĩa thống kê; xử lý thận trọng phụ thuộc giữa seed và tập test lồng nhau. |
| Cao | TPE-LSTM và iTransformer | Làm rõ câu hỏi so sánh, phạm vi chạy, kết quả trên tập kiểm thử và giới hạn. |
| Cao | Hybrid và Walk-Forward | Tách công thức Hybrid, giải thích thời điểm cập nhật dữ liệu và tạo phần dư ARIMA. |
| Trung bình | Khả năng tái lập và hình thức | Bổ sung nguồn dữ liệu, thông số, định nghĩa bảng; sửa từ ngữ và sai khác làm tròn. |

## 3. Dữ liệu: nền tảng của toàn bộ kết luận

### 3.1. Khoảng trống ngày ảnh hưởng đến khái niệm “một phiên kế tiếp”

**Vị trí:** trang 3, mục III-A và III-B; trang 12, mục VI-A.

**Mức độ:** rất cao. **Phân loại:** cần kiểm tra dữ liệu; kết luận hiện tại cần giới hạn phạm vi.

Báo cáo cho biết có các khoảng trống 19, 28 và 66 ngày dương lịch sau khi lấy giao ngày của chín chuỗi. Nếu giữa hai quan sát còn nhiều phiên giao dịch đồng bị bỏ qua, hiệu số `y_t − y_(t−1)` tại những điểm đó sẽ biểu diễn thay đổi qua nhiều phiên thực tế. Khi đó, mô tả “dự báo một phiên kế tiếp” không đúng với mọi mẫu.

Việc báo cáo đã công khai ba khoảng trống là điểm tốt. Vấn đề là hiện chưa cho thấy mức ảnh hưởng của chúng đến nhãn, sai số hoặc đánh giá mô hình. Ba chuỗi Nickel, Iron Ore và Brent được dùng trong giao ngày nhưng không nằm trong sáu FS; cần kiểm tra xem chúng có làm mất thêm ngày cần thiết hay không.

**Việc cần làm:**

1. Lập bảng ngày trước và sau từng khoảng trống; xác định số phiên giao dịch đồng bị thiếu và chuỗi gây ra việc mất ngày.
2. Kiểm tra cửa sổ nhìn lại 22 quan sát, nhãn Residual và sai số tại các điểm ngay sau khoảng trống.
3. Nếu có thể chạy lại, cân nhắc lấy lịch đồng làm trục chính, chỉ ghép các biến cần thiết và mô tả quy tắc xử lý thiếu dữ liệu theo thông tin sẵn có tại thời điểm dự báo.
4. So sánh kết quả có và không có các quan sát bị ảnh hưởng. Báo cáo số mẫu còn lại và cách xử lý thống nhất cho mọi phương pháp.
5. Nếu chưa chạy lại, gọi chính xác là “quan sát kế tiếp trong bộ dữ liệu sau khi ghép”, đồng thời nêu rằng một số bước không tương ứng một phiên đồng liên tiếp.

### 3.2. Nguồn dữ liệu cần mô tả cụ thể hơn

**Vị trí:** trang 3, mục III-A và Bảng I.

**Mức độ:** cao. **Phân loại:** bổ sung thông tin tái lập.

“Investing.com” chưa đủ để xác định cùng một chuỗi có thể được tải lại như thế nào. Giá hàng hóa có thể khác theo hợp đồng, sàn, quy ước liên tục và thời điểm đóng cửa. Báo cáo cũng đã đúng khi nhận diện giới hạn về múi giờ; cần đưa thông tin đó vào giao thức dữ liệu.

**Nên bổ sung:** tên và mã sản phẩm/hợp đồng, sàn, đơn vị, loại giá, ngày tải, múi giờ và thời điểm đóng cửa; cách xử lý chuỗi liên tục hoặc chuyển hợp đồng nếu có; quy tắc ghép và xử lý thiếu dữ liệu; đường dẫn dữ liệu hoặc hướng dẫn truy xuất khi quyền sử dụng cho phép. Tránh kết luận chống rò rỉ thời gian tuyệt đối trước khi xác minh các thời điểm công bố/đóng cửa.

### 3.3. Diễn giải kiểm định tính dừng và độ biến động

**Vị trí:** trang 3–4, mục III-B và Bảng III.

**Mức độ:** trung bình–cao. **Phân loại:** cần chỉnh cách diễn đạt.

- ADF và KPSS cung cấp bằng chứng **phù hợp với** nhận định giá có nghiệm đơn vị và sai phân có tính dừng theo các kiểm định được dùng; chúng không chứng minh chắc chắn chuỗi là I(1) hay hoàn toàn dừng trong mọi khía cạnh. Báo cáo cũng ghi nhận ARCH và thay đổi độ phân tán.
- Đoạn văn nói “**phương sai** ... tăng +28,3% đến +94,3%”, trong khi Bảng III ghi “**Tăng Std**”, tức độ lệch chuẩn. Kiểm tra phép tính, rồi thống nhất thuật ngữ. Brown–Forsythe là kiểm định độ phân tán, không tự đưa ra tỷ lệ tăng phần trăm.
- Nêu cấu hình ADF/KPSS, thành phần hằng số hoặc xu hướng và cách chọn độ trễ để người đọc có thể đánh giá.

**Cách viết gợi ý:** “Kết quả ADF và KPSS phù hợp với giả thuyết chuỗi giá có nghiệm đơn vị và sai phân có tính dừng theo các kiểm định đã sử dụng; tuy nhiên, biến động theo thời gian vẫn là một hạn chế đáng lưu ý.”

## 4. Residual: kết quả chính cần được trình bày chính xác

### 4.1. MinMax không tự chặn dự báo trong [0,1]

**Vị trí:** trang 1, Giới thiệu; trang 7, mục V-A; trang 12, Kết luận.

**Mức độ:** rất cao. **Phân loại:** lỗi giải thích kỹ thuật.

Báo cáo cho rằng các mạng Direct không thể ngoại suy ra ngoài `[0,1]` vì dùng MinMaxScaler fit trên train. Bản thân phép biến đổi MinMax không bắt buộc giá trị ngoài miền train phải nằm trong khoảng đó; đầu ra tuyến tính cũng không mặc nhiên bị chặn trong `[0,1]`. Khả năng ngoại suy thực tế còn phụ thuộc kiến trúc, hàm kích hoạt, dữ liệu và cách huấn luyện.

**Điều vẫn có thể giữ:** trong các thí nghiệm được báo cáo, Direct có MAE lớn hơn và hình minh họa cho thấy dự báo bị thấp trong giai đoạn giá vượt vùng huấn luyện. Đó là kết quả quan sát có ích.

**Cách viết gợi ý:** “Các mô hình Direct trong thí nghiệm dự báo thấp khi giá kiểm thử vượt vùng giá huấn luyện. Kết quả gợi ý khả năng tổng quát hóa ngoài miền huấn luyện còn hạn chế; cần thí nghiệm bổ sung để phân định vai trò của chuẩn hóa, kiến trúc và hàm kích hoạt.”

Ở kết luận, đổi “khắc phục mất khả năng ngoại suy” thành “giảm sai số trong các giai đoạn được khảo sát”. Nếu muốn khẳng định nguyên nhân, cần thí nghiệm đối chứng phù hợp.

### 4.2. Phân biệt kết quả MAE với kết luận kiểm định

**Vị trí:** trang 1, Tóm tắt; trang 7–8, mục V-A và Bảng V; trang 12, Kết luận.

**Mức độ:** rất cao. **Phân loại:** cần sửa kết luận.

Bảng V cho thấy Residual có MAE thấp hơn Direct ở các cặp được liệt kê, nhưng hai dòng Walk-Forward có `p_Holm = 0,0625`, chưa đạt ngưỡng 0,05. “100% cặp có MAE thấp hơn” không đồng nghĩa mọi so sánh đều có ý nghĩa thống kê sau hiệu chỉnh. Ngoài ra, seed và cấu hình chia sẻ dữ liệu nên các cặp không mặc nhiên độc lập.

**Cách viết gợi ý:** “Residual có MAE thấp hơn Direct trong tất cả các cặp được khảo sát. Hai so sánh Walk-Forward với sáu cặp chưa đạt mức ý nghĩa 0,05 sau hiệu chỉnh Holm; các p-value gộp nhiều cấu hình cần được diễn giải thận trọng do phụ thuộc dữ liệu.”

Đổi “804 cặp kiểm định” thành “804 cặp so sánh MAE”, sau khi xác nhận phép đếm; nêu riêng số phép kiểm định. Giữ kết quả Residual nổi bật và trình bày rõ phạm vi mà mức giảm sai số được quan sát.

### 4.3. Làm rõ giá trị thực tế của Residual

**Vị trí:** trang 7–10 và Kết luận.

**Mức độ:** cao. **Phân loại:** đề xuất trình bày.

Residual neo dự báo vào giá quan sát gần nhất và học phần thay đổi. Để người đọc hiểu ý nghĩa của kết quả, nên trình bày thành hai câu hỏi tách biệt:

1. Học biến động có cải thiện so với học mức giá trực tiếp không?
2. Mức cải thiện đó có duy trì trên các kiến trúc, bộ biến và cửa sổ kiểm thử khác nhau không?

Nên đặt các chỉ số Direct và Residual trong cùng bối cảnh ở bảng hoặc đoạn tóm tắt, đồng thời nêu rõ kiến trúc và tập kiểm thử tương ứng với mức giảm 3,8–18,3 lần.

## 5. TPE-LSTM: trọng tâm về tối ưu siêu tham số

### 5.1. Giữ phát hiện validation và test khác nhau, nhưng giảm mức khẳng định thống kê

**Vị trí:** trang 6, mục IV-B; trang 8–9, Bảng VI và mục V-B; trang 12, Kết luận.

**Mức độ:** rất cao. **Phân loại:** cần chỉnh diễn giải; kiểm tra lại đơn vị phân tích.

Việc TPE thắng 26/30 lượt validation Direct nhưng không chứng tỏ ưu thế chung trên test là một đóng góp có ích. Tuy nhiên, kết luận SA nhỉnh hơn dựa trên 180 lượt gồm bộ biến, bối cảnh và seed: các lượt này chia sẻ dữ liệu, còn tập test lại lồng nhau. Không thể xem 180 lượt là 180 bằng chứng độc lập chỉ vì có 180 giá trị MAE.

**Nên sửa:**

- Báo cáo riêng kết quả validation và test, các số thắng và chênh lệch MAE thực tế.
- Nêu chênh lệch trung bình Residual `0,00014 USD/lb` cùng giới hạn phụ thuộc dữ liệu; coi `p = 0,0132` là kết quả theo cách gộp hiện tại, không khẳng định mạnh tính tổng quát.
- Trình bày phân tích theo cửa sổ test, bộ biến và seed; nếu có thể, bổ sung khoảng bất định hoặc phương pháp so sánh có tính đến phụ thuộc theo thời gian.
- Tránh dùng kết quả trên test để lựa chọn lại phương pháp rồi báo cáo cùng test như bằng chứng hoàn toàn độc lập.

**Cách viết gợi ý:** “Trong thiết kế khảo sát này, TPE cải thiện validation Direct ở nhiều lượt nhưng chưa thể hiện ưu thế nhất quán trên test. Ở Residual, MAE trung bình của SA thấp hơn rất nhỏ; mức độ chắc chắn của so sánh gộp cần được đánh giá thận trọng do các lượt chia sẻ dữ liệu.”

### 5.2. Làm rõ ngân sách và đại lượng so sánh

**Vị trí:** trang 6 và Bảng VI trang 8.

**Mức độ:** trung bình. **Phân loại:** tăng khả năng tái lập và nhất quán.

Mô tả cả hai bộ tối ưu dùng 16 trial × 15 epoch và cùng không gian tìm kiếm là điểm mạnh. Cần bổ sung cách khởi tạo, seed, lịch nhiệt của SA, điều kiện Optuna/TPE, thời điểm khóa siêu tham số và chính xác dữ liệu validation. “Cùng số trial” không nhất thiết là cùng tổng chi phí tính toán, do cấu hình có thời gian chạy khác nhau; nên trình bày thời gian đo được như báo cáo đã làm.

Bảng VI đặt chung tên “trung vị chênh” cho **hiệu hai trung vị** ở dòng tổng hợp và **trung vị các hiệu ghép cặp** ở từng FS. Hai đại lượng khác nhau. Đổi nhãn/tách cột, hoặc tính lại cùng một đại lượng cho các dòng.

## 6. iTransformer: trọng tâm kiến trúc mới

### 6.1. Nêu đúng đóng góp và kết quả quan sát

**Vị trí:** trang 6, mục IV-C; trang 9–12, Bảng VII, IX, XI, XII.

**Mức độ:** cao. **Phân loại:** đề xuất làm rõ trọng tâm.

Mô tả đảo trục để mỗi chuỗi biến thành một token và lưu ý trường hợp FS01 chỉ có một token là những điểm tốt. Kết quả iTransformer có MAE trung bình thấp nhất trong nhóm holdout 5 seed được khảo sát cũng đáng báo cáo, kèm điều kiện và giới hạn của phép so sánh.

**Nên làm rõ:**

- Số lượt dùng trong bảng chính, cách lấy trung bình theo seed và theo 36 cấu hình; phân biệt với 12 bối cảnh mở rộng.
- Kết quả theo từng FS và từng cửa sổ, nhất là FS01 một biến so với các bộ nhiều biến, để độc giả thấy kiến trúc liên biến có đem lại lợi ích trong thiết kế này hay không.
- Sự khác nhau về ngân sách, số tham số, seed và quy trình chọn mô hình giữa các phương pháp. Không suy luận ưu thế kiến trúc chung nếu điều kiện chưa tương đương.
- Các bảng so sánh cần phân biệt MAE trung bình thấp hơn với khác biệt có ý nghĩa thống kê; hai điều này khác nhau.

**Cách viết gợi ý:** “Trong nhóm holdout chạy năm seed được khảo sát, iTransformer có MAE trung bình thấp nhất trong các mô hình học máy được so sánh. Kết quả cần được diễn giải theo từng cấu hình và trong giới hạn của các tập kiểm thử lồng nhau.”

### 6.2. Đặt kiểm định gộp đúng vai trò

**Vị trí:** trang 10–12, mục V-F và Bảng XII.

**Mức độ:** cao. **Phân loại:** cần chỉnh kết luận.

Báo cáo đã chủ động chỉ ra sự nhạy cảm khi đổi đơn vị ghép cặp và phụ thuộc giữa các tập test; đây là phần có giá trị. Nên nhất quán dùng chính hạn chế này khi diễn giải kết luận iTransformer “thắng” mô hình khác theo Wilcoxon gộp. Tách kết quả theo bộ biến/cửa sổ và giải thích rõ `p` gốc hay `p_Holm`, tập giả thuyết hiệu chỉnh, đơn vị ghép cặp. Không dùng p-value rất nhỏ từ nhiều quan sát phụ thuộc như bằng chứng duy nhất về ưu thế tổng quát.

## 7. Các phương pháp bổ trợ và giao thức đánh giá

### 7.1. Tách công thức Residual và Hybrid ARIMA–GRU

**Vị trí:** trang 5, công thức (2); trang 7, mục IV-E.

**Mức độ:** cao. **Phân loại:** chưa thống nhất về công thức.

Residual dự báo thay đổi giá có dạng `ŷ_t = y_(t−1) + ĝ_t`; Hybrid có dạng `ŷ_t = L̂_t + N̂_t`. Chỉ trong trường hợp dự báo ARIMA bằng giá gần nhất thì hai mốc cộng mới trùng nhau. Báo cáo cũng nêu một số mốc chọn ARIMA(2,1,2), vì vậy không nên gộp hai trường hợp vào một công thức mà không giải thích.

**Nên sửa:** trình bày hai công thức riêng và giải thích trường hợp đặc biệt ARIMA(0,1,0) dự báo bằng giá gần nhất khi cấu hình phù hợp, chẳng hạn không có drift. Mô tả phần dư train được tạo bằng dự báo tuần tự một bước hay fitted residual, và tham số ARIMA được ước lượng trên đoạn nào. Đây là điểm cần kiểm tra, không thể suy ra đã có rò rỉ chỉ từ PDF.

### 7.2. Làm rõ Walk-Forward trong từng phiên

**Vị trí:** trang 6–7, mục IV-D và IV-E.

**Mức độ:** cao. **Phân loại:** cần xác minh quy trình.

Báo cáo nêu refit mỗi 40 hoặc 63 phiên. Cần nói rõ giữa các lần refit, dự báo một bước ở ngày `t` có sử dụng quan sát thực tế đến `t−1` hay toàn bộ khối được dự báo từ đầu; hai cách có lượng thông tin khác nhau. Mô tả tương tự cho cập nhật trạng thái ARIMA. Giải thích thêm scaler được fit ở từng lần refit và các quan sát mới được đưa vào cửa sổ ra sao.

### 7.3. Tránh xem p-value lớn là bằng chứng hai mô hình tương đương

**Vị trí:** trang 8–9, mục V-B/V-C; trang 11, Bảng VIII.

**Mức độ:** cao. **Phân loại:** lỗi diễn giải.

Thay “hòa hoàn toàn” bằng “chưa đủ bằng chứng kết luận hai phương pháp khác nhau” và “không khác biệt thống kê” bằng “chưa phát hiện khác biệt có ý nghĩa thống kê”. Nếu muốn kết luận tương đương, cần xác định trước ngưỡng khác biệt có ý nghĩa thực tế và dùng phân tích tương đương phù hợp.

### 7.4. Ví dụ xác suất 30,2% cần giả định độc lập

**Vị trí:** trang 10–11, mục V-F.

**Mức độ:** trung bình. **Phân loại:** lỗi diễn đạt thống kê.

Công thức `1 − (1 − 0,05)^7 ≈ 30,2%` là ví dụ trong điều kiện các kiểm định độc lập, với xác suất sai loại I 0,05 ở mỗi kiểm định liên quan. Các kiểm định trong báo cáo dùng chung dữ liệu nên không thể coi đây là xác suất thực tế hoặc cận trên chung.

**Cách viết gợi ý:** “Nếu bảy kiểm định độc lập và các giả thuyết không đều đúng, xác suất có ít nhất một sai lầm loại I là khoảng 30,2%. Các kiểm định trong nghiên cứu có thể phụ thuộc nhau, nên con số này chỉ có tính minh họa.”

### 7.5. Giới hạn kết luận từ Granger, DA và các mốc chia

**Vị trí:** trang 9–10, mục V-C đến V-E; trang 13.

**Mức độ:** trung bình. **Phân loại:** giảm mức khẳng định.

- Granger và tương quan trễ cho thấy tín hiệu tuyến tính được khảo sát yếu; chúng chưa chứng minh nguyên nhân khiến mọi biến ngoại sinh không giúp ích hoặc loại trừ tín hiệu phi tuyến.
- DA gần 50% không đủ chứng minh giá đồng tuân theo bước ngẫu nhiên. Nên bổ sung tỷ lệ ngày tăng/giảm thực tế làm cơ sở diễn giải nếu dùng DA.
- Các mốc chia thay đổi đồng thời độ dài train và đoạn test. Không nên quy xu hướng MAE chỉ cho dữ liệu huấn luyện dài hơn. Nếu muốn kiểm tra tác động này, giữ cùng test và thay đổi lịch sử train.
- “FS01 ổn định nhất” hoặc “Expanding ổn định nhất” cần định nghĩa độ ổn định và cung cấp thước đo; nếu chưa có, trình bày các MAE quan sát được của FS01 và nêu rằng Expanding có MAE thấp nhất ở 6/7 mô hình tại mốc 90/10.

## 8. Lỗi nhất quán, văn phong và tài liệu tham khảo

| Vị trí | Vấn đề | Hướng sửa |
|---|---|---|
| Trang 3, III-A | “ghép theo giao ngày giao dịch chung” lặp và khó đọc. | “ghép theo các ngày giao dịch chung”. |
| Trang 3–4, Hình 1 | Gọi là diễn biến “sáu bộ đặc trưng” nhưng nội dung dường như là sáu chuỗi hàng hóa. | Kiểm tra hình và đổi thành “sáu chuỗi hàng hóa” nếu đúng. |
| Trang 4, III-C | Expanding mô tả đến ranh giới test, còn scaler fit trước validation. | Nêu riêng train, validation, phần fit scaler, early stopping và có/không refit train + validation. |
| Trang 5, III-C | Câu “mỗi mô hình ... hai chế độ” dễ hiểu rằng mọi mô hình đều có cặp Direct/Residual tương ứng. | Nêu đúng các cặp được chạy; phân biệt Ridge và Hybrid. |
| Trang 6, Bảng IV | Dòng PP1 “1 seed holdout” có thể gây nhầm với SA-LSTM trong PP2 chạy năm seed. | Ghi rõ phạm vi từng nhánh và số seed. |
| Trang 8, Bảng VI | “Trung vị chênh” dùng hai cách tính. | Tách cột hoặc dùng cùng định nghĩa khi tính lại. |
| Trang 9–10, Bảng VII | Các kết luận so sánh cần phân biệt mức MAE và ý nghĩa thống kê. | Định nghĩa tiêu chí so sánh ngay dưới bảng; tách hai khái niệm. |
| Trang 11, Bảng IX và trang 12, Bảng XI | SA-LSTM cùng mốc 90/10 Expanding: `0,08393` so với `0,08394`. | Đối chiếu CSV và làm tròn nhất quán; có thể chỉ là khác quy trình làm tròn. |
| Trang 11–12, mục V-F | Một số p-value so sánh ở các đơn vị ghép cặp chưa được gắn nhãn rõ. | Nêu p gốc/đã hiệu chỉnh, họ kiểm định và đơn vị ghép cặp. |
| Trang 1, nguồn [1] | Dự báo nhu cầu đồng 275%–350% chưa nêu năm cơ sở. | Ghi rõ so với năm 2010 và tùy kịch bản. Tham khảo [thông tin nguồn bài báo](https://cris.unibo.it/handle/11585/597327). |

## 9. Gợi ý bố cục và thông điệp sau khi chỉnh

Để báo cáo bám sát trọng tâm đồ án, có thể sắp xếp phần kết quả theo mạch sau:

1. **Dữ liệu và bài toán:** nguồn, lịch giao dịch, khoảng trống, tầm dự báo và quy trình chống rò rỉ.
2. **Residual:** so sánh với Direct để thấy tác động của mục tiêu học qua các kiến trúc và bối cảnh.
3. **TPE-LSTM:** nêu thiết kế so sánh SA–TPE, kết quả validation và test, độ lớn chênh lệch và giới hạn thống kê.
4. **iTransformer:** giải thích kiến trúc, đối chiếu với các mô hình cùng điều kiện, phân tích theo số biến và cửa sổ.
5. **Các phương pháp bổ trợ:** dùng Walk-Forward và Hybrid để kiểm tra độ bền hoặc mở rộng góc nhìn, giữ thông tin cần thiết mà không lấn át hai điểm nhấn chính.
6. **Kết luận:** trình bày phát hiện có điều kiện theo dữ liệu và giao thức khảo sát; ghi rõ hạn chế mà không phủ nhận giá trị của kết quả.

**Đoạn kết luận tham khảo, cần đối chiếu lại sau khi kiểm tra dữ liệu và thống kê:**

> “Trên bộ dữ liệu và các cấu hình được khảo sát, học thay đổi giá cho sai số thấp hơn dự báo mức giá trực tiếp. TPE cho kết quả validation tốt hơn trong nhiều lượt nhưng lợi thế không chuyển nhất quán sang test; iTransformer có MAE trung bình thấp nhất trong nhóm mô hình holdout chạy năm seed được so sánh. Các kết quả cần được diễn giải trong giới hạn của lịch giao dịch sau khi ghép dữ liệu, các tập test lồng nhau và sự phụ thuộc giữa các lượt chạy.”

## 10. Danh sách kiểm tra trước khi nộp

- [ ] Xác minh ba khoảng trống dữ liệu và định nghĩa nhãn một phiên; ghi rõ tác động hoặc giới hạn.
- [ ] Kiểm tra mã tạo cửa sổ, chia train/validation/test, scaler và dự báo Walk-Forward.
- [ ] Sửa giải thích sai về MinMax; giữ lại kết quả Direct/Residual quan sát được.
- [ ] Phân biệt kết quả MAE với kết luận có ý nghĩa thống kê.
- [ ] Rà soát tất cả p-value gộp có dùng chung ngày test hoặc seed; mô tả mức phụ thuộc.
- [ ] Trình bày kết quả TPE và iTransformer theo đúng phạm vi, điều kiện và độ lớn chênh lệch.
- [ ] Tách công thức học sai phân và Hybrid ARIMA–GRU; xác minh cách tạo phần dư.
- [ ] Thống nhất thuật ngữ Std/phương sai, định nghĩa “ổn định”, “thắng”, p gốc/p hiệu chỉnh và quy tắc làm tròn.
- [ ] Bổ sung thông tin nguồn, thời điểm dữ liệu, tham số và hướng dẫn tái lập.
- [ ] Kiểm tra lại hình, công thức và tài liệu tham khảo trong bản PDF cuối; quá trình trích xuất văn bản có một số ký tự không giải mã được.

---

**Giới hạn của bản phản biện:** Các nhận xét trên dựa chủ yếu vào nội dung PDF và đối chiếu chọn lọc nguồn [1]. Chưa chạy lại mã, chưa kiểm tra dữ liệu gốc, chưa xác minh độc lập toàn bộ số liệu, p-value hoặc 21 tài liệu tham khảo. Những điểm được đánh dấu “cần kiểm tra” không phải kết luận rằng thực nghiệm đã sai.
