# Feedback phản biện slide 21–27

Nguồn: [Deck Canva của nhóm](https://www.canva.com/design/DAHcMiyh71M/P8weGbBzRIOHiNFeoKKCtg/edit).

Đánh số theo trang thực tế trong Canva, vì số ở chân slide chưa thống nhất. Trang 21 là trang chuyển phần; nội dung cần phản biện tập trung ở trang 22–25.

Điểm cần xem xét nhất là cách suy từ bảng xếp hạng và p-value sang kết luận về mô hình. Các nhận xét dưới đây phân biệt thiếu bằng chứng với lỗi đã xác định; không mặc nhiên xem toàn bộ kết quả thực nghiệm là sai.

## 1. Slide 22: Dẫn đầu các mạng nhưng vẫn thua naïve

Slide ghi iTransformer Residual có MAE **0,077976**, trong khi đường naïve là **0,074691**. Nếu hai số được tổng hợp trên cùng cấu hình và cùng trọng số, MAE của iTransformer cao hơn khoảng **4,4%**.

**Câu hỏi phản biện:**

> Mô hình dẫn đầu của nhóm vẫn có sai số cao hơn cách lấy giá hôm trước. Vậy thực nghiệm chứng minh mạng học được tín hiệu dự báo bổ sung nào? Hay chủ yếu chứng minh Residual giúp mô hình tiến gần baseline?

Slide đã thừa nhận “chưa vượt Naïve”, nên không thể nói nhóm che giấu baseline. Tuy nhiên, kết quả này cần quyết định thông điệp chính, thay vì phần lớn sự chú ý dành cho việc mạng nào đứng đầu.

**Đề nghị chỉnh:** Đưa naïve vào bảng đối chiếu chính; xác nhận cùng timestamp và trọng số tổng hợp; báo cáo chênh lệch MAE so với naïve và kiểm định phù hợp. Kết luận rõ rằng dẫn đầu trong nhóm mạng chưa đồng nghĩa với cải thiện dự báo so với baseline.

## 2. Slide 23: Giả định của Wilcoxon trên 24 cấu hình

24 cấu hình đến từ bốn bộ biến và sáu bối cảnh, nhưng dùng chung chuỗi Copper. Các cửa sổ test có chồng lấn, và nhiều cấu hình chỉ thay cách huấn luyện.

**Câu hỏi phản biện:**

> Nhóm xử lý sự phụ thuộc giữa 24 chênh lệch MAE như thế nào? Vì sao có thể dùng chúng như các quan sát độc lập trong Wilcoxon?

[Tài liệu SciPy về Wilcoxon](https://docs.scipy.org/references/scipy/reference/generated/scipy.stats.wilcoxon.html) nêu giả định các chênh lệch độc lập và cùng phân phối. **Hiệu chỉnh Holm xử lý nhiều phép thử; nó không sửa sự phụ thuộc bên trong mẫu của từng phép thử.**

Chưa đủ cơ sở để tuyên bố mọi kết quả đều sai, nhưng cần biện minh trước khi dùng p-value để khẳng định “thắng có ý nghĩa”.

**Đề nghị chỉnh:** Nêu rõ đơn vị phân tích và giới hạn suy luận; bổ sung kiểm tra độ nhạy có xét phụ thuộc, chẳng hạn block bootstrap trên chuỗi chênh lệch loss với cách tổng hợp được xác định trước. Không coi các cấu hình chồng lấn là những lần kiểm chứng thị trường độc lập.

## 3. Slide 24: 60 cặp không đồng nghĩa với 60 lần kiểm chứng độc lập

Slide gộp **2 split × 6 FS × 5 seed = 60 cặp**. Năm seed đo sự biến động do huấn luyện trên dữ liệu đã chọn; chúng không tạo ra năm lịch sử thị trường mới. Sáu FS cũng dự báo cùng những phiên giá.

**Câu hỏi phản biện:**

> Đơn vị suy luận thống kê của nhóm là seed, cấu hình hay giai đoạn thị trường? Kết luận đang nói về độ ổn định khi train lại, hay khả năng tổng quát sang dữ liệu mới?

Số dòng lớn hơn không tự động làm bằng chứng mạnh hơn nếu chưa xét cấu trúc nhóm và sự phụ thuộc. Seed có thể cung cấp bằng chứng về ngẫu nhiên huấn luyện có điều kiện trên dữ liệu cố định, nhưng không thay thế việc đánh giá qua các giai đoạn thị trường.

**Đề nghị chỉnh:** Tách kết quả về độ ổn định giữa seed khỏi kết quả về độ bền ngoài mẫu; biện minh cách gộp FS, split và seed; bổ sung phân tích có xét cấu trúc nhóm hoặc chênh lệch loss theo thời gian.

## 4. Slide 24: “Thắng 31–29” nhưng MAE trung bình cao hơn

Đối chiếu với WF Expanding:

| Đại lượng | iTransformer | WF Expanding |
| --- | ---: | ---: |
| MAE trung bình | 0,07612 | **0,07388** |
| Số cặp MAE thấp hơn | 31 | 29 |

iTransformer thắng nhiều cặp hơn một chút, nhưng MAE trung bình cao hơn khoảng **3%**. Hai điều này có thể cùng xảy ra: thắng nhỏ ở nhiều cặp, thua lớn ở vài cặp.

**Câu hỏi phản biện:**

> Nếu tiêu chí chính là MAE trung bình, tại sao thông điệp nhấn mạnh iTransformer thắng 31–29, trong khi WF Expanding có MAE trung bình thấp hơn?

**Đề nghị chỉnh:** Báo cáo đồng thời số cặp thắng, chênh lệch MAE trung bình, trung vị và phân bố chênh lệch. Tránh dùng từ “thắng” mà không chỉ rõ đang nói về số cặp hay độ lớn sai số.

Nguồn đối chiếu: `results/group_benchmark/group_wilcoxon_signed_rank_tests.csv`.

## 5. Slide 23–24: Không có ý nghĩa thống kê không chứng minh tương đương

Slide 23 dùng “chưa khác biệt có ý nghĩa” là thận trọng. Tuy nhiên, khi thuyết trình, không nên chuyển thành “hai mô hình tương đương” hoặc “hòa” theo nghĩa đã chứng minh ngang nhau.

**Câu hỏi phản biện:**

> Nhóm đã kiểm định tương đương với biên sai khác chấp nhận được chưa, hay chỉ chưa bác bỏ giả thuyết không?

**p = 1,000 không có nghĩa là xác suất hai mô hình ngang nhau bằng 100%.** Wilcoxon cũng không trực tiếp kiểm định rằng hai MAE trung bình bằng nhau. Không thể dùng p-value này để xóa đi chênh lệch MAE trung bình ở mục 4.

**Đề nghị chỉnh:** Dùng thống nhất “chưa đủ bằng chứng về khác biệt theo kiểm định này”. Nếu muốn khẳng định tương đương về thực tiễn, cần xác định biên tương đương và phương pháp đánh giá tương ứng.

## 6. Slide 22–24: Thay đổi phạm vi so sánh

Slide 22–23 dùng **4 FS có Copper × 6 bối cảnh**, lấy trung bình qua seed. Slide 24 chuyển sang **6 FS × 2 split**, giữ các cặp theo seed và bổ sung đối chiếu Walk-Forward.

**Câu hỏi phản biện:**

> Vì sao thay đổi đồng thời bộ biến, bối cảnh và cách gộp seed giữa các bảng? Kết luận nào là kết quả chính, và nó nhạy đến đâu với cách chọn panel?

Các bảng không nhất thiết mâu thuẫn, vì chúng trả lời những câu hỏi khác nhau. Tuy nhiên, không nên nối chúng thành một chuỗi bằng chứng duy nhất rằng iTransformer tốt nhất.

**Đề nghị chỉnh:** Ghi rõ phạm vi và câu hỏi nghiên cứu của từng bảng; xác định panel chính; trình bày các panel còn lại như phân tích độ nhạy. Không suy đoán có chọn lọc kết quả nếu chưa có bằng chứng.

## 7. Slide 22: Các baseline Residual đơn giản nằm ngoài bảng chính

Bảng chính có nhiều nhánh Direct sai số lớn, nhưng không có LSTM Residual, GRU Residual và Ridge Residual của PP1. Thiếu đủ năm seed có thể là lý do hợp lý để tạo panel cân bằng, nhưng giới hạn ý nghĩa của chữ “dẫn đầu”.

**Câu hỏi phản biện:**

> iTransformer dẫn đầu toàn bộ mô hình được khảo sát, hay chỉ dẫn đầu nhóm có đủ năm seed? Khi đưa các baseline Residual đơn giản vào, lợi thế còn lại là bao nhiêu?

Báo cáo trong repo có phân tích seed 42: iTransformer chưa khác biệt có ý nghĩa với LSTM Residual và GRU Residual. Đây là kết quả đáng đưa vào kết luận, đồng thời phải nêu giới hạn một seed.

**Đề nghị chỉnh:** Ghi “dẫn đầu mô tả trong panel đang xét”; bổ sung bảng độ nhạy với PP1 và nêu rõ các baseline chưa đủ seed, thay vì suy rộng thành ưu thế trước toàn bộ mô hình.

Nguồn đối chiếu: `docs/reports/pp01/BAO_CAO_COPPER_INPUT_VA_XEP_HANG_WILCOXON.md`.

## 8. Slide 23: Thắng Direct chưa cô lập ưu thế của kiến trúc

Các mức giảm 75–94% rất lớn, nhưng so iTransformer **Residual** với mạng **Direct** thay đổi cả kiến trúc lẫn cách đặt mục tiêu.

**Câu hỏi phản biện:**

> Bao nhiêu phần cải thiện đến từ attention của iTransformer, bao nhiêu đến từ việc cộng lại giá phiên trước? Khi tất cả cùng dùng Residual, iTransformer còn hơn LSTM, GRU hoặc Ridge bao nhiêu?

Thắng Direct có thể là bằng chứng mạnh cho cách đặt bài toán, nhưng chưa cô lập được lợi ích của Transformer.

**Đề nghị chỉnh:** Tách đối chứng về target khỏi đối chứng về kiến trúc. Để kết luận về kiến trúc, so các mô hình dưới cùng cách đặt target, dữ liệu và điều kiện đánh giá; báo cáo cả ngân sách huấn luyện và tuning khi chúng khác nhau.

## 9. Slide 25: Hạn chế chưa khớp với các kiểm định đã trình bày

Slide ghi “Wilcoxon trên 5 seed có lực kiểm định thấp”, trong khi hai trang trước trình bày kiểm định trên **24 cấu hình** và **60 cặp**.

**Câu hỏi phản biện:**

> Wilcoxon chính xác đang chạy trên năm seed, 24 MAE đã gộp seed hay 60 MAE chưa gộp? Hạn chế nào ứng với từng phép kiểm định?

**Đề nghị chỉnh:** Mô tả đúng mẫu của từng phép kiểm định. Bổ sung các giới hạn quan trọng: sự phụ thuộc giữa cấu hình, phạm vi suy luận trên một chuỗi thị trường và việc mô hình dẫn đầu chưa vượt naïve.

Câu “THÔNG ĐIỆP CHÍNH: Đóng bài bằng…” là lời hướng dẫn người soạn slide, nên bỏ khỏi bản thuyết trình cuối. Thống nhất lại số trang và tên phần ở chân slide.

## Ba câu ưu tiên khi phản biện trực tiếp

1. **Mô hình tốt nhất vẫn thua naïve, vậy tín hiệu dự báo bổ sung nằm ở đâu?**
2. **24 hoặc 60 cặp có phụ thuộc; nhóm biện minh giả định của Wilcoxon thế nào?**
3. **Vì sao nhấn mạnh thắng 31–29 khi MAE trung bình lại kém WF Expanding?**

Ba câu lần lượt kiểm tra giá trị thực nghiệm, tính hợp lệ của suy luận thống kê và cách diễn giải kết quả.
