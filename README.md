# NewsClassifier — Phân loại bài báo tiếng Việt

NewsClassifier xếp một bài báo tiếng Việt vào một trong bốn nhóm chủ đề. Mô hình học máy (TF-IDF + Linear SVM) được huấn luyện trên khoảng 156 nghìn bài báo điện tử, rồi được đưa vào một website dạng khung chat: người dùng dán bài, gửi đường dẫn hoặc đính kèm tệp, web trả lời bằng thẻ xem trước bài báo cùng xác suất của từng nhóm.

**Kết quả trên tập test (33.435 bài): Macro-F1 0,943 · Accuracy 0,952.**

| Mã | Nhóm | Phạm vi |
| --- | --- | --- |
| 0 | Đời sống – Giáo dục – Xã hội | Đời sống, giáo dục, sức khỏe cộng đồng, thời sự, chính trị, pháp luật, giao thông, môi trường |
| 1 | Khoa học – Công nghệ – Kỹ thuật | Nghiên cứu, phát minh, công nghệ, phương pháp và giải pháp kỹ thuật trong mọi ngành |
| 2 | Văn hóa – Thể thao – Giải trí | Văn hóa, nghệ thuật, di sản, lễ hội, thể thao, điện ảnh, âm nhạc, người nổi tiếng |
| 3 | Khác | Kinh tế, kinh doanh, tài chính, thị trường, bất động sản và nội dung ngoài ba nhóm trên |

Bài được gán nhãn theo **trọng tâm** của bài, không theo một từ khóa đơn lẻ. Cùng một ngành có thể thuộc nhiều nhóm: *"Ứng dụng tưới tự động trong trồng rau"* thuộc nhóm 1, *"Giá lúa tăng, xuất khẩu gạo kỷ lục"* thuộc nhóm 3, *"Đời sống nông dân sau thiên tai"* thuộc nhóm 0, *"Lễ hội mừng lúa mới"* thuộc nhóm 2.

## Chạy nhanh

Repo đã có sẵn **mô hình đã huấn luyện** (`Model/artifacts/`), nên tải về là chạy được, không cần dữ liệu hay huấn luyện lại.

1. Cài **Python 3.11 trở lên** từ [python.org](https://www.python.org/downloads/). Trên Windows, tick **Add python.exe to PATH** khi cài.
2. Tải mã nguồn: nút **Code → Download ZIP** trên GitHub rồi giải nén, hoặc `git clone <địa-chỉ-repo>`.
3. Mở terminal trong thư mục dự án và chạy:

       python start.py

   Trên Windows cũng có thể bấm đúp `start.py`. Lần đầu, script tự tạo môi trường `.venv` và cài thư viện (vài phút), sau đó chạy web và mở http://127.0.0.1:8000. Dừng bằng Ctrl+C.

Muốn người khác dùng thử qua internet: `python start.py` thay bằng **`python share.py`** — script in ra một link `https://….trycloudflare.com` để gửi đi (xem [mục 3](#3-đưa-web-lên-mạng)).

| Lệnh | Tác dụng |
| --- | --- |
| `python start.py` | Chạy web trên máy, mở trình duyệt |
| `python start.py --port 8080` | Đổi cổng (cổng 8000 bận thì script tự chọn cổng kế tiếp) |
| `python start.py --lan` | Cho máy khác cùng Wi-Fi/LAN mở web; script in địa chỉ để truy cập |
| `python start.py --no-browser` | Không tự mở trình duyệt |
| `python share.py` | Chạy web và mở link chia sẻ công khai tạm thời |

Trên macOS/Linux, dùng `python3` nếu lệnh `python` không có.

---

## Mục lục

- [Chạy nhanh](#chạy-nhanh)
1. [Mô hình](#1-mô-hình)
   - [Toàn cảnh quy trình](#11-toàn-cảnh-quy-trình)
   - [Dữ liệu](#12-dữ-liệu)
   - [Tiền xử lý văn bản](#13-tiền-xử-lý-văn-bản)
   - [Biểu diễn TF-IDF](#14-biểu-diễn-tf-idf)
   - [So sánh ba thuật toán](#15-so-sánh-ba-thuật-toán)
   - [Kết quả trên tập test](#16-kết-quả-trên-tập-test)
   - [Hiệu chỉnh xác suất](#17-hiệu-chỉnh-xác-suất)
   - [Bài nghiên cứu khoa học](#18-bài-nghiên-cứu-khoa-học)
   - [Giới hạn của mô hình](#19-giới-hạn-của-mô-hình)
   - [Huấn luyện lại](#110-huấn-luyện-lại)
   - [Gói mô hình](#111-gói-mô-hình)
2. [Website](#2-website)
3. [Đưa web lên mạng](#3-đưa-web-lên-mạng)
4. [Cấu trúc thư mục](#4-cấu-trúc-thư-mục)

---

## 1. Mô hình

### 1.1. Toàn cảnh quy trình

Mô hình gồm hai giai đoạn tách biệt.

**Huấn luyện** (một lần, trong `Model/NewsClassifier.ipynb`):

    VietOnlineNews (13 chuyên mục)
      → ánh xạ sang 4 nhóm → làm sạch, lọc trùng
      → tách từ Underthesea → TF-IDF (fit trên train)
      → so sánh Linear SVM / KNN / MLP trên validation → chốt Linear SVM C=1
      → chấm một lần trên test → xuất gói Model/artifacts/

**Dự đoán** (mỗi bài người dùng gửi, trong `Web/backend`):

    Bài báo (tiêu đề + mô tả + nội dung)
      → ghép, chuẩn hóa NFC, chữ thường → tách từ Underthesea
      → TF-IDF (bộ từ vựng đã học) → Linear SVM: 4 điểm quyết định
      → softmax(điểm / T): 4 xác suất đã hiệu chỉnh
      → bộ nhận diện bài nghiên cứu khoa học (nếu khớp: nhóm 1)
      → nhãn cuối cùng + xác suất + ghi chú

Gói mô hình chỉ khoảng 0,9 MB. Web nạp nó vào RAM một lần khi khởi động; mỗi bài mất khoảng 30 ms để phân loại.

### 1.2. Dữ liệu

| Mục | Giá trị |
| --- | --- |
| Bộ dữ liệu | [`VLUS06/VietOnlineNews`](https://huggingface.co/datasets/VLUS06/VietOnlineNews) trên Hugging Face — bài từ VietnamNet, Thanh Niên, Tuổi Trẻ (2023–2025) |
| Phiên bản cố định | revision `bd8d2a865c8981d34cb9d85f69f62bda7c40b520` |
| Tệp dùng | `processed/train.csv`, `dev.csv`, `test.csv` — giữ nguyên cách chia gốc |
| Cột | `id`, `title`, `description`, `content`, `category` |
| Quy mô gốc | 186.010 train · 39.859 validation · 39.860 test |

**Ánh xạ 13 chuyên mục gốc sang 4 nhóm**

| Nhóm | Chuyên mục gốc |
| --- | --- |
| 0 · Đời sống – Giáo dục – Xã hội | Đời sống, Giáo dục, Pháp luật, Sức khỏe, Thời sự |
| 1 · Khoa học – Công nghệ – Kỹ thuật | Khoa học công nghệ |
| 2 · Văn hóa – Thể thao – Giải trí | Giải trí, Thể thao |
| 3 · Khác | Kinh doanh, Bất động sản |
| Chưa dùng | Thế giới, Xe, Du lịch — nội dung trộn nhiều nhóm, chỉ đưa vào khi có nhãn rà thủ công |

Nhãn rà thủ công có thể nạp qua biến `REVIEW_CSV` trong notebook (cột `source_split`, `article_id`, `label_id`) và sẽ thay nhãn ánh xạ sơ bộ.

**Làm sạch và lọc trùng**

- Loại bài có nội dung dưới 100 ký tự hoặc lỗi mã hóa.
- Trùng tuyệt đối: băm nội dung đã chuẩn hóa. Gần trùng: SimHash 64 bit trên bộ ba từ, khoảng cách Hamming ≤ 3 và tỷ lệ độ dài ≥ 0,8.
- Khi trùng giữa các tập, giữ bản ở test, rồi validation, rồi train — để mô hình không "thấy trước" bài trong tập test.

**Số bài sau khi lọc**

| Tập | 0 · Đời sống | 1 · Khoa học | 2 · Văn hóa | 3 · Khác | Tổng |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 62.177 | 14.705 | 51.190 | 27.906 | 155.978 |
| Validation | 13.323 | 3.151 | 10.970 | 5.982 | 33.426 |
| Test | 13.331 | 3.151 | 10.971 | 5.982 | 33.435 |

Dữ liệu lệch: nhóm 1 chỉ chiếm khoảng 9 %, vì vậy mô hình được chọn theo **Macro-F1** (trung bình F1 của bốn nhóm, mỗi nhóm nặng như nhau) chứ không theo accuracy.

### 1.3. Tiền xử lý văn bản

Toàn bộ tiền xử lý nằm trong `Model/artifacts/news_preprocessing.py` — **cùng một tệp** dùng khi huấn luyện và khi web dự đoán, nên không có chuyện xử lý lệch nhau.

1. **Ghép văn bản:** tiêu đề và mô tả được thêm vào đầu thân bài, trừ khi đã xuất hiện nguyên văn trong thân bài.
2. **Chuẩn hóa:** Unicode NFC (dấu tiếng Việt về một dạng), gộp khoảng trắng, chuyển chữ thường.
3. **Tách từ** bằng `underthesea.word_tokenize`: các âm tiết của một từ được nối bằng dấu gạch dưới, ví dụ `chuyển đổi số` → `chuyển_đổi số`. Tiếng Việt viết cách theo âm tiết, nên bước này giúp mô hình nhìn "từ" thay vì từng âm tiết rời rạc.

Tách từ là bước chậm nhất khi huấn luyện (khoảng 20 phút cho tập train), nên notebook chạy song song và lưu cache theo mã băm nội dung vào `data/cache/`.

### 1.4. Biểu diễn TF-IDF

| Tham số | Giá trị | Ý nghĩa |
| --- | --- | --- |
| `ngram_range` | (1, 2) | Dùng từ đơn và cặp hai từ liền nhau |
| `max_features` | 20.000 | Giữ 20.000 đặc trưng xuất hiện nhiều nhất |
| `min_df` | 3 | Bỏ đặc trưng xuất hiện ở dưới 3 bài |
| `sublinear_tf` | True | Dùng 1 + log(tần suất) để từ lặp nhiều lần không lấn át |
| Chuẩn hóa | L2 | Bài dài và bài ngắn so sánh được với nhau |

Bộ từ vựng và trọng số IDF **chỉ học trên tập train**; validation, test và bài mới chỉ được `transform`. Pipeline xuất ra nhận thẳng văn bản thô vì bước tách từ được gắn làm `preprocessor` của TF-IDF.

### 1.5. So sánh ba thuật toán

Ba thuật toán dùng chung ma trận TF-IDF, chung tập train, và được chấm trên validation:

| Ứng viên | Macro-F1 | Accuracy | F1 nhóm yếu nhất | Thời gian dự đoán validation |
| --- | ---: | ---: | ---: | ---: |
| **Linear SVM, C = 1** | **0,9463** | **0,9547** | 0,9066 | 0,1 giây |
| MLP 128 nơ-ron ẩn (epoch 2) | 0,9461 | 0,9547 | 0,9066 | 0,8 giây |
| Linear SVM, C = 0,1 | 0,9452 | 0,9541 | 0,9070 | 0,1 giây |
| KNN cosine, k = 5 | 0,9406 | 0,9504 | 0,9025 | khoảng 8 phút |
| KNN cosine, k = 7 | 0,9406 | 0,9505 | 0,9034 | khoảng 8 phút |
| KNN cosine, k = 11 | 0,9390 | 0,9493 | 0,9025 | khoảng 8 phút |
| KNN cosine, k = 3 | 0,9384 | 0,9488 | 0,8988 | khoảng 8 phút |
| Linear SVM, C = 10 | 0,9355 | 0,9453 | 0,8895 | 0,1 giây |

**Quy tắc chọn** (ghi lại trước khi xem điểm test): Macro-F1 validation cao nhất → nếu hòa, F1 của nhóm yếu nhất cao hơn → nếu vẫn hòa, dự đoán nhanh hơn. Linear SVM C = 1 thắng sát nút MLP nhưng nhanh hơn 8 lần và nhẹ hơn nhiều, nên được chọn.

Cấu hình từng thuật toán:

- **Linear SVM** (`LinearSVC`): thử C ∈ {0,1; 1; 10}. C = 10 khớp train quá mức nên kém hơn.
- **KNN**: khoảng cách cosine, trọng số 1/khoảng cách, k ∈ {3, 5, 7, 11}. Notebook tìm láng giềng một lần với k lớn nhất bằng nhân ma trận thưa theo lô rồi dùng lại cho các k nhỏ hơn. Vẫn chậm nhất vì phải so với toàn bộ 156 nghìn bài train.
- **MLP**: một lớp ẩn 128 nơ-ron, ReLU, Adam (learning rate 0,001), batch 256, tối đa 100 epoch, dừng sớm sau 10 epoch không cải thiện Macro-F1 validation. Đạt tốt nhất ở **epoch 2** (0,9461) rồi giảm dần do quá khớp; dừng ở epoch 12. Đường cong học: `Model/results/mlp_learning_curves.png`.

### 1.6. Kết quả trên tập test

Tập test chỉ được dùng **một lần**, sau khi đã chốt mô hình.

| Nhóm | Precision | Recall | F1 | Số bài |
| --- | ---: | ---: | ---: | ---: |
| 0 · Đời sống – Giáo dục – Xã hội | 0,948 | 0,955 | 0,952 | 13.331 |
| 1 · Khoa học – Công nghệ – Kỹ thuật | 0,940 | 0,926 | 0,933 | 3.151 |
| 2 · Văn hóa – Thể thao – Giải trí | 0,984 | 0,986 | **0,985** | 10.971 |
| 3 · Khác | 0,908 | 0,897 | 0,903 | 5.982 |
| **Macro trung bình** | | | **0,943** | 33.435 |

Accuracy: **0,952** (1.604 bài sai trên 33.435).

**Ma trận nhầm lẫn** (hàng: nhãn thật, cột: nhãn dự đoán):

| | → 0 | → 1 | → 2 | → 3 |
| --- | ---: | ---: | ---: | ---: |
| **0** | 12.733 | 65 | 136 | 397 |
| **1** | 96 | 2.917 | 20 | 118 |
| **2** | 114 | 15 | 10.813 | 29 |
| **3** | 484 | 106 | 24 | 5.368 |

Hình: `Model/results/test_confusion.png`. Danh sách bài sai: `Model/results/test_errors.csv`.

**Nhầm nhiều nhất** là giữa nhóm 0 và nhóm 3, theo chuyên mục gốc:

| Chuyên mục gốc | Bị đoán thành | Số bài |
| --- | --- | ---: |
| Kinh doanh (nhóm 3) | 0 · Đời sống – Giáo dục – Xã hội | 409 |
| Thời sự (nhóm 0) | 3 · Khác | 265 |
| Khoa học công nghệ (nhóm 1) | 3 · Khác | 118 |
| Kinh doanh (nhóm 3) | 1 · Khoa học – Công nghệ | 105 |
| Khoa học công nghệ (nhóm 1) | 0 · Đời sống – Giáo dục – Xã hội | 96 |

Nhiều lỗi trong số này là bài giao thoa thật sự — tin chính sách kinh tế đăng ở mục Thời sự, tin doanh nghiệp làm từ thiện giáo dục đăng ở mục Kinh doanh — nên nhãn theo chuyên mục gốc cũng chưa chắc đúng trọng tâm. Rà nhãn thủ công các nhóm này (qua `REVIEW_CSV`) là cách cải thiện tiếp theo.

**Nhóm 2 dễ nhất** (F1 0,985) vì từ vựng thể thao, giải trí rất đặc trưng. **Nhóm 3 khó nhất** (F1 0,903) vì "Khác" gom nhiều chủ đề và chồng lấn với chính sách, xã hội.

### 1.7. Hiệu chỉnh xác suất

Linear SVM chỉ cho **điểm quyết định**, không phải xác suất. Để web hiển thị được "xác suất 82 %", điểm được đổi bằng *temperature scaling*:

    p(nhóm k) = softmax(điểm_k / T)

Hệ số **T = 0,494** được học trên tập validation bằng cách cực tiểu log-loss, lưu trong `Model/artifacts/calibration.json` kèm mã băm SHA-256 của mô hình (web bỏ qua tệp nếu mã băm không khớp mô hình đang nạp). Hiệu chỉnh không đổi nhãn dự đoán, chỉ làm xác suất sát thực tế.

Kiểm tra trên tập test: sai lệch hiệu chỉnh (ECE) chỉ **0,006** — khi mô hình nói 90 % thì nó đúng xấp xỉ 90 % số lần.

| Độ tin cậy của mô hình | Tỷ lệ bài test | Accuracy ở vùng đó |
| --- | ---: | ---: |
| Dưới 60 % | 2,9 % | 54,9 % |
| Dưới 80 % | 7,6 % | 62,8 % |
| Từ 80 % trở lên | 92,4 % | 97,9 % |
| Từ 90 % trở lên | 87,6 % | 98,7 % |

Web vì thế cảnh báo **"mô hình phân vân"** khi xác suất cao nhất dưới 60 % (ngưỡng `low_confidence` trong `Web/config.toml`).

### 1.8. Bài nghiên cứu khoa học

**Vấn đề.** Mô hình chỉ học từ báo điện tử. Lớp "Khoa học công nghệ" của báo chủ yếu là tin công nghệ tiêu dùng — các đặc trưng có trọng số cao nhất của lớp này là *công nghệ, bitcoin, chuyển đổi số, smartphone, Viettel, game, iPhone*… Trong khi đó, từ vựng học thuật như *thực nghiệm, hoạt tính, xúc tác, ma trận, cao chiết* không có trong 20.000 đặc trưng. Thử trên 16 bài nghiên cứu mẫu (tạp chí, luận văn, nhiều ngành), **mô hình chỉ xếp đúng 1/16 bài vào nhóm 1**; phần lớn bị đẩy sang nhóm 0.

**Cách xử lý.** Web thêm một bước nhận diện bài nghiên cứu (`Web/backend/academic.py`) dựa trên **cấu trúc bài**, không dựa vào một từ đơn lẻ như "nghiên cứu":

- Tiêu đề mục: Tóm tắt, Từ khóa, Mở đầu/Đặt vấn đề, Mục tiêu, Phương pháp nghiên cứu, Kết quả và thảo luận, Kết luận, Tài liệu tham khảo, cấu trúc luận văn (Chương 1, luận văn, đồ án).
- Dấu hiệu khác: trích dẫn `[1]`, `(Nguyễn và cs., 2020)`, `et al.`, DOI/ISSN, chỉ số thống kê (`p < 0,05`, `±`, `R² =`, `KTC 95 %`), văn phong công trình ("bài báo này đề xuất", "nghiên cứu này").

Khi đủ dấu hiệu, bài được xếp vào nhóm 1 đúng theo định nghĩa nhóm ("nghiên cứu… trong mọi ngành"), và web vẫn hiển thị xác suất gốc của mô hình để người dùng đối chiếu. Tắt bằng `academic_override = false` trong `Web/config.toml`.

**Kết quả** (đo trong quá trình phát triển):

| Phép đo | Mô hình gốc | Có bộ nhận diện |
| --- | ---: | ---: |
| Bài nghiên cứu mẫu xếp đúng nhóm 1 | 1/16 | **16/16** |
| Bài tin tức bị nhận nhầm là bài nghiên cứu | — | **0/222.839** |

Lưu ý: 16 bài mẫu do nhóm tự soạn theo văn phong tạp chí, nên cần thử thêm trên bài thật. Bài nghiên cứu không có tiêu đề mục và rất ít trích dẫn vẫn có thể lọt. Tin báo *kể về* một nghiên cứu (không phải bài nghiên cứu) vẫn do mô hình quyết định. Cách triệt để là bổ sung tóm tắt bài báo khoa học tiếng Việt thuộc nhiều ngành vào dữ liệu nhóm 1 rồi huấn luyện lại.

### 1.9. Giới hạn của mô hình

- **Chỉ tiếng Việt.** Với văn bản tiếng Anh, phần lớn từ nằm ngoài từ vựng và nhãn của mô hình không đáng tin; web hiện cảnh báo khi phát hiện văn bản không phải tiếng Việt.
- **Miền tin tức.** Văn bản khác thể loại (bài nghiên cứu, văn bản pháp luật, bài đăng mạng xã hội) có thể bị xếp sai.
- **Thiếu Thế giới, Xe, Du lịch.** Ba chuyên mục này không có trong dữ liệu huấn luyện, nên tin quốc tế, ngoại giao, ô tô, du lịch dễ bị phân vân.
- **Nhãn theo chuyên mục gốc.** Nhãn huấn luyện lấy từ chuyên mục của tòa soạn, chưa rà thủ công toàn bộ, nên chính nhãn cũng có nhiễu ở các bài giao thoa.
- **Bài không có mô tả.** Khi dán bài vào chat, thường chỉ có tiêu đề và nội dung; trên mẫu thử, thiếu phần mô tả làm accuracy giảm khoảng 1 điểm phần trăm.
- **Kết quả mang tính tham khảo**, không đánh giá độ tin cậy hay tính đúng sai của bài báo.

### 1.10. Huấn luyện lại

Notebook `Model/NewsClassifier.ipynb` làm toàn bộ quy trình, chạy được trong VS Code hoặc Google Colab.

**Trong VS Code (khuyến nghị, Python 3.11)**

Chạy `python start.py` một lần để có `.venv` với đúng phiên bản thư viện của mô hình, rồi cài thêm thư viện cho notebook:

    # Windows
    .venv\Scripts\python.exe -m pip install -r Model\requirements.txt
    # macOS/Linux
    .venv/bin/python -m pip install -r Model/requirements.txt

Mở thư mục dự án bằng VS Code (cài extension *Python* và *Jupyter*), mở notebook, **Select Kernel** → `.venv`, rồi **Run All**. Notebook và web dùng chung `.venv`, nên mô hình được nạp bằng đúng phiên bản thư viện đã huấn luyện ra nó.

**Trên Colab:** tải notebook lên, chọn runtime CPU (GPU không giúp scikit-learn), **Run all**. Notebook tải về `news_classifier.zip`; giải nén **nội dung** vào `Model/artifacts/`. Bật `SAVE_TO_DRIVE` để giữ kết quả nếu phiên bị ngắt.

**Tùy chọn trong ô Cấu hình**

| Biến | Tác dụng |
| --- | --- |
| `SMOKE_TEST = True` | Chạy thử vài phút trên ít dữ liệu, không thay mô hình của web |
| `INSTALL_MODEL = False` | Huấn luyện nhưng không chép gói mới sang `Model/artifacts` |
| `REVIEW_CSV` | Đường dẫn tệp nhãn rà thủ công |
| `SAVE_TO_DRIVE` | Lưu thư mục lần chạy lên Google Drive (Colab) |

**Các bước notebook thực hiện:** cấu hình → ghi module tiền xử lý dùng chung → tải và khảo sát dữ liệu → lọc trùng, chốt mẫu → tách từ (có cache) và TF-IDF → so sánh SVM, KNN, MLP trên validation → chốt mô hình, chấm test, vẽ ma trận nhầm lẫn → hiệu chỉnh xác suất, xuất gói, **nạp lại gói trong một tiến trình mới để kiểm tra** dự đoán không đổi → chép sang `Model/artifacts`, `Model/results`, `data/`.

**Thời gian** lần chạy đầy đủ ngày 20/11/2026 trên laptop: khoảng 67 phút, trong đó tách từ (train, validation, test) khoảng 28 phút, KNN khoảng 8 phút, 12 epoch MLP khoảng 10 phút. Lần sau nhanh hơn nhờ cache tách từ. Nên cắm sạc và tắt chế độ Sleep khi chạy.

Mỗi lần chạy giữ đầy đủ kết quả trong `Model/runs/<thời điểm>/`. Web đang chạy tự nạp mô hình mới sau vài giây khi `Model/artifacts` thay đổi, không cần khởi động lại.

### 1.11. Gói mô hình

`Model/artifacts/` — thứ duy nhất web cần từ phần huấn luyện:

| Tệp | Nội dung |
| --- | --- |
| `news_classifier.joblib` | Pipeline scikit-learn: TF-IDF + Linear SVM (khoảng 0,9 MB) |
| `news_preprocessing.py` | Ghép, chuẩn hóa, tách từ — dùng chung khi huấn luyện và dự đoán |
| `labels.json` | Mã nhãn → tên nhóm |
| `calibration.json` | Hệ số nhiệt độ T và mã băm mô hình tương ứng |
| `model_metadata.json` | Cấu hình, phiên bản dữ liệu và thư viện, kết quả chọn mô hình, metrics test |
| `requirements.txt` | Phiên bản thư viện chính xác để nạp mô hình |
| `LOAD.txt` | Ví dụ nạp và dự đoán bằng Python |

Dùng mô hình trong Python:

```python
import joblib
from news_preprocessing import predict_article   # chạy trong Model/artifacts

model = joblib.load("news_classifier.joblib")
label_id = predict_article(model, title="Tiêu đề", content="Nội dung đầy đủ của bài báo.")
```

Chỉ nạp tệp joblib do notebook của dự án xuất ra (joblib có thể chạy mã khi nạp).

**Kết quả của lần huấn luyện gần nhất** nằm trong `Model/results/`: `validation.json` (mọi ứng viên), `selection.json`, `test_metrics.json`, `test_errors.csv`, `test_confusion.png`, `mlp_learning_curves.png`, `mlp_history.csv`, `resources.csv` (thời gian, bộ nhớ từng bước), thống kê dữ liệu `label_counts.csv`, `raw_categories.csv`, `exclusion_counts.csv`.

---

## 2. Website

Website là một khung chat (FastAPI + HTML/CSS/JavaScript, không cần cơ sở dữ liệu).

- **Gửi bài:** dán nội dung, dán mã HTML trang báo, gửi đường dẫn, hoặc đính kèm/kéo thả tệp TXT, DOCX, PDF có lớp chữ. Bài được kiểm tra ngay khi nhấn Enter.
- **Trả lời:** câu trả lời ngắn, **thẻ xem trước bài báo** (tiêu đề, mô tả, đoạn đầu, nút *Đọc toàn bài*) và **thẻ kết quả** (nhóm, xác suất bốn nhóm, ghi chú khi là bài nghiên cứu hoặc khi mô hình phân vân).
- **Lịch sử trò chuyện** ở thanh bên trái: tìm kiếm, mở lại, xóa. Lưu trong trình duyệt (localStorage) của từng người, không gửi lên máy chủ.
- **Nút "Gửi sang NewsClassifier"** (kéo lên thanh dấu trang): khi một trang báo chặn tải bài tự động (ví dụ Tuổi Trẻ trả về HTTP 503), mở bài trên trình duyệt rồi bấm nút để gửi trang đang đọc sang web. Web không giả danh trình duyệt để vượt rào chặn của trang báo.

### Chạy trên máy

`python start.py` (xem [Chạy nhanh](#chạy-nhanh)). Script chỉ dùng thư viện chuẩn của Python: tạo `.venv` ở thư mục dự án nếu chưa có, tự cài lại thư viện khi `Web/requirements.txt` hoặc `Model/artifacts/requirements.txt` đổi, chạy Uvicorn, chờ mô hình nạp xong rồi mở http://127.0.0.1:8000. Nếu web đã chạy sẵn, script chỉ mở trình duyệt. Góc dưới thanh lịch sử phải báo **Mô hình đã sẵn sàng**.

Chạy thủ công nếu cần (từ thư mục `Web`, sau khi đã cài thư viện):

    python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

### Cấu hình (`Web/config.toml`)

| Khóa | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `max_article_chars` | 120000 | Độ dài nội dung tối đa |
| `min_chat_chars` | 80 | Tin nhắn ngắn hơn không được phân loại |
| `max_upload_bytes` | 8 MB | Kích thước tệp tối đa |
| `max_pdf_pages` | 50 | Số trang PDF tối đa |
| `fetch_timeout_seconds`, `max_redirects` | 8, 8 | Tải bài từ URL (cookie được giữ qua các lần chuyển hướng) |
| `academic_override` | true | Bật bộ nhận diện bài nghiên cứu |
| `low_confidence` | 0.6 | Ngưỡng cảnh báo mô hình phân vân |

Biến môi trường `NEWS_MODEL_DIR` đổi thư mục mô hình (mặc định `Model/artifacts`).

### API

Tài liệu tương tác tại `/docs`.

| Phương thức | Đường dẫn | Dữ liệu |
| --- | --- | --- |
| GET | `/api/health` | Trạng thái mô hình, tên nhãn, thông tin mô hình |
| POST | `/api/chat` | `{"message": ...}` — URL, văn bản hoặc HTML. Trả về `article` và `prediction` |
| POST | `/api/chat/upload?filename=...` | Nội dung tệp (`application/octet-stream`) |
| POST | `/api/chat/page` | `{"url", "html"}` do nút trên thanh dấu trang gửi |
| POST | `/api/predict` | Bài đã trích xuất → `prediction` |
| POST | `/api/articles/text`, `/url`, `/upload` | Chỉ trích xuất bài |

`prediction` gồm `label_id`, `label_name`, `decided_by` (`model` hoặc `academic`), nhãn và độ tin cậy của mô hình, `probabilities` cho bốn nhóm, `academic` (có phải bài nghiên cứu, các dấu hiệu), `language`, `warnings`.

---

## 3. Đưa web lên mạng

`127.0.0.1` chỉ mở được trên chính máy chạy web. Có hai cách cho người khác dùng:

| | Cloudflare Quick Tunnel | Render (gói Free) |
| --- | --- | --- |
| Web chạy ở | Laptop của bạn | Máy chủ Render |
| Link | `https://….trycloudflare.com`, đổi mỗi lần chạy | Cố định, `https://….onrender.com` |
| Laptop phải bật | Có | Không |
| Tốc độ | Nhanh | Chậm hơn (0,1 CPU); chờ khoảng 1 phút khi web vừa ngủ dậy |
| Chi phí | 0 đ | 0 đ |

### Cloudflare Quick Tunnel — cho bạn bè thử nhanh

Chạy `python share.py`. Lần đầu script tự tải `cloudflared` (bản chính thức của Cloudflare trên GitHub, đúng hệ điều hành của máy) vào `tools/`, bật web nếu chưa chạy, rồi in link và chép vào clipboard. Ctrl+C tắt cả link lẫn web do script bật. Chờ 10–30 giây rồi mới mở link. Link sống khi máy bật và cửa sổ còn mở; Ctrl+C để tắt. Giới hạn 200 yêu cầu đồng thời — đủ cho vài chục người dùng cùng lúc (backend xử lý khoảng 36 bài/giây trên máy 2 nhân).

### Render — link cố định cho đồ án

Dự án đã có `render.yaml` (Python 3.11, lệnh cài thư viện, lệnh chạy, gói Free) và `.gitignore` chỉ đưa lên khoảng 2 MB: code, gói mô hình và báo cáo. Đã thử đúng lệnh build và khởi động của Render trên Python 3.11: web dùng khoảng 260 MB RAM (gói Free có 512 MB).

**Bước 1 · Đưa lên GitHub.** Dễ nhất là GitHub Desktop: *File → Add local repository* → chọn thư mục dự án → *create a repository* → kiểm tra danh sách tệp (có `render.yaml`, `Model/artifacts/news_classifier.joblib`; **không** có tệp nào trong `data/processed`, `data/cache`, `.venv`) → *Commit to main* → *Publish repository* (để private cũng được).

Hoặc bằng dòng lệnh:

    git init
    git add .
    git status
    git commit -m "Phiên bản đầu tiên"
    git remote add origin https://github.com/<tài-khoản>/<tên-repo>.git
    git push -u origin main

**Bước 2 · Tạo web trên Render.** Đăng nhập render.com bằng GitHub → **New +** → **Blueprint** → chọn repo → Render đọc `render.yaml` → **Apply**. Xem tab **Logs**; xong khi hiện `Application startup complete` và trạng thái **Live**. Link nằm ở đầu trang dịch vụ.

**Bước 3 · Cập nhật.** Mỗi lần đẩy code lên GitHub, Render tự build lại. Khi huấn luyện lại, nhớ đẩy cả `Model/artifacts` (gồm `calibration.json` mới).

**Lưu ý:** web ngủ sau 15 phút không ai dùng — mở link sẵn 1–2 phút trước buổi demo. Trang báo có thể chặn máy chủ tải bài: dùng nút "Gửi sang NewsClassifier" (kéo lại nút từ trang `onrender.com`). Muốn tạm tắt: *Settings → Suspend Web Service*.

| Lỗi | Cách xử lý |
| --- | --- |
| Build lỗi ở `pip install` | Xem dòng lỗi cuối trong Logs; kiểm tra `Model/artifacts/requirements.txt` đã lên GitHub |
| Web báo **Chưa có gói mô hình** | `Model/artifacts/news_classifier.joblib` chưa được đẩy lên |
| Mở link thấy trang chờ của Render | Web đang thức dậy, chờ khoảng một phút |

---

## 4. Cấu trúc thư mục

    NewsClassifier/
    ├── README.md                     Tài liệu này
    ├── start.py                      Chạy web trên máy (tự tạo .venv, cài thư viện, mở trình duyệt)
    ├── share.py                      Chạy web và chia sẻ qua Cloudflare Quick Tunnel
    ├── render.yaml, .python-version  Cấu hình triển khai Render
    ├── .gitignore
    ├── data/                         Dữ liệu (không đưa lên git)
    │   ├── processed/                four_labels.csv.gz — bài đã lọc kèm nhãn 4 nhóm
    │   ├── manifests/                manifest.csv.gz (mọi bài, trạng thái, lý do loại), review_sample.csv (mẫu rà nhãn)
    │   ├── cache/                    Văn bản đã tách từ; xóa được bất cứ lúc nào
    │   └── raw/                      CSV nguồn nếu muốn lưu cục bộ
    ├── Model/
    │   ├── NewsClassifier.ipynb      Notebook huấn luyện
    │   ├── requirements.txt          Thư viện cho kernel notebook
    │   ├── artifacts/                Gói mô hình web đang dùng
    │   ├── results/                  Báo cáo của lần huấn luyện gần nhất
    │   └── runs/                     Mọi lần chạy, notebook tự tạo (không đưa lên git)
    └── Web/
        ├── config.toml, requirements.txt
        ├── backend/                  main.py (API), inference.py (nạp mô hình, xác suất),
        │                             academic.py (nhận diện bài nghiên cứu), articles.py (URL, tệp), settings.py
        └── frontend/                 index.html, styles.css, app.js, phông chữ (giấy phép OFL)

**Dữ liệu:** VietOnlineNews dành cho mục đích giáo dục và nghiên cứu; nội dung bài báo thuộc các tòa soạn tương ứng. Repo chỉ chứa mô hình đã huấn luyện và mã nguồn, không chứa dữ liệu.
