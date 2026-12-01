# SciClass — Phân loại văn bản tiếng Việt: tin báo và bài nghiên cứu khoa học

Web dạng chat. Người dùng dán bài, gửi đường link hoặc tải lên tệp PDF/DOCX/TXT. Hệ thống cho biết văn bản là **tin báo thuộc nhóm chủ đề nào**, hay là **bài nghiên cứu khoa học thuộc lĩnh vực nào**. Mọi nhãn đều do mô hình học máy đưa ra, không có quy tắc viết tay quyết định thay mô hình.

🎬 **Video giới thiệu:** [`Video/SciClass_video_1440p.mp4`](Video/SciClass_video_1440p.mp4) (1440p, lưu bằng Git LFS)

## Kết quả nổi bật

| | |
| --- | --- |
| Phân biệt **tin báo ↔ bài nghiên cứu** | **99,8%** đúng trên cả hệ thống; chỉ **0,06%** tin báo bị nhận nhầm là bài nghiên cứu |
| Nhận ra bài nghiên cứu từ **tạp chí mô hình chưa từng gặp** | **99,7%** |
| Mô hình 1 — 5 nhóm (Linear SVM) | Macro-F1 **0,953**, Accuracy 0,955 trên 35.958 văn bản test |
| Mô hình 2 — 6 lĩnh vực khoa học (MLP) | Macro-F1 **0,840** trên tạp chí đã gặp; Accuracy **0,917** trên tạp chí chưa gặp |
| Cả hệ thống — 10 nhãn | Accuracy **0,916**, Macro-F1 0,883 trên 11.723 văn bản |
| Tốc độ | Trên đặc trưng TF-IDF đã tính sẵn, Linear SVM phân loại 36 nghìn văn bản validation trong **0,09 giây**; KNN cần **488 giây** cho cùng việc đó |

![Ma trận nhầm lẫn của cả hệ thống SciClass, 10 nhãn](Model/results/sciclass/system_confusion.png)

## 1. Mục tiêu

1. Phân loại **tin báo tiếng Việt** vào 4 nhóm chủ đề.
2. Nhận ra **bài nghiên cứu khoa học** và xếp bài vào **6 lĩnh vực cấp 1** theo *Bảng phân loại lĩnh vực khoa học và công nghệ* (Thông tư 24/2025/TT-BKHCN).
3. So sánh ba thuật toán (Linear SVM, KNN, MLP) theo một quy trình thống nhất và minh bạch, có tập kiểm tra trên **tạp chí mô hình chưa từng gặp**.
4. Đóng gói thành một mô hình duy nhất, chạy được trên máy cá nhân và trên hosting miễn phí (Render).

## 2. Dữ liệu và lời cảm ơn

| Nguồn | Dùng cho | Quy mô sau khi lọc |
| --- | --- | --- |
| **VietOnlineNews** — [`VLUS06/VietOnlineNews`](https://huggingface.co/datasets/VLUS06/VietOnlineNews) trên Hugging Face, bản cố định `bd8d2a8` | Tin báo, 4 nhóm | 155.978 tin train, 33.426 validation, 33.435 test |
| **OpenAlex** — [openalex.org](https://openalex.org), giấy phép CC0 | Bài nghiên cứu tiếng Việt: tiêu đề + tóm tắt | 108 nghìn bài thu về; 26.430 bài dùng sau khi lọc và cân bằng, từ 265 tạp chí |
| **Thông tư 24/2025/TT-BKHCN** của Bộ Khoa học và Công nghệ | Định nghĩa 6 lĩnh vực cấp 1 và mã cấp 2 | — |

Nhóm xin chân thành cảm ơn:

**Dữ liệu tin báo**
- Tác giả **Bùi Thị Thanh Tuyền** (tài khoản Hugging Face `VLUS06`) đã thu thập, làm sạch và chia sẻ bộ dữ liệu **VietOnlineNews** (265.729 tin, 13 chuyên mục) cho mục đích nghiên cứu xử lý tiếng Việt.
- Các tòa soạn **VietnamNet**, **Thanh Niên** và **Tuổi Trẻ**, nơi đăng các bài báo gốc trong VietOnlineNews. Bản quyền nội dung bài báo thuộc các tòa soạn này.

**Dữ liệu bài nghiên cứu**
- **OpenAlex** (tổ chức phi lợi nhuận OurResearch) đã mở miễn phí dữ liệu học thuật và API theo giấy phép CC0. Trích dẫn: Priem, J., Piwowar, H., & Orr, R. (2022). *OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts*. arXiv:2205.01833.
- **CWTS, Đại học Leiden**, đồng phát triển hệ thống phân loại chủ đề (topics) của OpenAlex; cấp phân ngành dựa trên hệ phân loại **ASJC của Scopus (Elsevier)**. Nhãn lĩnh vực trong dự án được suy ra từ phân ngành này.
- **Tác giả và ban biên tập của 265 tạp chí khoa học Việt Nam** có bài trong dữ liệu. Bản quyền tiêu đề và tóm tắt thuộc tác giả và tạp chí. Danh sách đầy đủ tạp chí cùng số bài từng tập nằm trong [`Data/papers/stats/journal_counts.csv`](Data/papers/stats/journal_counts.csv).
- **Bộ Khoa học và Công nghệ** với Bảng phân loại lĩnh vực khoa học và công nghệ ban hành kèm Thông tư 24/2025/TT-BKHCN, khung nhãn 6 lĩnh vực của dự án.

**Tài liệu dùng để thử web** (thư mục `Test/`, chỉ dùng để kiểm tra, không dùng để huấn luyện)
- Nguyễn Đức Hiển, Đinh Thị Hảo. *Tăng trưởng kinh tế Việt Nam 40 năm đổi mới và định hướng phát triển trong kỷ nguyên mới: bước chuyển chiến lược trong mô hình tăng trưởng kinh tế*. Tạp chí Kinh tế & Phát triển, mã bài JED-3554, DOI [10.33301/JED.VI.3554](https://doi.org/10.33301/JED.VI.3554).
- Đào Thị Hồng, Nguyễn Thị Thùy Dung. *Phát triển hoạt động trên thị trường chứng khoán phái sinh tại Việt Nam*. TNU Journal of Science and Technology, 201(08): 191–197, 2019.
- Trần Trí Dõi. *Giả thiết về những địa danh tương ứng giữa Thăng Long với Hoa Lư: vấn đề phục dựng và khai thác giá trị văn hóa phục vụ cho hoạt động du lịch*. Bài tham gia hội thảo quốc tế tại Ninh Bình, tháng 12/2023.

Bản quyền các tài liệu này thuộc tác giả và nơi xuất bản.

**Thư viện và công cụ mã nguồn mở**
- Xử lý ngôn ngữ và học máy: **Underthesea** (tách từ tiếng Việt), **scikit-learn**, **NumPy**, **SciPy**, **pandas**, **joblib**, **matplotlib**, **Hugging Face `datasets`/`huggingface_hub`**.
- Web: **FastAPI**, **Uvicorn**, **Pydantic**, **trafilatura** và **lxml** (đọc bài từ đường link), **pypdf**, **python-docx**.
- Giao diện: phông chữ **Be Vietnam Pro** và **Literata** (giấy phép SIL Open Font License, kèm trong `Web/frontend/fonts/`).
- Triển khai và chia sẻ: **Render** (hosting), **Cloudflare Tunnel** (`cloudflared`, dùng trong `share.py`).

Lúc đầu nhóm định thu thập bài nghiên cứu từ VJOL (vjol.info.vn). Máy chủ VJOL cắt mọi kết nối không đến từ trình duyệt, và robots.txt của trang chặn các bot thu thập dữ liệu cho AI. Vì vậy nhóm chuyển sang OpenAlex, nguồn có API công khai dành cho chương trình truy cập.

## 3. Phương pháp

**Kiến trúc hai tầng, hai mô hình ghép thành một:**

    văn bản ─→ Mô hình 1 (5 nhóm) ─┬─ nhóm 0–3: tin báo ──────────────────────────→ "news:0" … "news:3"
                                    └─ nhóm 4: Bài nghiên cứu ─→ Mô hình 2 (6 lĩnh vực) ─→ "paper:1" … "paper:6"

| Mô hình 1 — 5 nhóm | Mô hình 2 — 6 lĩnh vực |
| --- | --- |
| 0 Đời sống – Giáo dục – Xã hội | 1 Khoa học tự nhiên (gồm cả khoa học máy tính) |
| 1 Khoa học – Công nghệ – Kỹ thuật | 2 Khoa học kỹ thuật và công nghệ |
| 2 Văn hóa – Thể thao – Giải trí | 3 Khoa học y, dược |
| 3 Khác | 4 Khoa học nông nghiệp |
| **4 Bài nghiên cứu** | 5 Khoa học xã hội |
| | 6 Khoa học nhân văn |

- **Nhãn tin báo:** VietOnlineNews có 13 chuyên mục. Đời sống, Giáo dục, Pháp luật, Sức khỏe, Thời sự vào nhóm 0. Khoa học công nghệ vào nhóm 1. Giải trí, Thể thao vào nhóm 2. Kinh doanh, Bất động sản vào nhóm 3. Thế giới, Xe, Du lịch bị loại vì không thuộc rõ nhóm nào.
- **Nhãn bài nghiên cứu:**
  - OpenAlex gán mỗi bài một phân ngành ASJC (252 phân ngành).
  - `Model/papers/openalex_fields.csv` ánh xạ từng phân ngành sang **mã cấp 2 của Thông tư**, rồi suy ra lĩnh vực cấp 1. Ví dụ: Khoa học máy tính thuộc 102, Kỹ thuật thực phẩm thuộc 211, Ngôn ngữ học thuộc 602.
  - Đây là nhãn yếu do mô hình chủ đề của OpenAlex gán.
- **Nhóm 4 là thể loại "bài nghiên cứu":** tin báo đưa tin về một nghiên cứu vẫn thuộc nhóm 1.
- **Tiền xử lý:** chuẩn hóa NFC, viết thường, tách từ bằng Underthesea, giữ nguyên dấu tiếng Việt.
- **Đặc trưng:** TF-IDF unigram + bigram, tối đa 20.000 đặc trưng, `sublinear_tf`, `min_df = 3`. Vectorizer fit trên tập train.
- **Thuật toán so sánh:** Linear SVM (C = 0,1 / 1 / 10), KNN cosine (k = 3 / 5 / 7 / 11, trọng số 1/khoảng cách), MLP một lớp ẩn 128 nút với dừng sớm theo Macro-F1 validation.
- **Chọn mô hình:** Macro-F1 validation cao nhất, rồi F1 thấp nhất trong các lớp, rồi thời gian dự đoán. Tập test chỉ được chấm sau khi đã chốt mô hình.
- **Xác suất:** hiệu chỉnh nhiệt độ trên validation, softmax(điểm / T), cho Linear SVM.
- **Mô hình 2 dùng đúng quy trình của Mô hình 1**, chỉ khác dữ liệu.

## 4. Quy trình thực hiện

1. **Tin báo:** tải VietOnlineNews, gom nhãn, lọc trùng (trùng hoàn toàn và gần trùng bằng SimHash), chia train/validation/test theo split gốc.
2. **Bài nghiên cứu:**
   - Thu thập từ API OpenAlex: bài báo tạp chí, tiếng Việt, có tóm tắt.
   - Lọc: tóm tắt phải thực sự là tiếng Việt, đủ dài, không trùng.
   - Gán lĩnh vực chuẩn.
   - Giới hạn 1.000 bài mỗi tạp chí và 5.000 bài mỗi lĩnh vực.
   - Để riêng một tạp chí cho mỗi lĩnh vực làm tập **tạp chí chưa gặp**.
   - Chia 80/10/10.
3. **Mô hình 1** (`Model/GroupClassifier.ipynb`): trộn bài nghiên cứu vào làm nhóm 4, huấn luyện và so sánh ba thuật toán, đánh giá theo nguồn.
4. **Mô hình 2** (`Model/FieldClassifier.ipynb`): huấn luyện trên bài nghiên cứu, đánh giá trên test và tạp chí chưa gặp.
5. **Ghép** (`Model/SciClass.ipynb`): đóng gói hai mô hình thành `sciclass.joblib` (lớp `SciClassifier`), đánh giá cả hệ thống 10 nhãn và kiểm tra nạp lại gói bằng một tiến trình mới.
6. **Web** (`Web/`):
   - Nhận văn bản, đường link hoặc tệp, rồi trích nội dung chính.
   - Với PDF/DOCX nguyên bài, trích tiêu đề, từ khóa và mục Tóm tắt, đúng như dạng dữ liệu lúc huấn luyện.
   - Gọi mô hình ghép, hiển thị nhãn, xác suất từng lớp và cảnh báo khi mô hình phân vân.

## 5. Kết quả

Toàn bộ báo cáo của lần chạy mới nhất nằm trong `Model/results/` (chỉ số, dự đoán, lỗi, biểu đồ). Các con số dưới đây lấy trực tiếp từ các tệp đó.

### 5.1. So sánh thuật toán trên tập validation

**Mô hình 1 — 5 nhóm** (35.949 văn bản validation):

| Thuật toán | Macro-F1 | Accuracy | F1 lớp thấp nhất | Thời gian dự đoán |
| --- | ---: | ---: | ---: | ---: |
| **Linear SVM, C = 1** ✅ | **0,9559** | **0,9574** | **0,907** | 0,09 s |
| Linear SVM, C = 0,1 | 0,9548 | 0,9566 | 0,907 | 0,11 s |
| Linear SVM, C = 10 | 0,9466 | 0,9484 | 0,890 | 0,09 s |
| KNN, k = 7 (tốt nhất trong các k) | 0,9462 | 0,9507 | 0,901 | 488 s |
| MLP 128 nút | 0,9554 | 0,9570 | 0,905 | 0,75 s |

**Mô hình 2 — 6 lĩnh vực** (2.523 bài validation):

| Thuật toán | Macro-F1 | Accuracy | F1 lớp thấp nhất | Thời gian dự đoán |
| --- | ---: | ---: | ---: | ---: |
| Linear SVM, C = 1 (tốt nhất trong các C) | 0,8255 | 0,8276 | 0,744 | 0,005 s |
| KNN, k = 11 (tốt nhất trong các k) | 0,8260 | 0,8304 | 0,765 | 1,5 s |
| **MLP 128 nút** ✅ | **0,8301** | **0,8335** | 0,762 | 0,02 s |

Thời gian dự đoán tính trên đặc trưng TF-IDF đã tính sẵn. Ở cả hai bài toán, ba thuật toán cho chất lượng sát nhau, nhưng KNN dự đoán chậm hơn Linear SVM hàng trăm (6 lĩnh vực) đến hàng nghìn lần (5 nhóm). Với 5 nhóm, Linear SVM được chọn vì Macro-F1 cao nhất. Với 6 lĩnh vực, MLP dẫn đầu cả Macro-F1 lẫn Accuracy.

### 5.2. Mô hình 1 — 5 nhóm

Chọn Linear SVM, C = 1. Kết quả trên tập test (33.435 tin và 2.523 bài nghiên cứu):

| Chỉ số | Giá trị |
| --- | ---: |
| Macro-F1 5 nhóm / Accuracy | **0,953** / 0,955 |
| F1 từng nhóm 0 / 1 / 2 / 3 / 4 | 0,952 / 0,932 / 0,985 / 0,901 / **0,994** |
| Macro-F1 riêng 4 nhóm tin (mô hình 4 nhóm trước khi thêm nhóm 4: 0,943) | 0,943 |
| Tin báo bị nhận nhầm là bài nghiên cứu | **0,06%** |
| Nhận đúng bài nghiên cứu: tạp chí đã gặp / chưa gặp | 99,7% / 99,7% |

Thêm nhóm 4 không làm giảm chất lượng phân loại tin báo, và mô hình tách tin báo với bài nghiên cứu gần như tuyệt đối: trong 2.523 bài nghiên cứu test, chỉ 8 bài bị xếp nhầm vào nhóm tin báo.

![Ma trận nhầm lẫn Mô hình 1 trên tập test](Model/results/group/test_confusion.png)

### 5.3. Mô hình 2 — 6 lĩnh vực

Chọn MLP. Kết quả:

| Tập | Macro-F1 | Accuracy |
| --- | ---: | ---: |
| Test (tạp chí đã gặp, 2.523 bài) | **0,840** | 0,843 |
| Tạp chí chưa gặp (1.200 bài) | 0,673 | **0,917** |

| F1 trên test | Tự nhiên | Kỹ thuật | Y dược | Nông nghiệp | Xã hội | Nhân văn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| | 0,796 | 0,859 | **0,911** | 0,804 | 0,818 | 0,850 |

![Ma trận nhầm lẫn Mô hình 2: tạp chí đã gặp và tạp chí chưa gặp](Model/results/field/field_test_confusion.png)

Trên 3 tạp chí chưa từng gặp, mô hình vẫn đạt độ phủ cao: **95%** bài Kỹ thuật (JSTCE – Đại học Xây dựng Hà Nội), **97%** bài Y dược (Học viện Quân y) và **94%** bài Xã hội (Quản lý Nhà nước). Chỉ 3 lĩnh vực này tìm được tạp chí đủ "thuần" (từ 80% bài cùng lĩnh vực). Các lĩnh vực còn lại chỉ có 5–65 bài lẫn vào, nên Macro-F1 0,673 bị kéo thấp bởi những lớp rất nhỏ; Accuracy 0,917 phản ánh đúng hơn.

Đường học của MLP: Macro-F1 validation đạt đỉnh ở epoch 5, và dừng sớm giữ lại trọng số tốt nhất:

![Đường học của MLP 6 lĩnh vực](Model/results/field/field_mlp_learning_curves.png)

### 5.4. Cả hệ thống — 10 nhãn

Đánh giá trên 8.000 tin, 2.523 bài đã gặp và 1.200 bài chưa gặp:

| Chỉ số | Giá trị |
| --- | ---: |
| Accuracy / Macro-F1 10 nhãn | **0,916** / 0,883 |
| Bước 1 xác định đúng thể loại (tin báo hay bài nghiên cứu) | **99,8%** |
| Accuracy theo nguồn: tin báo / bài đã gặp / bài chưa gặp | 0,940 / 0,840 / 0,914 |

Ma trận nhầm lẫn của cả hệ thống nằm ở đầu README. Nhầm lẫn gần như chỉ xảy ra **bên trong** từng khối: giữa các nhóm tin với nhau, hoặc giữa các lĩnh vực khoa học gần nhau (ví dụ Xã hội ↔ Nhân văn, Tự nhiên ↔ Nông nghiệp). Gần như không có nhầm lẫn chéo giữa tin báo và bài nghiên cứu.

### 5.5. Giới hạn

- Nhãn lĩnh vực là nhãn yếu, nên bài liên ngành dễ bị "sai" theo nhãn.
- Nông nghiệp (1.888 bài train) và Nhân văn (2.296) ít dữ liệu hơn các lĩnh vực khác (4.000).
- Mô hình chỉ dành cho tiếng Việt.
- Kết quả mang tính tham khảo, không đánh giá độ tin cậy hay tính đúng sai của văn bản.

## 6. Cấu trúc repo

    ├── start.py                    Chạy web trên máy (tự tạo .venv, cài thư viện, mở trình duyệt)
    ├── share.py                    Chia sẻ web đang chạy qua đường link tạm (Cloudflare Tunnel)
    ├── render.yaml                 Cấu hình triển khai lên Render
    ├── Model/
    │   ├── GroupClassifier.ipynb   Mô hình 1 — 5 nhóm (gồm thu thập dữ liệu OpenAlex)
    │   ├── FieldClassifier.ipynb   Mô hình 2 — 6 lĩnh vực
    │   ├── SciClass.ipynb          Ghép hai mô hình, đánh giá cả hệ thống
    │   ├── papers/                 openalex_fields.csv (phân ngành → mã Thông tư), fields.json,
    │   │                           journals.csv (danh sách tạp chí khảo sát ban đầu, notebook hiện không dùng)
    │   ├── artifacts/sciclass/     Gói mô hình ghép web dùng: sciclass.joblib, sciclass_model.py,
    │   │                           news_preprocessing.py, labels.json, model_metadata.json, requirements.txt
    │   └── results/                Kết quả lần chạy mới nhất: group/ (Mô hình 1), field/ (Mô hình 2),
    │                               sciclass/ (cả hệ thống), news/ (mô hình 4 nhóm tin ban đầu)
    ├── Data/
    │   └── papers/stats/           Thống kê dữ liệu bài nghiên cứu: số bài từng tập, số bài từng tạp chí,
    │                               lý do loại, tạp chí chưa gặp, mẫu rà nhãn
    ├── Web/
    │   ├── backend/                FastAPI: main.py (API), inference.py (nạp gói, dự đoán),
    │   │                           articles.py (đọc link/PDF/DOCX), academic.py (trích tóm tắt)
    │   ├── frontend/               Giao diện chat
    │   └── config.toml             Giới hạn kích thước, ngưỡng cảnh báo
    ├── Test/                       Ba bài nghiên cứu PDF dùng để thử web (nguồn ở mục 2)
    └── Video/                      Video giới thiệu dự án (Git LFS)

Dữ liệu lớn trong `Data/` (tin báo đã lọc khoảng 300 MB, bài nghiên cứu khoảng 270 MB, cache tách từ), các gói mô hình trung gian trong `Model/artifacts/` và báo cáo từng lần chạy trong `Model/runs/` không đưa lên git; notebook tự tải và tạo lại. Notebook nhận cả tên thư mục `Data/` lẫn `data/`.

Video được lưu bằng [Git LFS](https://git-lfs.com). Muốn tải video khi clone, cài Git LFS trước (Git for Windows đã có sẵn) rồi chạy `git lfs pull`.

## 7. Sử dụng

**Chạy web trên máy** (Python 3.11):

    python start.py

Lần đầu, `start.py` tạo `.venv` và cài đúng phiên bản thư viện của mô hình, rồi mở http://127.0.0.1:8000. `--port`, `--lan` và `--no-browser` là các tùy chọn thêm. Muốn gửi đường link cho người khác dùng tạm, chạy `python share.py`.

**Dùng mô hình trong Python:**

```python
import joblib, sys
sys.path.insert(0, "Model/artifacts/sciclass")
import news_preprocessing, sciclass_model            # cần cho joblib.load
model = joblib.load("Model/artifacts/sciclass/sciclass.joblib")
model.predict(["Tiêu đề\nNội dung..."])              # "news:0".."news:3" hoặc "paper:1".."paper:6"
model.predict_proba(["..."]), model.labels_          # xác suất 10 nhãn
```

**Huấn luyện lại:**
1. Cài thư viện cho notebook: `.venv\Scripts\python.exe -m pip install -r Model\requirements.txt`.
2. Mở bằng VS Code (extension Python + Jupyter), chọn kernel `.venv`, rồi chạy lần lượt `GroupClassifier.ipynb`, `FieldClassifier.ipynb`, `SciClass.ipynb`.
3. Nên đặt API key miễn phí của OpenAlex vào biến môi trường `OPENALEX_API_KEY`.

Lần đầu mất khoảng 1,5–2 giờ, phần lớn là tách từ 220 nghìn tin báo; các lần sau có cache nên nhanh hơn nhiều. Web đang chạy tự nạp gói mới sau vài giây.

**Triển khai lên Render:**
1. Trên render.com chọn **New → Blueprint → chọn repo**. Render đọc `render.yaml` và tự cài, chạy.
2. Mỗi lần đẩy code lên GitHub, Render tự triển khai lại.
3. Gói Free ngủ sau 15 phút không dùng, nên mở link trước buổi demo 1–2 phút.
