# Đặc tả Chi tiết Kiến trúc Mô hình `lan1_viepaws` (PhoBERT Cross-Encoder v2)

> **Cấu hình gốc:** [cross_encoder_v2.yaml](file:///e:/NLP-main/configs/lan1_viepaws/cross_encoder_v2.yaml)  
> **Checkpoint đã lưu:** [artifacts/lan1_viepaws/cross_encoder_v2/best](file:///e:/NLP-main/artifacts/lan1_viepaws/cross_encoder_v2/best) ([metadata.json](file:///e:/NLP-main/artifacts/lan1_viepaws/cross_encoder_v2/best/metadata.json))  
> **Sơ đồ hình vẽ HTML:** [kien_truc_lan1_viepaws.html](file:///e:/NLP-main/baocao/kien_truc_lan1_viepaws.html)  
> **Báo cáo đối chiếu 4 mô hình:** [bao_cao_4_mo_hinh.md](file:///e:/NLP-main/reports/lan1_viepaws/tong_hop_4_mo_hinh/bao_cao_4_mo_hinh.md)

---

## 1. Tổng quan Kiến trúc 5 Giai đoạn

Mô hình chuẩn gốc **`lan1_viepaws`** giải bài toán phát hiện cặp câu đồng nghĩa / trùng ý tiếng Việt (*Vietnamese Paraphrase Identification*) trên bộ dữ liệu đối kháng **`ViePAWS`** (`data/lan1`) theo luồng 5 giai đoạn nối tiếp:

```text
[01. Đầu vào (s1, s2)]
        │
        ▼
[02. Tiền xử lý & BPE (NFC, giữ hoa/thường, pyvi, đóng gói 2 chiều (A,B) & (B,A), max 256)]
        │
        ▼
[03. PhoBERT Cross-Encoder chia sẻ trọng số θ̂ (03A nhánh thuận & 03B nhánh nghịch)]
        │   Embedding + 12 tầng Transformer (Full Cross-Attention) + CLS Pooling + Head
        ▼
[04. Hiệu chuẩn Temperature Scaling (T* = 1.2691) & Đối xứng hóa (bidirectional_avg)]
        │
        ▼
[05. Quyết định Phân loại theo ngưỡng có chặn (τ* = 0.4269) → ŷ ∈ {0: Khác ý, 1: Trùng ý}]
```

---

## 2. Chi tiết Từng Giai đoạn & Ví dụ Minh họa

### Giai đoạn 01 · Đầu vào (`[Câu A, Câu B]`)
- **Mục đích:** Tiếp nhận một cặp câu tiếng Việt chuẩn chính tả (có dấu) để đánh giá xem hai câu có cùng ý nghĩa hay không.
- **Hai ví dụ thực tế từ tập `ViePAWS test` sẽ dùng xuyên suốt bên dưới:**
  - **Ví dụ 1 — Cặp đảo vai trò (Nhãn thật = `0`: Khác ý):**
    - **Câu A ($s_1$):** *"Phụ nữ nhận ít lương hơn đàn ông."*
    - **Câu B ($s_2$):** *"Đàn ông nhận ít lương hơn phụ nữ."*
    - *Đặc điểm khó:* Hai câu gần như trùng 100% tập từ vựng, chỉ tráo vị trí chủ ngữ–tân ngữ nên các phương pháp đếm từ (`TF-IDF`) hoặc mã hóa độc lập (`Bi-Encoder`) rất dễ chấm nhầm là trùng ý.
  - **Ví dụ 2 — Cặp đồng nghĩa (Nhãn thật = `1`: Trùng ý):**
    - **Câu A ($s_1$):** *"Dolichopeza danbulla là một loài ruồi trong họ Ruồi hạc (Tipulidae)."*
    - **Câu B ($s_2$):** *"Dolichopeza danbulla là một loài ruồi thuộc họ Ruồi hạc (Tipulidae)."*

---

### Giai đoạn 02 · Tiền xử lý & Mã hóa BPE ([preprocessing.py](file:///e:/NLP-main/src/preprocessing.py))

Mọi dữ liệu ở cả lúc huấn luyện lẫn suy luận đều đi qua cùng lớp `TextPreprocessor` với 4 bước cố định:

1. **Chuẩn hóa Unicode `NFC` & xóa ký tự ẩn:**
   - Đưa toàn bộ dấu tiếng Việt về dạng dựng sẵn `NFC` (`unicodedata.normalize("NFC", text)`) để tránh lỗi cùng chữ `"hòa"` nhưng khác mã byte giữa `NFC` và `NFD`.
   - Loại bỏ ký tự điều khiển vô hình (`\u200b`, `\u200c`, `\u200d`, `\ufeff`, `\u00ad`), gộp nhiều khoảng trắng liên tiếp thành 1 dấu cách.
2. **Giữ nguyên chữ hoa / thường (`lowercase: false`):**
   - `vinai/phobert-base-v2` là mô hình phân biệt hoa/thường (*cased*). Giữ nguyên chữ hoa giúp bảo toàn thực thể và tên riêng (ví dụ: `"Đại học Sorbonne"`, `"VTV"`, `"Tipulidae"`).
3. **Tách từ tiếng Việt bằng `pyvi` (`ViTokenizer.tokenize`):**
   - PhoBERT được tiền huấn luyện trên văn bản đã tách từ ghép bằng dấu gạch dưới `_`.
   - **Ví dụ 1 sau tách từ:**
     - `A`: `"Phụ_nữ nhận ít lương hơn đàn_ông ."`
     - `B`: `"Đàn_ông nhận ít lương hơn phụ_nữ ."`
4. **Đường tắt đồng nhất (*Fast-path*) & Ghép cặp BPE hai chiều:**
   - **Fast-path:** Nếu sau khi làm sạch mà hai câu giống hệt nhau (`clean(s1) == clean(s2)` hoặc `A == B`), hệ thống bỏ qua mạng neural và trả thẳng $P_{\text{sym}} = 1.0$.
   - **Đóng gói 2 chiều:** Nếu khác nhau, tạo đồng thời 2 chuỗi đầu vào cho `PhobertTokenizer` (từ vựng BPE `64.001` token, giới hạn `max_length = 256`, cắt dài nhất trước `truncation = longest_first`):
     - **Chiều thuận `(A, B)`:** `<s> Phụ_nữ nhận ít lương hơn đàn_ông . </s></s> Đàn_ông nhận ít lương hơn phụ_nữ . </s>` → mảng ID `[0, ..., 2, 2, ..., 2]`
     - **Chiều nghịch `(B, A)`:** `<s> Đàn_ông nhận ít lương hơn phụ_nữ . </s></s> Phụ_nữ nhận ít lương hơn đàn_ông . </s>` → mảng ID `[0, ..., 2, 2, ..., 2]`

---

### Giai đoạn 03 · PhoBERT Cross-Encoder Hai chiều Chia sẻ Trọng số ([cross_encoder.py](file:///e:/NLP-main/src/cross_encoder.py))

#### 3.1. "Chia sẻ trọng số ($\hat{\theta}$)" nghĩa là gì?
- Hệ thống **chỉ có duy nhất 1 mô hình** `vinai/phobert-base-v2` đã fine-tune (~135 triệu tham số, lưu trong 1 file `model.safetensors`).
- Hai nhánh **`03A` (chiều thuận)** và **`03B` (chiều nghịch)** không phải 2 mô hình khác nhau, mà là **2 lượt chạy qua cùng 1 bộ trọng số $\hat{\theta}$** (được gom vào chung 1 batch để tính song song trên GPU).
- *Ẩn dụ dễ hiểu:* Giống như **1 giám khảo duy nhất chấm cùng cặp câu 2 lần** — lần 1 đọc câu A trước câu B, lần 2 đọc câu B trước câu A.

#### 3.2. Cấu trúc bên trong mô hình (`RobertaForSequenceClassification`)
1. **Tầng Embedding:**
   - Biến mỗi token ID thành vector `768` chiều (từ bảng `64.001 × 768`) rồi cộng thêm **Position Embedding** (`max_position_embeddings = 258`).
   - *Vai trò:* Nhờ mã hóa vị trí, mô hình phân biệt được từ `"Phụ_nữ"` đứng ở vị trí chủ ngữ (đầu câu) khác với vị trí tân ngữ (cuối câu).
2. **12 tầng Transformer Encoder (`Full Cross-Attention`):**
   - Mỗi tầng gồm **12 đầu chú ý (`12 heads × 64 chiều = 768`)** và mạng truyền thẳng **FFN (`768 → 3072 → 768`, hàm kích hoạt `GELU`, `dropout = 0.1`)**.
   - Ở mỗi đầu chú ý, mọi token của cả 2 câu tính tương tác trực tiếp với nhau theo công thức:
     $$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{64}}\right)V$$
   - *Ví dụ minh họa tác dụng:* Trên Ví dụ 1, token `"Phụ_nữ"` ở câu A đối chiếu trực tiếp với `"Đàn_ông"` (đầu câu B) và `"phụ_nữ"` (cuối câu B) qua 12 tầng chú ý chéo → phát hiện ngay sự hoán vị chủ–tân ngữ. Ngược lại, `TF-IDF` hay `Bi-Encoder` không có tương tác chéo giữa từng cặp token nên bị đánh lừa.
3. **CLS Pooling (`<s>`) & Classifier Head:**
   - Lấy vector ngữ cảnh tổng hợp tại token đầu câu `<s>`: $h = \text{last\_hidden\_state}[:, 0] \in \mathbb{R}^{768}$.
   - Đưa qua đầu phân loại 2 lớp:
     $$h \xrightarrow{\text{Drop}(0.1)} \xrightarrow{\text{Linear}(768 \to 768)} \xrightarrow{\tanh} \xrightarrow{\text{Drop}(0.1)} \xrightarrow{\text{Linear}(768 \to 2)} z = [z_0, z_1] \in \mathbb{R}^2$$
   - Trong đó $z_0$ là điểm thô (*logit*) cho lớp **`0` (Khác ý)** và $z_1$ là điểm thô cho lớp **`1` (Trùng ý)**.
   - **Ví dụ minh họa đầu ra sau 2 nhánh (Ví dụ 1 — đảo vai trò):**
     - Nhánh `03A` `(A, B)`: $z_{AB} = [1.80,\; -1.90]$ *(nghiêng mạnh về lớp 0)*
     - Nhánh `03B` `(B, A)`: $z_{BA} = [1.95,\; -1.85]$ *(có thể chênh nhẹ do thứ tự câu)*

---

### Giai đoạn 04 · Hiệu chuẩn (`Temperature Scaling`) & Đối xứng hóa (`bidirectional_avg`)

#### 4.1. Temperature Scaling ($T^* = 1.2691$)
- **Vấn đề:** Sau khi fine-tune, mạng Transformer thường bị **quá tự tin** (*overconfident*), đẩy giá trị logits lên rất lớn khiến xác suất toàn sát `0.0001` hoặc `0.9999` dù đôi lúc dự đoán sai.
- **Giải pháp:** Chia vector logits $z$ cho một số dương $T^*$ (*Temperature*) trước khi tính Softmax để "làm dịu" phân bố xác suất:
  $$p = \operatorname{softmax}\!\left(\frac{z}{T^*}\right)_1 = \frac{e^{z_1 / T^*}}{e^{z_0 / T^*} + e^{z_1 / T^*}}$$
- **Cách tìm $T^*$:** Tối ưu trên tập thẩm định `dev` (`1.106` cặp, không chạm tập `test`) bằng thuật toán `minimize_scalar` để cực tiểu hóa sai số logarit (NLL):
  $$T^* = \arg\min_{T \in [0.05,\, 20.0]} \operatorname{NLL}(\mathcal{D}_{\text{dev}}; T) = \mathbf{1.2691}$$
  *(Hiệu quả đo trên `dev`: `NLL` giảm `0.2438 → 0.2321`, `Brier` giảm `0.0648 → 0.0627`, `ECE` giảm `0.0406 → 0.0314`.)*
- **Giải thích chỉ số hiệu chuẩn (càng nhỏ càng tốt):**
  - **NLL (*Negative Log-Likelihood* — độ mất mát logarit âm):** Chính là *Binary Cross-Entropy / Log Loss* ([cross_encoder.py](file:///e:/NLP-main/src/cross_encoder.py#L148-L152), [eval_cross_encoder.py](file:///e:/NLP-main/src/eval_cross_encoder.py#L81)), dùng để phạt nặng các dự đoán sai nhưng lại gán xác suất quá tự tin:
    $$\text{NLL} = -\frac{1}{N}\sum_{i=1}^{N}\Big[y_i \log(p_i) + (1 - y_i)\log(1 - p_i)\Big]$$
  - **ECE (*Expected Calibration Error* — sai số hiệu chuẩn kỳ vọng):** Đo độ lệch giữa xác suất mô hình dự đoán và tỷ lệ nhãn `1` thực tế. Hàm `compute_ece` ([eval_cross_encoder.py](file:///e:/NLP-main/src/eval_cross_encoder.py#L26-L42)) chia `[0, 1]` thành `10` khoảng đều nhau (`[0.0–0.1), ..., [0.9–1.0]`) rồi tính trung bình có trọng số chênh lệch giữa tỷ lệ nhãn thật và xác suất trung bình ở mỗi khoảng:
    $$\text{ECE} = \sum_{b=1}^{10} \frac{|B_b|}{N}\,\big|\text{rate}(B_b) - \text{conf}(B_b)\big|$$

#### 4.2. Trung bình đối xứng hai chiều (`bidirectional_avg`)
- **Công thức:**
  $$P_{\text{sym}}(A, B) = \frac{1}{2}\big(p_{AB} + p_{BA}\big) = \frac{1}{2}\left[\operatorname{softmax}\!\left(\frac{z_{AB}}{T^*}\right)_1 + \operatorname{softmax}\!\left(\frac{z_{BA}}{T^*}\right)_1\right]$$
- **Ý nghĩa:** Do phép cộng có tính giao hoán, $P_{\text{sym}}(A, B) \equiv P_{\text{sym}}(B, A)$ — triệt tiêu hoàn toàn hiện tượng nhập `(A, B)` ra kết quả khác với `(B, A)`.

#### 4.3. Ví dụ tính tay từng bước (với $T^* = 1.2691$)
- **Với Ví dụ 1 (Đảo vai trò — $z_{AB} = [1.80, -1.90]$, $z_{BA} = [1.95, -1.85]$):**
  - Chiều thuận `(A, B)`:
    - $z_0 / T^* = 1.80 / 1.2691 = 1.418 \;\Rightarrow\; e^{1.418} \approx 4.130$
    - $z_1 / T^* = -1.90 / 1.2691 = -1.497 \;\Rightarrow\; e^{-1.497} \approx 0.224$
    - $p_{AB} = \dfrac{0.224}{4.130 + 0.224} \approx \mathbf{0.0514}$ (`5.14%`)
  - Chiều nghịch `(B, A)`:
    - $z_0 / T^* = 1.95 / 1.2691 = 1.537 \;\Rightarrow\; e^{1.537} \approx 4.648$
    - $z_1 / T^* = -1.85 / 1.2691 = -1.458 \;\Rightarrow\; e^{-1.458} \approx 0.233$
    - $p_{BA} = \dfrac{0.233}{4.648 + 0.233} \approx \mathbf{0.0477}$ (`4.77%`)
  - **Trung bình 2 chiều:**
    $$P_{\text{sym}} = \frac{0.0514 + 0.0477}{2} \approx \mathbf{0.0496 \approx 0.050}$$
- **Với Ví dụ 2 (Đồng nghĩa — ví dụ minh họa $z_{AB} = [-1.85, 1.95]$, $z_{BA} = [-1.80, 1.90]$):**
  - $p_{AB} \approx 0.952$, $p_{BA} \approx 0.949 \;\Rightarrow\; P_{\text{sym}} \approx \mathbf{0.951}$.

---

### Giai đoạn 05 · Quyết định Phân loại theo Ngưỡng Có chặn ($\tau^* = 0.4269$)

- **Cách chọn ngưỡng $\tau^*$:** Sau khi có xác suất đã hiệu chuẩn $P_{\text{sym}}$ trên `dev`, quét tìm ngưỡng tối đa hóa `dev F1` nhưng **chặn trong vùng an toàn `[0.35, 0.65]`** (tránh tụt ngưỡng quá thấp xuống `0.2411` gây bùng Dương tính giả như bản `v1`):
  $$\tau^* = \arg\max_{\tau \in [0.35,\, 0.65]} F_1(\mathcal{D}_{\text{dev}}; \tau) = \mathbf{0.4269}$$
- **Quy tắc ra nhãn cuối:**
  $$\hat{y}(A, B) = \begin{cases} 1 \text{ (Trùng ý)} & \text{nếu } P_{\text{sym}}(A, B) \ge 0.4269 \\ 0 \text{ (Khác ý)} & \text{nếu } P_{\text{sym}}(A, B) < 0.4269 \end{cases}$$
- **Áp dụng vào 2 ví dụ:**
  - **Ví dụ 1 (Đảo vai trò):** $P_{\text{sym}} = 0.050 < 0.4269 \;\Rightarrow\; \hat{y} = \mathbf{0}$ (**Khác ý** ✅ — đúng nhãn thật).
  - **Ví dụ 2 (Đồng nghĩa):** $P_{\text{sym}} = 0.951 \ge 0.4269 \;\Rightarrow\; \hat{y} = \mathbf{1}$ (**Trùng ý** ✅ — đúng nhãn thật).

---

## 3. Pha Huấn luyện Ngoại tuyến & Ý nghĩa các Siêu tham số Đặc thù

Quá trình huấn luyện nằm tại [train_cross_encoder_v2.py](file:///e:/NLP-main/src/train_cross_encoder_v2.py) trên tập `data/lan1` (`ViePAWS`):

| Thành phần | Thiết lập cụ thể | Giải thích & Ví dụ tác dụng |
| :--- | :--- | :--- |
| **Tăng cường 2 chiều (`bidirectional_augment`)** | `train`: `8.860 → 17.707` mẫu | Mỗi cặp `(A, B)` khác nhau được thêm bản đảo `(B, A)` giữ nguyên nhãn để mô hình học tính đối xứng ngay từ lúc train. |
| **Trọng số nhóm khó (`w_role = 1.4`)** | `np__role_permutation: 1.4`, nhóm khác `1.0` | Phạt nặng hơn **40%** mỗi khi mô hình đoán sai cặp **đảo vai trò** (nhóm yếu nhất ở bản `v1`). Kết quả: độ chính xác nhóm này tăng từ `82.81%` lên **`86.98%`** (giảm `8` lỗi). |
| **Làm mượt nhãn (`label_smoothing = 0.05`)** | Nhãn cứng `[0, 1]` → nhãn mềm `[0.025, 0.975]` | Thay vì ép mô hình chắc chắn tuyệt đối `100%`, làm mềm đi `5%` giúp giảm quá tự tin và giảm quá khớp. Kết quả: $T^*$ giảm mạnh từ `2.0984` (`v1`) xuống **`1.2691`**, `test NLL` giảm `0.2054 → 0.1892`. |
| **Tối ưu hóa & Bộ nhớ GPU** | `AdamW` (`lr=2e-5`, `wd=0.01`, warmup `10%`, `clip=1.0`), `batch=4 × grad_accum=8` (eff_batch `32`), `4 epochs`, `fp16`, `gradient_checkpointing` | Huấn luyện ổn định trong ~29,7 phút trên GPU `4 GB VRAM` (`RTX 3050 Ti`). |
| **Chọn checkpoint tốt nhất** | Eval `2 lần/epoch` trên `dev` theo **`ROC-AUC`** | Chọn đỉnh hội tụ tại **`ep3_step4427`** (Epoch `3.0`, `dev ROC-AUC = 0.9809`). |
| **Khóa toàn vẹn (`SHA-256 fingerprint`)** | Lưu trong [metadata.json](file:///e:/NLP-main/artifacts/lan1_viepaws/cross_encoder_v2/best/metadata.json) | Băm SHA-256 kết hợp trọng số `model.safetensors` + tokenizer + kết quả chạy thử của `TextPreprocessor`. Nếu lúc nạp bị lệch cấu hình sẽ báo lỗi ngay (*fail-fast*). |

**Công thức hàm mất mát huấn luyện:**
$$\mathcal{L}(\theta) = \frac{\sum_{i=1}^{B} w_{g(i)}\,\ell_{\text{LS}}\!\left(f_\theta(\mathbf{x}_i),\, y_i;\, \varepsilon = 0.05\right)}{\sum_{i=1}^{B} w_{g(i)}}$$

---

## 4. Kết quả Kiểm chứng Đối chiếu 4 Mô hình trên `ViePAWS test` (`1.096` cặp)

Toàn bộ 4 mô hình đã được gom trong [artifacts/lan1_viepaws](file:///e:/NLP-main/artifacts/lan1_viepaws) và kiểm chứng trực tiếp trên cùng `data/lan1/test.json` (chi tiết tại [bao_cao_4_mo_hinh.md](file:///e:/NLP-main/reports/lan1_viepaws/tong_hop_4_mo_hinh/bao_cao_4_mo_hinh.md)):

| Mô hình | Ngưỡng | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Tổng lỗi (`FP + FN`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + Cosine** | `0.7130` | `50.09%` | `49.95%` | `97.99%` | `66.17%` | `0.5965` | `0.6189` | `547` (`536 + 11`) |
| **PhoBERT gốc (chưa FT)** | `0.5000` | `49.73%` | `49.52%` | `47.44%` | `48.46%` | `0.4884` | `0.5052` | `551` (`264 + 287`) |
| **Bi-Encoder (đã FT)** | `0.8923` | `86.95%` | `84.21%` | `90.84%` | `87.40%` | `0.9430` | `0.9313` | `143` (`93 + 50`) |
| **PhoBERT Cross-Encoder (`lan1_v2`)** | `0.4269` | **`93.89%`** | **`91.80%`** | **`96.34%`** | **`94.01%`** | **`0.9813`** | **`0.9808`** | **`67` (`47 + 20`)** |

**Kiểm chứng tổng quát hóa (`seen` vs `unseen` trên `test`):**
- Nhóm câu chưa từng xuất hiện trong tập train (`unseen`, `597` cặp) đạt **`94.81%`** Accuracy / **`94.68%`** F1 — cao hơn nhóm `seen` (`92.79%`), khẳng định mô hình học được bản chất ngữ nghĩa–cú pháp chứ không học vẹt.
