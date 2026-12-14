# Cách Lọc & Chọn Bộ ViQP (Bản Siêu Ngắn Gọn, Dễ Hiểu)

> **Ảnh minh họa:** [02_bieu_do_viqp.png](file:///e:/NLP-main/baocao/bieudo/dataset/02_bieu_do_viqp.png)

---

## 1. Dữ liệu gốc bị sao?

Bộ ViQP gốc gồm **2.907 nhóm câu hỏi** (mỗi nhóm gồm vài câu hỏi cùng 1 ý, viết khác cách).  
Nhưng file gốc ghép tất cả các câu trong cùng nhóm với nhau thành **56.068 cặp**, nên gặp 3 lỗi:

1. **100% là Trùng ý (Nhãn 1)**, không có cặp **Khác ý (Nhãn 0)**.
2. **Không có tập Dev** (chỉ có Train và Test).
3. **Bị lặp quá nhiều** vì nhóm nhiều câu bị nhân bản ra hàng chục cặp giống nhau.

---

## 2. Cách làm lại (Chỉ 3 bước)

### Bước 1: Chia nguyên nhóm vào 3 giỏ (`Train / Dev / Test`)
- Lấy **2.000 nhóm** cho `Train`, **335 nhóm** cho `Dev`, **572 nhóm** cho `Test`.
- **Mục đích:** Câu nào đã nằm ở giỏ học (`Train`) thì tuyệt đối không xuất hiện ở giỏ thi (`Test`) → **0% lộ đề**.

### Bước 2: Chọn cặp Trùng ý (Nhãn `1`) — Lấy 2 câu CÙNG NHÓM
- Thay vì lấy hết cả chục cặp trong một nhóm, mỗi nhóm chỉ nhặt **1–2 cặp tiêu biểu nhất**:
  - Ưu tiên cặp **viết khác từ nhau một chút** (không quá giống hệt mặt chữ).
  - Ưu tiên giữ lại cặp **có từ phủ định nhưng vẫn đồng nghĩa** (VD: *"Cần **tránh** làm gì?"* ↔ *"**Không nên** làm gì?"*).
- 👉 Thu gọn còn đúng: **2.400** (Train) · **335** (Dev) · **500** (Test).

### Bước 3: Tạo cặp Khác ý (Nhãn `0`) — Ghép 2 câu TỪ 2 NHÓM KHÁC NHAU
- Không ghép bừa 2 câu lạc đề (vì quá dễ), mà chọn **2 câu giống mặt chữ nhưng hỏi khác thông tin**:
  - **Câu 1 (nhóm địa điểm):** *"Nơi bệnh nhân **đến khám bệnh**?"*
  - **Câu 2 (nhóm thời gian):** *"Bệnh nhân đến khám **ngày nào**?"*
- Nếu 2 câu giống nhau quá mức (sợ lỡ trùng nghĩa thật) thì **bỏ đi, không ghép**.
- Tạo số lượng đúng bằng Nhãn 1 (**2.400 / 335 / 500**) → cân bằng tròn **50 / 50**.

---

## 3. Tóm tắt Trước vs Sau

| | Trước (Gốc) | Sau khi lọc |
| :--- | :---: | :---: |
| **Train / Dev / Test** | `34.506` / **`0`** / `21.562` | **`4.800` / `670` / `1.000`** |
| **Tỷ lệ Trùng ý : Khác ý** | `100% : 0%` | **`50% : 50%`** |
| **Lộ câu hỏi giữa các tập** | Dễ bị lộ nếu tách bừa | **`0%`** (chia nguyên nhóm) |

---

## 4. Một câu chốt để nói khi thuyết trình

> *"Em không dùng file gốc vì nó chỉ toàn nhãn 1, lặp nhiều và thiếu Dev. Em chia nguyên từng nhóm câu hỏi vào 3 tập Train/Dev/Test cho khỏi lộ đề; mỗi nhóm chỉ nhặt 1–2 cặp đồng nghĩa hay nhất làm nhãn 1, rồi ghép chéo các câu hỏi khác nhóm nhưng giống từ và khác mục đích hỏi làm nhãn 0 cho cân 50/50."*
