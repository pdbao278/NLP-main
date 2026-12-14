# Phân tích bộ dữ liệu ViePAWS

- **Nguồn dữ liệu:** `data/raw/ViePAWS/` (`train.json`, `dev .json`, `test.json`) — giống hoàn toàn bản trong `data/lan1/`.
- **Tổng số mẫu:** **11.062 cặp câu** (chia theo tỷ lệ **80,1% Train / 10,0% Dev / 9,9% Test**).
- **Cấu trúc trường dữ liệu:** `id`, `sentence1`, `sentence2`, `label`, `type`, `jac_score`, `bleu_score`.

---

## 1. Phân bố nhãn (`label`)

Bộ dữ liệu rất cân bằng (~50/50) trên cả 3 tập Train, Dev và Test:

| Tập | Tổng cặp | Nhãn `1` (Paraphrase) | Nhãn `0` (Non-paraphrase) |
|---|---:|---:|---:|
| Train | 8.860 | 4.448 (50,20%) | 4.412 (49,80%) |
| Dev | 1.106 | 541 (48,92%) | 565 (51,08%) |
| Test | 1.096 | 546 (49,82%) | 550 (50,18%) |
| **Tổng** | **11.062** | **5.535 (50,04%)** | **5.527 (49,96%)** |

---

## 2. Phân bố loại (`type`)

Gồm đúng **4 loại** ánh xạ 1–1 với nhãn. Ba nhóm nhãn `0` được phân bổ gần đều nhau (mỗi nhóm chiếm ~16–18% tổng bộ dữ liệu, tương đương ~1/3 lượng nhãn `0`):

| Loại (`type`) | Nhãn | Train | Dev | Test | Tổng | Tỷ lệ |
|---|---:|---:|---:|---:|---:|---:|
| `p` (Paraphrase) | 1 | 4.448 | 541 | 546 | 5.535 | 50,04% |
| `np__action_permutation` (Đổi hành động) | 0 | 1.603 | 201 | 179 | 1.983 | 17,93% |
| `np__context_permutation` (Đổi ngữ cảnh) | 0 | 1.419 | 181 | 179 | 1.779 | 16,08% |
| `np__role_permutation` (Đảo vai trò) | 0 | 1.390 | 183 | 192 | 1.765 | 15,96% |

![Phân bố Nhãn và Loại câu trong bộ dữ liệu ViePAWS](charts/01_phan_bo_nhan_va_loai.png)

---

## 3. Phân bố số từ (đếm theo âm tiết tách khoảng trắng)

### Tổng quan toàn tập (22.124 câu đơn)
- **Min:** 10 từ | **Trung vị:** 25 từ | **Trung bình:** 27,64 từ | **p95:** 55 từ | **Max:** 127 từ.
- **Theo khoảng độ dài:**
  - `≤ 10 từ`: 80 câu (0,36%) — độ dài tối thiểu được lọc từ 10 từ trở lên.
  - `11 – 20 từ`: 8.267 câu (37,37%).
  - `21 – 30 từ`: 6.153 câu (27,81%).
  - `31 – 50 từ`: 6.088 câu (27,52%).
  - `> 50 từ`: 1.536 câu (6,94%).
- **Chênh lệch độ dài trong từng cặp (`|len(S1) - len(S2)|`):** trung vị = **0 từ**, trung bình = **0,75 từ**, p95 = **3 từ**, max = **14 từ**. Có **54,6%** cặp (6.038/11.062) có hai câu dài bằng nhau tuyệt đối.

### Chi tiết số từ theo từng tập và từng loại

| Nhóm | Trung vị | Trung bình | p95 | Max | Chênh lệch TB | Cặp bằng độ dài |
|---|---:|---:|---:|---:|---:|---:|
| Train (8.860 cặp) | 25 | 27,57 | 55 | 127 | 0,75 | 54,3% |
| Dev (1.106 cặp) | 25 | 28,13 | 57 | 100 | 0,75 | 54,2% |
| Test (1.096 cặp) | 25 | 27,74 | 53 | 109 | 0,73 | 57,1% |
| **`p`** | 26 | 28,85 | 57 | 127 | 0,93 | 43,2% |
| **`np__role_permutation`** | 26 | 28,53 | 54 | 127 | 0,76 | 62,3% |
| **`np__action_permutation`** | 25 | 27,60 | 54 | 103 | 0,57 | 59,2% |
| **`np__context_permutation`** | **19** | **23,05** | **47** | 95 | **0,37** | **77,2%** |

> **Nhận xét:** Nhóm `np__context_permutation` có độ dài ngắn hơn rõ rệt so với 3 nhóm còn lại (trung vị 19 từ so với 25–26 từ) và có tới **77,2%** cặp giữ nguyên số từ (thường chỉ thay thế 1–1 các yếu tố ngữ cảnh như ngày/năm, phủ định, vị trí).

![Phân bố Số từ trong bộ dữ liệu ViePAWS](charts/02_phan_bo_so_tu.png)

---

## 4. Phân tích độ trùng lặp (`jac_score` & `bleu_score`)

### Tổng quan toàn tập
- **Jaccard (`jac_score`):** min = **70,00%**, trung vị = **84,62%**, trung bình = **83,83%**, max = **100,00%**. Không có cặp nào dưới ngưỡng 70%.
  - `< 70%`: 0 cặp (0,00%)
  - `70 – 79,9%`: 3.081 cặp (27,85%)
  - `80 – 89,9%`: 5.624 cặp (**50,84%**)
  - `90 – 99,9%`: 2.298 cặp (20,77%)
  - `100%`: 59 cặp (0,53%)
- **BLEU (`bleu_score`):** min = **15,57**, trung vị = **76,92**, trung bình = **76,45**, max = **94,99**.
- **Trùng 100% tập từ (Bag-of-Words giống hệt nhau, chỉ đảo thứ tự):** **421 cặp (3,81%)**; trong đó có **11 cặp** ở nhóm `p` trùng hoàn toàn chuỗi ký tự (`S1 == S2`).

### Chi tiết độ trùng lặp theo từng loại

| Loại | Jaccard TB | Jaccard (min – max) | BLEU TB | BLEU (min – max) | Trùng 100% tập từ (BoW) |
|---|---:|---:|---:|---:|---:|
| `p` | 83,62% | 70,00 – 100,00% | 75,90 | 32,65 – 94,92 | 87 (1,57%) |
| `np__action_permutation` | 83,63% | 70,00 – 95,00% | 80,22 | 43,75 – 94,99 | 0 (0,00%) |
| `np__context_permutation` | **85,36%** | 70,00 – 100,00% | **82,17** | 35,93 – 94,99 | 3 (0,17%) |
| `np__role_permutation` | 83,17% | 70,00 – 100,00% | **68,15** | 15,57 – 94,52 | **331 (18,75%)** |

![Phân tích Độ trùng lặp từ vựng](charts/03_do_trung_lap_jaccard_bleu.png)

![Tương quan Jaccard vs BLEU theo từng loại](charts/04_tuong_quan_jaccard_vs_bleu.png)

---

## 5. Tổng kết đặc trưng bộ dữ liệu

1. **Cân bằng nhãn và đa dạng loại nhiễu:** Tỷ lệ nhãn 1/0 gần như 50/50 ở mọi tập; nhãn 0 được chia đều cho 3 cơ chế gây nhiễu (đổi hành động, đổi ngữ cảnh, đảo vai trò).
2. **Độ trùng lặp từ vựng cực cao (tính chất đối kháng):** 100% các cặp đều có Jaccard ≥ 70%, phần lớn nằm ở khoảng 80–90%. Đáng chú ý, hai nhóm nhãn `0` là `np__context_permutation` (BLEU 82,17) và `np__action_permutation` (BLEU 80,22) còn có độ trùng bề mặt **cao hơn** cả nhóm paraphrase `p` (BLEU 75,90).
3. **Đặc trưng tách biệt của `np__role_permutation`:** Gần **1/5 số cặp (18,75%)** sử dụng **y hệt tập từ** giữa hai câu, khiến Jaccard vẫn đạt 83,17% (có cụm tập trung tại 100%), nhưng BLEU giảm mạnh xuống 68,15 do đảo vị trí chủ–tân ngữ. Đây là lý do các mô hình không nhạy với trật tự từ và tương tác chéo (như TF-IDF hoặc Bi-Encoder đơn thuần) dễ bị đánh lừa trên ViePAWS.
