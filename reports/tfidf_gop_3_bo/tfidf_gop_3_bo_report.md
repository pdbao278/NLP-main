# Báo cáo Mô hình TF-IDF + Cosine Similarity trên Tập Dữ liệu Mới (`data/gop_3_bo/`)

> **Cấu hình:** `configs/tfidf_gop_3_bo_config.yaml` · **Script:** `src/tfidf_gop_3_bo.py`
> **Thư mục mô hình mới:** `artifacts\tfidf_gop_3_bo` · **Báo cáo mới:** `reports\tfidf_gop_3_bo`
> **Tiền xử lý:** `pyvi` (`use_word_segmentation=True`, `lowercase=False`) · **TF-IDF:** `ngram_range=[1, 2]`, `sublinear_tf=True`, `lowercase=True`
> **Từ vựng (`vocab_size`):** `159,012` n-gram (fit duy nhất trên `23,629` câu thuộc `train.json`)
> **Thời gian fit:** `0.7350s` · **Ngưỡng tối ưu F1 chọn trên `dev`:** `0.4475` (Dev F1 = `70.19%`)

---

## 1. Tổng hợp Kết quả trên `dev` và 5 Mặt cắt `test` (tại ngưỡng `dev = 0.4475`)

| Tập dữ liệu | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TP / FP / TN / FN | Tổng lỗi | Tốc độ (`ms/cặp`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev` | 1,986 | 62.74% | 55.48% | 95.50% | 70.19% | 0.6356 | 0.5623 | 871 / 699 / 375 / 41 | 740 | 0.0419 |
| `test` | 2,328 | 65.85% | 58.73% | 91.48% | 71.54% | 0.6442 | 0.5848 | 999 / 702 / 534 / 93 | 795 | 0.0381 |
| `test_viepaws` | 1,096 | 49.82% | 49.82% | 100.00% | 66.50% | 0.5975 | 0.6211 | 546 / 550 / 0 / 0 | 550 | 0.0511 |
| `test_viqp` | 1,000 | 87.30% | 92.10% | 81.60% | 86.53% | 0.9399 | 0.9411 | 408 / 35 / 465 / 92 | 127 | 0.0240 |
| `test_vianli` | 160 | 48.75% | 10.00% | 90.00% | 18.00% | 0.7007 | 0.1096 | 9 / 81 / 69 / 1 | 82 | 0.0684 |
| `test_double_neg` | 72 | 50.00% | 50.00% | 100.00% | 66.67% | 0.3032 | 0.3867 | 36 / 36 / 0 / 0 | 36 | 0.0562 |

### Đối chiếu thêm ở ngưỡng mặc định `0.5000`

| Tập dữ liệu | Accuracy (`@0.50`) | F1 (`@0.50`) | Accuracy (`@dev_thr`) | F1 (`@dev_thr`) |
| :--- | :---: | :---: | :---: | :---: |
| `dev` | 62.59% | 69.39% | 62.74% | 70.19% |
| `test` | 64.99% | 70.18% | 65.85% | 71.54% |
| `test_viepaws` | 49.82% | 66.50% | 49.82% | 66.50% |
| `test_viqp` | 84.60% | 82.74% | 87.30% | 86.53% |
| `test_vianli` | 53.12% | 17.58% | 48.75% | 18.00% |
| `test_double_neg` | 50.00% | 66.67% | 50.00% | 66.67% |

---

## 2. Phân rã theo từng nhóm `type` trên `test` tổng hợp

| Nhóm (`type`) | Nhãn thật | Tổng | Đúng | Sai | Accuracy | Mean score | Median score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ai__double_neg_neg` | `0` | 36 | 0 | 36 | 0.00% | 0.8561 | 0.8628 |
| `ai__double_neg_pos` | `1` | 36 | 36 | 0 | 100.00% | 0.8029 | 0.8287 |
| `np__action_permutation` | `0` | 179 | 0 | 179 | 0.00% | 0.8774 | 0.8909 |
| `np__context_permutation` | `0` | 179 | 0 | 179 | 0.00% | 0.8725 | 0.8920 |
| `np__role_permutation` | `0` | 192 | 0 | 192 | 0.00% | 0.8902 | 0.9012 |
| `p` | `1` | 546 | 546 | 0 | 100.00% | 0.9029 | 0.9148 |
| `vianli__contra_neg` | `0` | 82 | 64 | 18 | 78.05% | 0.3296 | 0.3011 |
| `vianli__contra_other` | `0` | 68 | 5 | 63 | 7.35% | 0.6423 | 0.6351 |
| `vianli__equiv` | `1` | 10 | 9 | 1 | 90.00% | 0.6217 | 0.6404 |
| `viqp__hard_neg` | `0` | 500 | 465 | 35 | 93.00% | 0.2393 | 0.2207 |
| `viqp__pos` | `1` | 427 | 356 | 71 | 83.37% | 0.5878 | 0.5976 |
| `viqp__pos_neg` | `1` | 73 | 52 | 21 | 71.23% | 0.5141 | 0.5299 |

## 3. Phân rã theo `source` và kiểm tra `seen` vs `unseen` trên `test`

| Phân nhóm | Số mẫu | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Nguồn: `AI_DoubleNeg` | 72 | 50.00% | 50.00% | 100.00% | 66.67% | 0.3032 | 0.3867 |
| Nguồn: `ViANLI` | 160 | 48.75% | 10.00% | 90.00% | 18.00% | 0.7007 | 0.1096 |
| Nguồn: `ViQP` | 1000 | 87.30% | 92.10% | 81.60% | 86.53% | 0.9399 | 0.9411 |
| Nguồn: `ViePAWS` | 1096 | 49.82% | 49.82% | 100.00% | 66.50% | 0.5975 | 0.6211 |
| Tập `seen` | 509 | 52.65% | 52.37% | 100.00% | 68.74% | 0.5662 | 0.6362 |
| Tập `unseen` | 1819 | 69.54% | 61.42% | 88.75% | 72.60% | 0.6832 | 0.5808 |

## 4. Một số lỗi tự tin cao trên `test` (minh họa giới hạn của Bag-of-Words)

| Nguồn | Nhóm `type` | Nhãn thật | Dự đoán | Điểm TF-IDF | Câu 1 | Câu 2 |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| `ViePAWS` | `np__role_permutation` | `0` | `1` | `1.0000` | Người chơi điều khiển wisp bằng Stylus thông qua một màn hình cảm ứng (đối với phiên bản DS) hoặc Analog (đối với phiên bản PSP), di chuyển và ra lệnh cho các kỵ sĩ tấn công địch thủ. | Wisp điều khiển người chơi bằng Stylus thông qua một màn hình cảm ứng (đối với phiên bản DS) hoặc Analog (đối với phiên bản PSP), di chuyển và ra lệnh cho các kỵ sĩ tấn công địch thủ. |
| `ViePAWS` | `np__role_permutation` | `0` | `1` | `1.0000` | Chùa còn có tên là Serây tê chô mahatúp, trong tiếng Khmer có nghĩa là "do phúc đức tạo nên". | Serây tê chô mahatúp còn có tên là chùa, trong tiếng Khmer có nghĩa là "do phúc đức tạo nên". |
| `ViePAWS` | `np__action_permutation` | `0` | `1` | `1.0000` | Ông học hóa học tại đại học Sorbonne ở Paris; ở Đức hóa học hữu cơ và toán. | Ông giảng dạy hóa học tại đại học Sorbonne ở Paris; ở Đức hóa học hữu cơ và toán. |
| `ViePAWS` | `np__context_permutation` | `0` | `1` | `1.0000` | Việc xây dựng được hoàn thành năm 1655, trong vòng 1 năm. | Việc xây dựng được hoàn thành năm 1656, trong vòng 1 năm. |
| `ViePAWS` | `np__role_permutation` | `0` | `1` | `1.0000` | Cư Dị nói: "Đứa trẻ ba tuổi cũng biết nói như vậy". | Đứa trẻ ba tuổi nói: "Cư Dị cũng biết nói như vậy". |
| `ViePAWS` | `np__role_permutation` | `0` | `1` | `1.0000` | Al-Bahri mô tả cơ cấu hành chính chính thức và kho vũ khí rộng lớn của al-Qaeda. | Al-Qaeda mô tả cơ cấu hành chính chính thức và kho vũ khí rộng lớn của Al-Bahri. |
| `ViePAWS` | `np__role_permutation` | `0` | `1` | `1.0000` | Ông sai Trưởng sử Công Cừu Xứng đi đốc lương thảo. | Công Cừu Xứng sai Ông Trưởng sử đi đốc lương thảo. |
| `ViePAWS` | `np__role_permutation` | `0` | `1` | `1.0000` | Mặc dù anh ta cao hơn và béo hơn anh hùng của mình, Ubico tin rằng anh ta giống Bonaparte, và biệt danh của anh là "Tiểu Napoleon của xứ nhiệt đới". | Mặc dù anh ta cao hơn và béo hơn anh hùng của mình, Bonaparte tin rằng anh ta giống Ubico và biệt danh của anh là "Tiểu Napoleon của xứ nhiệt đới". |
