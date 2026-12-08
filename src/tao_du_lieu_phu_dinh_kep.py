"""Sinh bộ dữ liệu tăng cường Phủ định kép tiếng Việt (AI hỗ trợ + kiểm duyệt cấu trúc).

Thiết kế cân bằng 3 chiều:
1. Cân bằng nhãn (50/50): Mỗi ngữ cảnh (triplet) sinh đúng 1 cặp nhãn 1
   (phủ định kép <-> khẳng định) và 1 cặp nhãn 0 (phủ định kép <-> phủ định đơn).
2. Cân bằng thành phần (6 nhóm cấu trúc phủ định kép, mỗi nhóm đúng 30 ngữ cảnh = 60 cặp):
   - khong_the_khong     ("không thể không / không thể nào không")
   - khong_phai_khong    ("không phải (là) không / chẳng phải không")
   - khong_ai_khong      ("không ai không / chẳng ai không / không người nào không")
   - khong_bao_gio_khong ("không bao giờ không / chưa bao giờ không / không lần nào không")
   - khong_co_gi_khong   ("không có gì không / không nơi nào không / không việc gì không")
   - tu_vung_kep         ("không ngừng / không tránh khỏi / không thiếu / không khỏi")
3. Cân bằng độ dài: Trong mỗi nhóm chia đều 3 dải độ dài (ngắn 10-15 từ, trung bình 16-24 từ,
   dài 25-38 từ) để độ dài trung bình khớp sát `data/gop_3_bo` (~20-23 từ/câu).

Chia `train / dev / test` theo ngữ cảnh (20 / 4 / 6 mỗi nhóm -> 240 / 48 / 72 cặp),
bảo đảm 0% rò rỉ ngữ cảnh giữa 3 tập.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_RAW_DIR = ROOT / "data" / "raw" / "AI_DoubleNeg"

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_MULTISPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    normalized = unicodedata.normalize("NFC", str(text)).replace("\\/", "/")
    return _MULTISPACE_RE.sub(" ", normalized).strip()


def word_count(text: str) -> int:
    return len(_WORD_RE.findall(clean_text(text)))


def jaccard_pct(a: str, b: str) -> float:
    sa = set(_WORD_RE.findall(clean_text(a).lower()))
    sb = set(_WORD_RE.findall(clean_text(b).lower()))
    if not sa or not sb:
        return 0.0
    return round(100.0 * len(sa & sb) / len(sa | sb), 2)


# Định dạng mỗi phần tử: (nhóm_cấu_trúc, bậc_độ_dài, khẳng_định_A, phủ_định_kép_B, phủ_định_đơn_C)
# Quy ước: (A, B) -> label = 1 (đồng nghĩa); (B, C) -> label = 0 (trái nghĩa)
TRIPLETS: list[tuple[str, str, str, str, str]] = [
    # =========================================================================
    # NHÓM 1: khong_the_khong (30 ngữ cảnh: 10 ngắn, 10 trung bình, 10 dài)
    # =========================================================================
    # --- Ngắn (10) ---
    (
        "khong_the_khong", "ngan",
        "Mọi nhân viên đều bắt buộc phải tham dự cuộc họp sáng thứ Hai.",
        "Mọi nhân viên đều không thể không tham dự cuộc họp sáng thứ Hai.",
        "Nhân viên không cần phải tham dự cuộc họp sáng thứ Hai.",
    ),
    (
        "khong_the_khong", "ngan",
        "Học sinh lớp chín chắc chắn phải ôn tập kỹ trước kỳ thi tuyển sinh.",
        "Học sinh lớp chín không thể không ôn tập kỹ trước kỳ thi tuyển sinh.",
        "Học sinh lớp chín không cần ôn tập kỹ trước kỳ thi tuyển sinh.",
    ),
    (
        "khong_the_khong", "ngan",
        "Người lái xe máy bắt buộc phải đội mũ bảo hiểm khi ra đường.",
        "Người lái xe máy không thể không đội mũ bảo hiểm khi ra đường.",
        "Người lái xe máy không phải đội mũ bảo hiểm khi ra đường.",
    ),
    (
        "khong_the_khong", "ngan",
        "Bệnh nhân tiểu đường cần phải kiểm soát lượng đường nạp vào mỗi ngày.",
        "Bệnh nhân tiểu đường không thể không kiểm soát lượng đường nạp vào mỗi ngày.",
        "Bệnh nhân tiểu đường không cần kiểm soát lượng đường nạp vào mỗi ngày.",
    ),
    (
        "khong_the_khong", "ngan",
        "Doanh nghiệp xuất khẩu bắt buộc phải tuân thủ quy định kiểm dịch hàng hóa.",
        "Doanh nghiệp xuất khẩu không thể không tuân thủ quy định kiểm dịch hàng hóa.",
        "Doanh nghiệp xuất khẩu không cần tuân thủ quy định kiểm dịch hàng hóa.",
    ),
    (
        "khong_the_khong", "ngan",
        "Nhóm nghiên cứu chắc chắn phải kiểm chứng lại toàn bộ số liệu thực nghiệm.",
        "Nhóm nghiên cứu không thể không kiểm chứng lại toàn bộ số liệu thực nghiệm.",
        "Nhóm nghiên cứu không cần kiểm chứng lại toàn bộ số liệu thực nghiệm.",
    ),
    (
        "khong_the_khong", "ngan",
        "Khách đi máy bay buộc phải xuất trình giấy tờ tùy thân tại quầy thủ tục.",
        "Khách đi máy bay không thể không xuất trình giấy tờ tùy thân tại quầy thủ tục.",
        "Khách đi máy bay không phải xuất trình giấy tờ tùy thân tại quầy thủ tục.",
    ),
    (
        "khong_the_khong", "ngan",
        "Đội bóng buộc phải giành chiến thắng ở lượt trận cuối để đi tiếp.",
        "Đội bóng không thể không giành chiến thắng ở lượt trận cuối để đi tiếp.",
        "Đội bóng không cần giành chiến thắng ở lượt trận cuối để đi tiếp.",
    ),
    (
        "khong_the_khong", "ngan",
        "Ban quản lý tòa nhà phải kiểm tra hệ thống báo cháy định kỳ hằng tháng.",
        "Ban quản lý tòa nhà không thể không kiểm tra hệ thống báo cháy định kỳ hằng tháng.",
        "Ban quản lý tòa nhà không cần kiểm tra hệ thống báo cháy định kỳ hằng tháng.",
    ),
    (
        "khong_the_khong", "ngan",
        "Khi bàn về ẩm thực Huế, người ta chắc chắn phải nhắc đến món bún bò.",
        "Khi bàn về ẩm thực Huế, người ta không thể không nhắc đến món bún bò.",
        "Khi bàn về ẩm thực Huế, người ta không nhắc đến món bún bò.",
    ),
    # --- Trung bình (10) ---
    (
        "khong_the_khong", "trung_binh",
        "Để giảm thiểu tai nạn giao thông vào dịp lễ Tết, lực lượng chức năng bắt buộc phải tăng cường tuần tra ban đêm.",
        "Để giảm thiểu tai nạn giao thông vào dịp lễ Tết, lực lượng chức năng không thể không tăng cường tuần tra ban đêm.",
        "Để giảm thiểu tai nạn giao thông vào dịp lễ Tết, lực lượng chức năng không cần tăng cường tuần tra ban đêm.",
    ),
    (
        "khong_the_khong", "trung_binh",
        "Trước tốc độ phát triển nhanh của trí tuệ nhân tạo, các trường đại học chắc chắn phải cập nhật chương trình đào tạo.",
        "Trước tốc độ phát triển nhanh của trí tuệ nhân tạo, các trường đại học không thể không cập nhật chương trình đào tạo.",
        "Trước tốc độ phát triển nhanh của trí tuệ nhân tạo, các trường đại học không cần cập nhật chương trình đào tạo.",
    ),
    (
        "khong_the_khong", "trung_binh",
        "Khi xây dựng hệ thống thanh toán trực tuyến, kỹ sư phần mềm bắt buộc phải ưu tiên lớp bảo mật dữ liệu khách hàng.",
        "Khi xây dựng hệ thống thanh toán trực tuyến, kỹ sư phần mềm không thể không ưu tiên lớp bảo mật dữ liệu khách hàng.",
        "Khi xây dựng hệ thống thanh toán trực tuyến, kỹ sư phần mềm không ưu tiên lớp bảo mật dữ liệu khách hàng.",
    ),
    (
        "khong_the_khong", "trung_binh",
        "Mỗi khi mùa mưa bão đến gần, chính quyền các tỉnh ven biển buộc phải rà soát lại toàn bộ phương án sơ tán dân cư.",
        "Mỗi khi mùa mưa bão đến gần, chính quyền các tỉnh ven biển không thể không rà soát lại toàn bộ phương án sơ tán dân cư.",
        "Mỗi khi mùa mưa bão đến gần, chính quyền các tỉnh ven biển không cần rà soát lại phương án sơ tán dân cư.",
    ),
    (
        "khong_the_khong", "trung_binh",
        "Để duy trì uy tín lâu dài trên thị trường, nhà sản xuất chắc chắn phải minh bạch nguồn gốc nguyên liệu đầu vào.",
        "Để duy trì uy tín lâu dài trên thị trường, nhà sản xuất không thể không minh bạch nguồn gốc nguyên liệu đầu vào.",
        "Để duy trì uy tín lâu dài trên thị trường, nhà sản xuất không cần minh bạch nguồn gốc nguyên liệu đầu vào.",
    ),
    (
        "khong_the_khong", "trung_binh",
        "Trong giai đoạn hồi phục sau chấn thương đầu gối, vận động viên bắt buộc phải tuân theo phác đồ tập luyện của bác sĩ.",
        "Trong giai đoạn hồi phục sau chấn thương đầu gối, vận động viên không thể không tuân theo phác đồ tập luyện của bác sĩ.",
        "Trong giai đoạn hồi phục sau chấn thương đầu gối, vận động viên không cần tuân theo phác đồ tập luyện của bác sĩ.",
    ),
    (
        "khong_the_khong", "trung_binh",
        "Khi đánh giá hiệu quả của một dự án công nghệ mới, hội đồng thẩm định chắc chắn phải xem xét chi phí vận hành thực tế.",
        "Khi đánh giá hiệu quả của một dự án công nghệ mới, hội đồng thẩm định không thể không xem xét chi phí vận hành thực tế.",
        "Khi đánh giá hiệu quả của một dự án công nghệ mới, hội đồng thẩm định không xem xét chi phí vận hành thực tế.",
    ),
    (
        "khong_the_khong", "trung_binh",
        "Để bảo vệ nguồn nước ngầm tại khu công nghiệp, các nhà máy bắt buộc phải đầu tư trạm xử lý nước thải đạt chuẩn.",
        "Để bảo vệ nguồn nước ngầm tại khu công nghiệp, các nhà máy không thể không đầu tư trạm xử lý nước thải đạt chuẩn.",
        "Để bảo vệ nguồn nước ngầm tại khu công nghiệp, các nhà máy không phải đầu tư trạm xử lý nước thải đạt chuẩn.",
    ),
    (
        "khong_the_khong", "trung_binh",
        "Trước khi ký hợp đồng thuê mặt bằng dài hạn, chủ cửa hàng chắc chắn phải đọc kỹ các điều khoản về tăng giá hằng năm.",
        "Trước khi ký hợp đồng thuê mặt bằng dài hạn, chủ cửa hàng không thể không đọc kỹ các điều khoản về tăng giá hằng năm.",
        "Trước khi ký hợp đồng thuê mặt bằng dài hạn, chủ cửa hàng không cần đọc kỹ các điều khoản về tăng giá hằng năm.",
    ),
    (
        "khong_the_khong", "trung_binh",
        "Khi nhìn thấy những nỗ lực bền bỉ của các tình nguyện viên vùng cao, ai cũng phải xúc động và trân trọng.",
        "Khi nhìn thấy những nỗ lực bền bỉ của các tình nguyện viên vùng cao, người xem không thể nào không xúc động và trân trọng.",
        "Khi nhìn thấy những nỗ lực bền bỉ của các tình nguyện viên vùng cao, người xem không hề xúc động hay trân trọng.",
    ),
    # --- Dài (10) ---
    (
        "khong_the_khong", "dai",
        "Trong bối cảnh giá năng lượng toàn cầu biến động mạnh suốt hai năm qua, các doanh nghiệp vận tải đường bộ bắt buộc phải tối ưu hóa lộ trình giao hàng nhằm cắt giảm chi phí nhiên liệu.",
        "Trong bối cảnh giá năng lượng toàn cầu biến động mạnh suốt hai năm qua, các doanh nghiệp vận tải đường bộ không thể không tối ưu hóa lộ trình giao hàng nhằm cắt giảm chi phí nhiên liệu.",
        "Trong bối cảnh giá năng lượng toàn cầu biến động mạnh suốt hai năm qua, các doanh nghiệp vận tải đường bộ không cần tối ưu hóa lộ trình giao hàng để giảm chi phí nhiên liệu.",
    ),
    (
        "khong_the_khong", "dai",
        "Để nâng cao chất lượng khám chữa bệnh ở tuyến y tế cơ sở vùng sâu vùng xa, ngành y tế chắc chắn phải kết hợp đào tạo tại chỗ với chính sách đãi ngộ thỏa đáng cho bác sĩ trẻ.",
        "Để nâng cao chất lượng khám chữa bệnh ở tuyến y tế cơ sở vùng sâu vùng xa, ngành y tế không thể không kết hợp đào tạo tại chỗ với chính sách đãi ngộ thỏa đáng cho bác sĩ trẻ.",
        "Để nâng cao chất lượng khám chữa bệnh ở tuyến y tế cơ sở vùng sâu vùng xa, ngành y tế không cần kết hợp đào tạo tại chỗ hay chính sách đãi ngộ cho bác sĩ trẻ.",
    ),
    (
        "khong_the_khong", "dai",
        "Khi triển khai chuyển đổi số đồng bộ trong các cơ quan hành chính địa phương, đội ngũ phụ trách bắt buộc phải tổ chức tập huấn thực hành cho cán bộ tiếp nhận hồ sơ trực tiếp.",
        "Khi triển khai chuyển đổi số đồng bộ trong các cơ quan hành chính địa phương, đội ngũ phụ trách không thể không tổ chức tập huấn thực hành cho cán bộ tiếp nhận hồ sơ trực tiếp.",
        "Khi triển khai chuyển đổi số đồng bộ trong các cơ quan hành chính địa phương, đội ngũ phụ trách không cần tổ chức tập huấn thực hành cho cán bộ tiếp nhận hồ sơ.",
    ),
    (
        "khong_the_khong", "dai",
        "Nếu muốn nông sản Việt Nam đứng vững tại các chuỗi siêu thị châu Âu vốn có tiêu chuẩn nghiêm ngặt, hợp tác xã buộc phải ghi chép đầy đủ nhật ký canh tác và truy xuất nguồn gốc từng lô hàng.",
        "Nếu muốn nông sản Việt Nam đứng vững tại các chuỗi siêu thị châu Âu vốn có tiêu chuẩn nghiêm ngặt, hợp tác xã không thể không ghi chép đầy đủ nhật ký canh tác và truy xuất nguồn gốc từng lô hàng.",
        "Nếu muốn nông sản Việt Nam đứng vững tại các chuỗi siêu thị châu Âu vốn có tiêu chuẩn nghiêm ngặt, hợp tác xã không cần ghi chép nhật ký canh tác hay truy xuất nguồn gốc lô hàng.",
    ),
    (
        "khong_the_khong", "dai",
        "Trước thực trạng rác thải nhựa gia tăng nhanh chóng tại các bãi biển du lịch nổi tiếng, chính quyền địa phương chắc chắn phải áp dụng quy định hạn chế đồ nhựa dùng một lần ngay trong mùa cao điểm.",
        "Trước thực trạng rác thải nhựa gia tăng nhanh chóng tại các bãi biển du lịch nổi tiếng, chính quyền địa phương không thể nào không áp dụng quy định hạn chế đồ nhựa dùng một lần ngay trong mùa cao điểm.",
        "Trước thực trạng rác thải nhựa gia tăng nhanh chóng tại các bãi biển du lịch nổi tiếng, chính quyền địa phương không áp dụng quy định hạn chế đồ nhựa dùng một lần trong mùa cao điểm.",
    ),
    (
        "khong_the_khong", "dai",
        "Khi thiết kế một mô hình học máy phục vụ chẩn đoán hình ảnh y khoa, nhóm kỹ sư bắt buộc phải kiểm tra kỹ sự chênh lệch phân bố dữ liệu giữa các bệnh viện khác nhau trước khi đưa vào sử dụng.",
        "Khi thiết kế một mô hình học máy phục vụ chẩn đoán hình ảnh y khoa, nhóm kỹ sư không thể không kiểm tra kỹ sự chênh lệch phân bố dữ liệu giữa các bệnh viện khác nhau trước khi đưa vào sử dụng.",
        "Khi thiết kế một mô hình học máy phục vụ chẩn đoán hình ảnh y khoa, nhóm kỹ sư không cần kiểm tra sự chênh lệch phân bố dữ liệu giữa các bệnh viện khác nhau trước khi sử dụng.",
    ),
    (
        "khong_the_khong", "dai",
        "Sau khi chứng kiến tốc độ đô thị hóa dày đặc làm thu hẹp nhanh các khoảng không gian xanh nội đô, các nhà quy hoạch thành phố buộc phải dành quỹ đất riêng cho công viên và hồ điều hòa.",
        "Sau khi chứng kiến tốc độ đô thị hóa dày đặc làm thu hẹp nhanh các khoảng không gian xanh nội đô, các nhà quy hoạch thành phố không thể không dành quỹ đất riêng cho công viên và hồ điều hòa.",
        "Sau khi chứng kiến tốc độ đô thị hóa dày đặc làm thu hẹp nhanh các khoảng không gian xanh nội đô, các nhà quy hoạch thành phố không dành quỹ đất riêng cho công viên và hồ điều hòa.",
    ),
    (
        "khong_the_khong", "dai",
        "Để giữ chân người dùng trung thành giữa cuộc cạnh tranh gay gắt của các nền tảng thương mại điện tử, doanh nghiệp chắc chắn phải cải thiện tốc độ giao hàng và quy trình đổi trả minh bạch.",
        "Để giữ chân người dùng trung thành giữa cuộc cạnh tranh gay gắt của các nền tảng thương mại điện tử, doanh nghiệp không thể không cải thiện tốc độ giao hàng và quy trình đổi trả minh bạch.",
        "Để giữ chân người dùng trung thành giữa cuộc cạnh tranh gay gắt của các nền tảng thương mại điện tử, doanh nghiệp không cần cải thiện tốc độ giao hàng hay quy trình đổi trả.",
    ),
    (
        "khong_the_khong", "dai",
        "Khi nghiên cứu lịch sử phát triển của văn học trung đại Việt Nam, người học bắt buộc phải tìm hiểu bối cảnh xã hội phong kiến và ảnh hưởng sâu sắc của hệ tư tưởng đương thời.",
        "Khi nghiên cứu lịch sử phát triển của văn học trung đại Việt Nam, người học không thể không tìm hiểu bối cảnh xã hội phong kiến và ảnh hưởng sâu sắc của hệ tư tưởng đương thời.",
        "Khi nghiên cứu lịch sử phát triển của văn học trung đại Việt Nam, người học không cần tìm hiểu bối cảnh xã hội phong kiến hay ảnh hưởng của hệ tư tưởng đương thời.",
    ),
    (
        "khong_the_khong", "dai",
        "Với mục tiêu giảm tỷ lệ nợ xấu trong quý cuối năm mà vẫn hỗ trợ khách hàng sản xuất, ngân hàng thương mại chắc chắn phải thẩm định chặt chẽ dòng tiền thực tế của từng hồ sơ vay vốn.",
        "Với mục tiêu giảm tỷ lệ nợ xấu trong quý cuối năm mà vẫn hỗ trợ khách hàng sản xuất, ngân hàng thương mại không thể nào không thẩm định chặt chẽ dòng tiền thực tế của từng hồ sơ vay vốn.",
        "Với mục tiêu giảm tỷ lệ nợ xấu trong quý cuối năm mà vẫn hỗ trợ khách hàng sản xuất, ngân hàng thương mại không cần thẩm định dòng tiền thực tế của từng hồ sơ vay vốn.",
    ),

    # =========================================================================
    # NHÓM 2: khong_phai_khong (30 ngữ cảnh: 10 ngắn, 10 trung bình, 10 dài)
    # =========================================================================
    # --- Ngắn (10) ---
    (
        "khong_phai_khong", "ngan",
        "Đề xuất cải tiến quy trình này thực ra cũng có nhiều điểm hợp lý.",
        "Đề xuất cải tiến quy trình này không phải là không có điểm hợp lý.",
        "Đề xuất cải tiến quy trình này hoàn toàn không có điểm nào hợp lý.",
    ),
    (
        "khong_phai_khong", "ngan",
        "Anh ấy thực sự có kinh nghiệm quản lý dự án phần mềm quy mô lớn.",
        "Anh ấy không phải không có kinh nghiệm quản lý dự án phần mềm quy mô lớn.",
        "Anh ấy hoàn toàn không có kinh nghiệm quản lý dự án phần mềm quy mô lớn.",
    ),
    (
        "khong_phai_khong", "ngan",
        "Phương án làm việc từ xa vẫn mang lại những lợi ích rõ rệt cho nhân viên.",
        "Phương án làm việc từ xa không phải không mang lại lợi ích rõ rệt cho nhân viên.",
        "Phương án làm việc từ xa không mang lại lợi ích nào cho nhân viên.",
    ),
    (
        "khong_phai_khong", "ngan",
        "Bộ phim tài liệu tối qua nhìn chung cũng khá cuốn hút người xem.",
        "Bộ phim tài liệu tối qua không phải là không cuốn hút người xem.",
        "Bộ phim tài liệu tối qua hoàn toàn không cuốn hút người xem.",
    ),
    (
        "khong_phai_khong", "ngan",
        "Cơ hội đảo ngược tình thế trong hiệp hai vẫn còn nguyên với đội chủ nhà.",
        "Cơ hội đảo ngược tình thế trong hiệp hai không phải là không còn với đội chủ nhà.",
        "Đội chủ nhà không còn cơ hội nào để đảo ngược tình thế trong hiệp hai.",
    ),
    (
        "khong_phai_khong", "ngan",
        "Việc đầu tư vào năng lượng mặt trời có tiềm năng sinh lời về dài hạn.",
        "Việc đầu tư vào năng lượng mặt trời không phải không có tiềm năng sinh lời dài hạn.",
        "Việc đầu tư vào năng lượng mặt trời không có tiềm năng sinh lời về dài hạn.",
    ),
    (
        "khong_phai_khong", "ngan",
        "Cô giáo có nhận ra sự tiến bộ rõ rệt của nhóm học sinh tuần này.",
        "Cô giáo không phải không nhận ra sự tiến bộ rõ rệt của nhóm học sinh tuần này.",
        "Cô giáo không nhận ra sự tiến bộ nào của nhóm học sinh tuần này.",
    ),
    (
        "khong_phai_khong", "ngan",
        "Kế hoạch mở thêm chi nhánh mới vẫn tồn tại một số rủi ro tài chính.",
        "Kế hoạch mở thêm chi nhánh mới không phải không tồn tại rủi ro tài chính.",
        "Kế hoạch mở thêm chi nhánh mới hoàn toàn không có rủi ro tài chính nào.",
    ),
    (
        "khong_phai_khong", "ngan",
        "Các chuyên gia thực ra đã lường trước khả năng thị trường điều chỉnh nhẹ.",
        "Các chuyên gia không phải không lường trước khả năng thị trường điều chỉnh nhẹ.",
        "Các chuyên gia hoàn toàn không lường trước khả năng thị trường điều chỉnh nhẹ.",
    ),
    (
        "khong_phai_khong", "ngan",
        "Món ăn tại quán nhỏ ven đường này thực sự khá hợp khẩu vị thực khách.",
        "Món ăn tại quán nhỏ ven đường này chẳng phải không hợp khẩu vị thực khách.",
        "Món ăn tại quán nhỏ ven đường này hoàn toàn không hợp khẩu vị thực khách.",
    ),
    # --- Trung bình (10) ---
    (
        "khong_phai_khong", "trung_binh",
        "Dù chi phí triển khai ban đầu tương đối cao, giải pháp tự động hóa dây chuyền vẫn đem lại hiệu quả kinh tế rõ ràng.",
        "Dù chi phí triển khai ban đầu tương đối cao, giải pháp tự động hóa dây chuyền không phải là không đem lại hiệu quả kinh tế.",
        "Dù chi phí triển khai ban đầu tương đối cao, giải pháp tự động hóa dây chuyền hoàn toàn không đem lại hiệu quả kinh tế.",
    ),
    (
        "khong_phai_khong", "trung_binh",
        "Ban tổ chức lễ hội thực ra có lắng nghe ý kiến góp ý của người dân địa phương về vấn đề phân luồng giao thông.",
        "Ban tổ chức lễ hội không phải không lắng nghe ý kiến góp ý của người dân địa phương về vấn đề phân luồng giao thông.",
        "Ban tổ chức lễ hội hoàn toàn không lắng nghe ý kiến góp ý của người dân địa phương về phân luồng giao thông.",
    ),
    (
        "khong_phai_khong", "trung_binh",
        "Những nhận định thận trọng của nhóm phân tích tài chính về xu hướng lãi suất cuối năm thực sự có cơ sở vững chắc.",
        "Những nhận định thận trọng của nhóm phân tích tài chính về xu hướng lãi suất cuối năm không phải là không có cơ sở.",
        "Những nhận định thận trọng của nhóm phân tích tài chính về xu hướng lãi suất cuối năm hoàn toàn không có cơ sở.",
    ),
    (
        "khong_phai_khong", "trung_binh",
        "Học trực tuyến qua nền tảng số vẫn có những ưu điểm đáng kể đối với sinh viên ở xa trung tâm thành phố.",
        "Học trực tuyến qua nền tảng số không phải không có những ưu điểm đáng kể đối với sinh viên ở xa trung tâm thành phố.",
        "Học trực tuyến qua nền tảng số không có ưu điểm nào đối với sinh viên ở xa trung tâm thành phố.",
    ),
    (
        "khong_phai_khong", "trung_binh",
        "Các cầu thủ trẻ lần đầu lên tuyển quốc gia thực ra vẫn có bản lĩnh thi đấu tốt dưới áp lực khán giả đông đảo.",
        "Các cầu thủ trẻ lần đầu lên tuyển quốc gia không phải là không có bản lĩnh thi đấu dưới áp lực khán giả đông đảo.",
        "Các cầu thủ trẻ lần đầu lên tuyển quốc gia hoàn toàn không có bản lĩnh thi đấu dưới áp lực khán giả.",
    ),
    (
        "khong_phai_khong", "trung_binh",
        "Việc thay đổi giao diện ứng dụng ngân hàng lần này thực sự có gây ra đôi chút bỡ ngỡ cho người dùng lớn tuổi.",
        "Việc thay đổi giao diện ứng dụng ngân hàng lần này không phải không gây ra đôi chút bỡ ngỡ cho người dùng lớn tuổi.",
        "Việc thay đổi giao diện ứng dụng ngân hàng lần này hoàn toàn không gây ra chút bỡ ngỡ nào cho người dùng lớn tuổi.",
    ),
    (
        "khong_phai_khong", "trung_binh",
        "Thư viện trường đại học hiện nay có đủ tài liệu tham khảo chuyên ngành cho sinh viên làm khóa luận tốt nghiệp.",
        "Thư viện trường đại học hiện nay chẳng phải không có đủ tài liệu tham khảo chuyên ngành cho sinh viên làm khóa luận.",
        "Thư viện trường đại học hiện nay không có đủ tài liệu tham khảo chuyên ngành cho sinh viên làm khóa luận.",
    ),
    (
        "khong_phai_khong", "trung_binh",
        "Ý tưởng kết hợp du lịch sinh thái với trải nghiệm làng nghề truyền thống thực sự có sức hút lớn với khách quốc tế.",
        "Ý tưởng kết hợp du lịch sinh thái với trải nghiệm làng nghề truyền thống không phải là không có sức hút với khách quốc tế.",
        "Ý tưởng kết hợp du lịch sinh thái với trải nghiệm làng nghề truyền thống hoàn toàn không có sức hút với khách quốc tế.",
    ),
    (
        "khong_phai_khong", "trung_binh",
        "Người tiêu dùng trong nước hiện tại đã bắt đầu quan tâm nhiều hơn tới nhãn chứng nhận sản phẩm thân thiện môi trường.",
        "Người tiêu dùng trong nước hiện tại không phải không quan tâm tới nhãn chứng nhận sản phẩm thân thiện môi trường.",
        "Người tiêu dùng trong nước hiện tại hoàn toàn không quan tâm tới nhãn chứng nhận sản phẩm thân thiện môi trường.",
    ),
    (
        "khong_phai_khong", "trung_binh",
        "Bản báo cáo đánh giá tác động môi trường do đơn vị tư vấn soạn thảo vẫn còn một vài điểm cần bổ sung thêm.",
        "Bản báo cáo đánh giá tác động môi trường do đơn vị tư vấn soạn thảo không phải không còn điểm cần bổ sung thêm.",
        "Bản báo cáo đánh giá tác động môi trường do đơn vị tư vấn soạn thảo không còn điểm nào cần bổ sung.",
    ),
    # --- Dài (10) ---
    (
        "khong_phai_khong", "dai",
        "Mặc dù gặp nhiều khó khăn do thiếu hụt linh kiện bán dẫn trong nửa đầu năm, các nhà máy lắp ráp thiết bị điện tử trong khu công nghiệp vẫn đạt được mức tăng trưởng doanh thu khả quan.",
        "Mặc dù gặp nhiều khó khăn do thiếu hụt linh kiện bán dẫn trong nửa đầu năm, các nhà máy lắp ráp thiết bị điện tử trong khu công nghiệp không phải là không đạt được mức tăng trưởng doanh thu khả quan.",
        "Mặc dù gặp nhiều khó khăn do thiếu hụt linh kiện bán dẫn trong nửa đầu năm, các nhà máy lắp ráp thiết bị điện tử trong khu công nghiệp hoàn toàn không đạt được mức tăng trưởng doanh thu nào.",
    ),
    (
        "khong_phai_khong", "dai",
        "Những phản ánh của phụ huynh về tình trạng quá tải bài tập về nhà ở bậc tiểu học thực sự có lý do chính đáng và cần được ban giám hiệu nhà trường xem xét nghiêm túc.",
        "Những phản ánh của phụ huynh về tình trạng quá tải bài tập về nhà ở bậc tiểu học không phải là không có lý do chính đáng để ban giám hiệu nhà trường xem xét nghiêm túc.",
        "Những phản ánh của phụ huynh về tình trạng quá tải bài tập về nhà ở bậc tiểu học hoàn toàn không có lý do chính đáng nào để nhà trường xem xét.",
    ),
    (
        "khong_phai_khong", "dai",
        "Chính sách miễn giảm lệ phí trước bạ cho xe điện sản xuất trong nước đã thực sự tạo ra động lực khuyến khích người dân chuyển đổi phương tiện di chuyển xanh hơn.",
        "Chính sách miễn giảm lệ phí trước bạ cho xe điện sản xuất trong nước không phải không tạo ra động lực khuyến khích người dân chuyển đổi phương tiện di chuyển xanh hơn.",
        "Chính sách miễn giảm lệ phí trước bạ cho xe điện sản xuất trong nước hoàn toàn không tạo ra động lực nào để người dân chuyển đổi sang phương tiện xanh.",
    ),
    (
        "khong_phai_khong", "dai",
        "Khi bước vào mùa tuyển dụng sinh viên mới ra trường, nhiều công ty công nghệ vẫn sẵn sàng tạo cơ hội cho ứng viên chưa có nhiều kinh nghiệm nếu họ thể hiện tư duy giải quyết vấn đề tốt.",
        "Khi bước vào mùa tuyển dụng sinh viên mới ra trường, nhiều công ty công nghệ không phải không sẵn sàng tạo cơ hội cho ứng viên ít kinh nghiệm nếu họ có tư duy giải quyết vấn đề tốt.",
        "Khi bước vào mùa tuyển dụng sinh viên mới ra trường, các công ty công nghệ hoàn toàn không tạo cơ hội cho ứng viên chưa có nhiều kinh nghiệm.",
    ),
    (
        "khong_phai_khong", "dai",
        "Việc áp dụng hệ thống camera giám sát phạt nguội tại các nút giao thông trọng điểm ở thành phố lớn thực sự đã góp phần nâng cao ý thức chấp hành tín hiệu đèn của người đi đường.",
        "Việc áp dụng hệ thống camera giám sát phạt nguội tại các nút giao thông trọng điểm ở thành phố lớn không phải là không góp phần nâng cao ý thức chấp hành tín hiệu đèn của người đi đường.",
        "Việc áp dụng hệ thống camera giám sát phạt nguội tại các nút giao thông trọng điểm ở thành phố lớn hoàn toàn không góp phần nâng cao ý thức chấp hành tín hiệu đèn.",
    ),
    (
        "khong_phai_khong", "dai",
        "Các nhà nghiên cứu lịch sử địa phương thực sự có lý khi đề nghị bảo tồn nguyên trạng khu nhà cổ ven sông thay vì tháo dỡ để xây dựng trung tâm thương mại hiện đại.",
        "Các nhà nghiên cứu lịch sử địa phương chẳng phải không có lý khi đề nghị bảo tồn nguyên trạng khu nhà cổ ven sông thay vì tháo dỡ để xây dựng trung tâm thương mại hiện đại.",
        "Các nhà nghiên cứu lịch sử địa phương hoàn toàn không có lý khi đề nghị bảo tồn nguyên trạng khu nhà cổ ven sông thay vì xây trung tâm thương mại.",
    ),
    (
        "khong_phai_khong", "dai",
        "Trong đợt diễn tập phòng cháy chữa cháy liên ngành cuối tuần vừa qua, lực lượng tại chỗ của khu dân cư đã thể hiện khả năng phối hợp xử lý tình huống khá linh hoạt và kịp thời.",
        "Trong đợt diễn tập phòng cháy chữa cháy liên ngành cuối tuần vừa qua, lực lượng tại chỗ của khu dân cư không phải không thể hiện được khả năng phối hợp xử lý tình huống linh hoạt.",
        "Trong đợt diễn tập phòng cháy chữa cháy liên ngành cuối tuần vừa qua, lực lượng tại chỗ của khu dân cư hoàn toàn không thể hiện được khả năng phối hợp xử lý tình huống.",
    ),
    (
        "khong_phai_khong", "dai",
        "Dù gặp bất lợi về thời tiết nắng nóng kéo dài tại các tỉnh miền Trung, vụ thu hoạch cà phê năm nay vẫn có những vùng trồng đạt năng suất và chất lượng hạt vượt dự kiến.",
        "Dù gặp bất lợi về thời tiết nắng nóng kéo dài tại các tỉnh miền Trung, vụ thu hoạch cà phê năm nay không phải là không có những vùng trồng đạt năng suất và chất lượng hạt vượt dự kiến.",
        "Dù gặp bất lợi về thời tiết nắng nóng kéo dài tại các tỉnh miền Trung, vụ thu hoạch cà phê năm nay hoàn toàn không có vùng trồng nào đạt năng suất vượt dự kiến.",
    ),
    (
        "khong_phai_khong", "dai",
        "Mô hình bệnh án điện tử liên thông giữa các bệnh viện tuyến thành phố có khả năng rút ngắn đáng kể thời gian chờ đợi làm thủ tục và tránh lặp lại các xét nghiệm không cần thiết.",
        "Mô hình bệnh án điện tử liên thông giữa các bệnh viện tuyến thành phố không phải không có khả năng rút ngắn thời gian chờ thủ tục và tránh lặp lại các xét nghiệm không cần thiết.",
        "Mô hình bệnh án điện tử liên thông giữa các bệnh viện tuyến thành phố hoàn toàn không có khả năng rút ngắn thời gian chờ thủ tục hay tránh lặp lại xét nghiệm.",
    ),
    (
        "khong_phai_khong", "dai",
        "Những góp ý thẳng thắn của hội đồng phản biện về cách thiết kế bảng hỏi khảo sát xã hội học thực sự giúp nhóm tác giả phát hiện ra nhiều câu hỏi dễ gây hiểu nhầm cho người trả lời.",
        "Những góp ý thẳng thắn của hội đồng phản biện về cách thiết kế bảng hỏi khảo sát xã hội học không phải là không giúp nhóm tác giả phát hiện ra các câu hỏi dễ gây hiểu nhầm.",
        "Những góp ý thẳng thắn của hội đồng phản biện về cách thiết kế bảng hỏi khảo sát xã hội học hoàn toàn không giúp nhóm tác giả phát hiện câu hỏi nào gây hiểu nhầm.",
    ),

    # =========================================================================
    # NHÓM 3: khong_ai_khong (30 ngữ cảnh: 10 ngắn, 10 trung bình, 10 dài)
    # =========================================================================
    # --- Ngắn (10) ---
    (
        "khong_ai_khong", "ngan",
        "Tất cả mọi người trong lớp đều biết tin đội tuyển vừa giành giải nhất.",
        "Không ai trong lớp không biết tin đội tuyển vừa giành giải nhất.",
        "Không ai trong lớp biết tin đội tuyển vừa giành giải nhất.",
    ),
    (
        "khong_ai_khong", "ngan",
        "Mọi thành viên trong nhóm dự án đều đồng tình với phương án phân công này.",
        "Không thành viên nào trong nhóm dự án không đồng tình với phương án phân công này.",
        "Không thành viên nào trong nhóm dự án đồng tình với phương án phân công này.",
    ),
    (
        "khong_ai_khong", "ngan",
        "Tất cả khán giả có mặt tại sân vận động đều reo hò trước bàn thắng đẹp mắt.",
        "Không khán giả nào có mặt tại sân vận động không reo hò trước bàn thắng đẹp mắt.",
        "Không khán giả nào có mặt tại sân vận động reo hò trước bàn thắng đẹp mắt.",
    ),
    (
        "khong_ai_khong", "ngan",
        "Mọi cư dân trong khu phố đều ủng hộ chiến dịch trồng thêm cây xanh cuối tuần.",
        "Chẳng ai trong khu phố không ủng hộ chiến dịch trồng thêm cây xanh cuối tuần.",
        "Chẳng ai trong khu phố ủng hộ chiến dịch trồng thêm cây xanh cuối tuần.",
    ),
    (
        "khong_ai_khong", "ngan",
        "Tất cả bác sĩ trong khoa cấp cứu đều làm việc hết sức khẩn trương đêm qua.",
        "Không bác sĩ nào trong khoa cấp cứu không làm việc hết sức khẩn trương đêm qua.",
        "Không bác sĩ nào trong khoa cấp cứu làm việc khẩn trương đêm qua.",
    ),
    (
        "khong_ai_khong", "ngan",
        "Mọi thực khách từng ghé quán phở này đều khen nước dùng đậm đà.",
        "Không ai từng ghé quán phở này mà không khen nước dùng đậm đà.",
        "Không ai từng ghé quán phở này khen nước dùng đậm đà.",
    ),
    (
        "khong_ai_khong", "ngan",
        "Tất cả sinh viên năm cuối đều lo lắng chuẩn bị cho buổi bảo vệ đồ án.",
        "Không sinh viên năm cuối nào không lo lắng chuẩn bị cho buổi bảo vệ đồ án.",
        "Không sinh viên năm cuối nào lo lắng chuẩn bị cho buổi bảo vệ đồ án.",
    ),
    (
        "khong_ai_khong", "ngan",
        "Mọi nhân viên trong phòng kỹ thuật đều nắm rõ quy trình sao lưu dữ liệu.",
        "Không ai trong phòng kỹ thuật không nắm rõ quy trình sao lưu dữ liệu.",
        "Không ai trong phòng kỹ thuật nắm rõ quy trình sao lưu dữ liệu.",
    ),
    (
        "khong_ai_khong", "ngan",
        "Tất cả hành khách trên chuyến tàu đều hài lòng với thái độ phục vụ chu đáo.",
        "Không hành khách nào trên chuyến tàu không hài lòng với thái độ phục vụ chu đáo.",
        "Không hành khách nào trên chuyến tàu hài lòng với thái độ phục vụ.",
    ),
    (
        "khong_ai_khong", "ngan",
        "Mọi người trong gia đình tôi đều thích không khí ấm cúng của bữa cơm tối.",
        "Không ai trong gia đình tôi không thích không khí ấm cúng của bữa cơm tối.",
        "Không ai trong gia đình tôi thích không khí của bữa cơm tối.",
    ),
    # --- Trung bình (10) ---
    (
        "khong_ai_khong", "trung_binh",
        "Tất cả đại biểu tham dự hội nghị khoa học quốc tế lần này đều đánh giá cao chất lượng các bài báo trình bày.",
        "Không đại biểu nào tham dự hội nghị khoa học quốc tế lần này mà không đánh giá cao chất lượng các bài báo trình bày.",
        "Không đại biểu nào tham dự hội nghị khoa học quốc tế lần này đánh giá cao chất lượng các bài báo trình bày.",
    ),
    (
        "khong_ai_khong", "trung_binh",
        "Mọi người dân sống quanh khu vực bến xe cũ đều mong muốn tuyến đường trước cổng sớm được mở rộng thông thoáng.",
        "Chẳng ai sống quanh khu vực bến xe cũ mà không mong muốn tuyến đường trước cổng sớm được mở rộng thông thoáng.",
        "Chẳng ai sống quanh khu vực bến xe cũ mong muốn tuyến đường trước cổng được mở rộng.",
    ),
    (
        "khong_ai_khong", "trung_binh",
        "Tất cả học viên hoàn thành khóa đào tạo ngắn hạn về phân tích dữ liệu đều được cấp chứng chỉ xác nhận năng lực.",
        "Không học viên nào hoàn thành khóa đào tạo ngắn hạn về phân tích dữ liệu mà không được cấp chứng chỉ xác nhận năng lực.",
        "Không học viên nào hoàn thành khóa đào tạo ngắn hạn về phân tích dữ liệu được cấp chứng chỉ xác nhận.",
    ),
    (
        "khong_ai_khong", "trung_binh",
        "Mọi du khách từng một lần đặt chân đến vịnh Hạ Long đều ấn tượng sâu sắc với vẻ đẹp kỳ vĩ của những dãy núi đá vôi.",
        "Không một du khách nào từng đặt chân đến vịnh Hạ Long mà không ấn tượng sâu sắc với vẻ đẹp kỳ vĩ của những dãy núi đá vôi.",
        "Không một du khách nào từng đặt chân đến vịnh Hạ Long ấn tượng với vẻ đẹp của những dãy núi đá vôi.",
    ),
    (
        "khong_ai_khong", "trung_binh",
        "Tất cả phụ huynh trong buổi họp đầu năm đều đồng ý rằng nhà trường cần tăng thêm thời lượng hoạt động thể chất.",
        "Không phụ huynh nào trong buổi họp đầu năm không đồng ý rằng nhà trường cần tăng thêm thời lượng hoạt động thể chất.",
        "Không phụ huynh nào trong buổi họp đầu năm đồng ý rằng nhà trường cần tăng thời lượng hoạt động thể chất.",
    ),
    (
        "khong_ai_khong", "trung_binh",
        "Mọi kỹ sư bảo trì trực ca tại nhà máy điện gió đều phải kiểm tra thiết bị bảo hộ cá nhân trước khi leo trụ tuabin.",
        "Không kỹ sư bảo trì nào trực ca tại nhà máy điện gió mà không kiểm tra thiết bị bảo hộ cá nhân trước khi leo trụ tuabin.",
        "Không kỹ sư bảo trì nào trực ca tại nhà máy điện gió kiểm tra thiết bị bảo hộ cá nhân trước khi leo trụ tuabin.",
    ),
    (
        "khong_ai_khong", "trung_binh",
        "Tất cả nhà đầu tư theo dõi thị trường chứng khoán tuần qua đều nhận thấy sự phục hồi mạnh của nhóm cổ phiếu ngân hàng.",
        "Không ai theo dõi thị trường chứng khoán tuần qua mà không nhận thấy sự phục hồi mạnh của nhóm cổ phiếu ngân hàng.",
        "Không ai theo dõi thị trường chứng khoán tuần qua nhận thấy sự phục hồi của nhóm cổ phiếu ngân hàng.",
    ),
    (
        "khong_ai_khong", "trung_binh",
        "Mọi bạn đọc khi gấp lại cuốn tiểu thuyết lịch sử ấy đều cảm nhận được nỗi day dứt sâu sắc về thân phận con người.",
        "Không người đọc nào khi gấp lại cuốn tiểu thuyết lịch sử ấy mà không cảm nhận được nỗi day dứt sâu sắc về thân phận con người.",
        "Không người đọc nào khi gấp lại cuốn tiểu thuyết lịch sử ấy cảm nhận được nỗi day dứt về thân phận con người.",
    ),
    (
        "khong_ai_khong", "trung_binh",
        "Tất cả tiểu thương kinh doanh tại khu chợ đầu mối đều chấp hành nghiêm quy định phân loại rác hữu cơ cuối buổi sáng.",
        "Không tiểu thương nào kinh doanh tại khu chợ đầu mối không chấp hành nghiêm quy định phân loại rác hữu cơ cuối buổi sáng.",
        "Không tiểu thương nào kinh doanh tại khu chợ đầu mối chấp hành quy định phân loại rác hữu cơ cuối buổi sáng.",
    ),
    (
        "khong_ai_khong", "trung_binh",
        "Mọi thí sinh tham gia vòng chung kết cuộc thi lập trình đều thể hiện sự tự tin khi trả lời câu hỏi từ ban giám khảo.",
        "Chẳng thí sinh nào tham gia vòng chung kết cuộc thi lập trình mà không thể hiện sự tự tin khi trả lời câu hỏi giám khảo.",
        "Chẳng thí sinh nào tham gia vòng chung kết cuộc thi lập trình thể hiện sự tự tin khi trả lời câu hỏi giám khảo.",
    ),
    # --- Dài (10) ---
    (
        "khong_ai_khong", "dai",
        "Trong buổi lễ vinh danh các thầy cô giáo có nhiều năm công tác ở miền núi, tất cả khách mời có mặt tại hội trường đều bày tỏ sự kính phục trước những câu chuyện vượt khó đầy cảm động.",
        "Trong buổi lễ vinh danh các thầy cô giáo có nhiều năm công tác ở miền núi, không một khách mời nào có mặt tại hội trường mà không bày tỏ sự kính phục trước những câu chuyện vượt khó đầy cảm động.",
        "Trong buổi lễ vinh danh các thầy cô giáo có nhiều năm công tác ở miền núi, không một khách mời nào có mặt tại hội trường bày tỏ sự kính phục trước những câu chuyện vượt khó ấy.",
    ),
    (
        "khong_ai_khong", "dai",
        "Sau khi hệ thống đường sắt đô thị mới chính thức đi vào vận hành ổn định, mọi người dân thường xuyên di chuyển vào khu vực trung tâm giờ cao điểm đều công nhận thời gian đi lại đã giảm rõ rệt.",
        "Sau khi hệ thống đường sắt đô thị mới chính thức đi vào vận hành ổn định, không ai thường xuyên di chuyển vào khu vực trung tâm giờ cao điểm mà không công nhận thời gian đi lại đã giảm rõ rệt.",
        "Sau khi hệ thống đường sắt đô thị mới chính thức đi vào vận hành ổn định, không ai thường xuyên di chuyển vào khu vực trung tâm giờ cao điểm công nhận thời gian đi lại đã giảm.",
    ),
    (
        "khong_ai_khong", "dai",
        "Khi chứng kiến tốc độ xử lý hồ sơ hành chính trực tuyến nhanh gọn trong đợt cải cách vừa qua, tất cả chủ doanh nghiệp nhỏ tại địa phương đều ghi nhận sự thay đổi tích cực từ chính quyền.",
        "Khi chứng kiến tốc độ xử lý hồ sơ hành chính trực tuyến nhanh gọn trong đợt cải cách vừa qua, không một chủ doanh nghiệp nhỏ nào tại địa phương không ghi nhận sự thay đổi tích cực từ chính quyền.",
        "Khi chứng kiến tốc độ xử lý hồ sơ hành chính trực tuyến trong đợt cải cách vừa qua, không một chủ doanh nghiệp nhỏ nào tại địa phương ghi nhận sự thay đổi tích cực từ chính quyền.",
    ),
    (
        "khong_ai_khong", "dai",
        "Trong suốt thời gian diễn ra triển lãm ảnh tư liệu về di sản kiến trúc cổ, mọi khách tham quan ghé qua phòng trưng bày đều dừng lại khá lâu trước bộ ảnh chụp phố cổ đầu thế kỷ trước.",
        "Trong suốt thời gian diễn ra triển lãm ảnh tư liệu về di sản kiến trúc cổ, không một khách tham quan nào ghé qua phòng trưng bày mà không dừng lại khá lâu trước bộ ảnh chụp phố cổ đầu thế kỷ trước.",
        "Trong suốt thời gian diễn ra triển lãm ảnh tư liệu về di sản kiến trúc cổ, không một khách tham quan nào ghé qua phòng trưng bày dừng lại trước bộ ảnh chụp phố cổ đầu thế kỷ trước.",
    ),
    (
        "khong_ai_khong", "dai",
        "Đối với một nhóm phát triển phần mềm đang chuẩn bị phát hành phiên bản lớn cho hàng triệu người dùng, mọi lập trình viên trong đội đều hiểu rõ tầm quan trọng của bước kiểm thử tự động.",
        "Đối với một nhóm phát triển phần mềm đang chuẩn bị phát hành phiên bản lớn cho hàng triệu người dùng, chẳng lập trình viên nào trong đội lại không hiểu rõ tầm quan trọng của bước kiểm thử tự động.",
        "Đối với một nhóm phát triển phần mềm đang chuẩn bị phát hành phiên bản lớn cho hàng triệu người dùng, chẳng lập trình viên nào trong đội hiểu rõ tầm quan trọng của bước kiểm thử tự động.",
    ),
    (
        "khong_ai_khong", "dai",
        "Tại hội thảo chia sẻ kinh nghiệm chuyển đổi sang mô hình nông nghiệp tuần hoàn ở đồng bằng sông Cửu Long, tất cả nông dân tham dự đều quan tâm đặc biệt tới giải pháp tận dụng phụ phẩm rơm rạ.",
        "Tại hội thảo chia sẻ kinh nghiệm chuyển đổi sang mô hình nông nghiệp tuần hoàn ở đồng bằng sông Cửu Long, không một nông dân nào tham dự mà không quan tâm đặc biệt tới giải pháp tận dụng phụ phẩm rơm rạ.",
        "Tại hội thảo chia sẻ kinh nghiệm chuyển đổi sang mô hình nông nghiệp tuần hoàn ở đồng bằng sông Cửu Long, không một nông dân nào tham dự quan tâm tới giải pháp tận dụng phụ phẩm rơm rạ.",
    ),
    (
        "khong_ai_khong", "dai",
        "Khi theo dõi màn lội ngược dòng đầy quả cảm của đội tuyển bóng chuyền nữ trong set đấu quyết định tối qua, mọi cổ động viên xem truyền hình đều vỡ òa cảm xúc trước tinh thần thi đấu kiên cường.",
        "Khi theo dõi màn lội ngược dòng đầy quả cảm của đội tuyển bóng chuyền nữ trong set đấu quyết định tối qua, không ai xem truyền hình mà không vỡ òa cảm xúc trước tinh thần thi đấu kiên cường.",
        "Khi theo dõi màn lội ngược dòng của đội tuyển bóng chuyền nữ trong set đấu quyết định tối qua, không ai xem truyền hình vỡ òa cảm xúc trước tinh thần thi đấu của đội.",
    ),
    (
        "khong_ai_khong", "dai",
        "Ở bất kỳ doanh nghiệp sản xuất thực phẩm đóng gói nào hướng tới thị trường xuất khẩu, mọi công nhân đứng dây chuyền đều phải tuân thủ nghiêm ngặt quy định vệ sinh an toàn lao động.",
        "Ở bất kỳ doanh nghiệp sản xuất thực phẩm đóng gói nào hướng tới thị trường xuất khẩu, không một công nhân nào đứng dây chuyền mà không tuân thủ nghiêm ngặt quy định vệ sinh an toàn lao động.",
        "Ở bất kỳ doanh nghiệp sản xuất thực phẩm đóng gói nào hướng tới thị trường xuất khẩu, không một công nhân nào đứng dây chuyền tuân thủ quy định vệ sinh an toàn lao động.",
    ),
    (
        "khong_ai_khong", "dai",
        "Trong kỳ thi đánh giá năng lực học sinh trung học phổ thông vừa kết thúc tuần trước, tất cả cán bộ coi thi tại điểm trường đều hoàn thành đúng quy chế mà không để xảy ra sự cố nào.",
        "Trong kỳ thi đánh giá năng lực học sinh trung học phổ thông vừa kết thúc tuần trước, không cán bộ coi thi nào tại điểm trường không hoàn thành đúng quy chế làm việc.",
        "Trong kỳ thi đánh giá năng lực học sinh trung học phổ thông vừa kết thúc tuần trước, không cán bộ coi thi nào tại điểm trường hoàn thành đúng quy chế làm việc.",
    ),
    (
        "khong_ai_khong", "dai",
        "Mỗi khi thành phố phát động chương trình hiến máu nhân đạo dịp đầu xuân, tất cả đoàn viên thanh niên đủ điều kiện sức khỏe trong cơ quan tôi đều nhiệt tình đăng ký tham gia ngay từ ngày đầu.",
        "Mỗi khi thành phố phát động chương trình hiến máu nhân đạo dịp đầu xuân, không một đoàn viên thanh niên nào đủ điều kiện sức khỏe trong cơ quan tôi mà không nhiệt tình đăng ký tham gia ngay từ ngày đầu.",
        "Mỗi khi thành phố phát động chương trình hiến máu nhân đạo dịp đầu xuân, không một đoàn viên thanh niên nào trong cơ quan tôi đăng ký tham gia.",
    ),

    # =========================================================================
    # NHÓM 4: khong_bao_gio_khong (30 ngữ cảnh: 10 ngắn, 10 trung bình, 10 dài)
    # =========================================================================
    # --- Ngắn (10) ---
    (
        "khong_bao_gio_khong", "ngan",
        "Ông ấy luôn gọi điện hỏi thăm sức khỏe bố mẹ vào mỗi tối Chủ nhật.",
        "Ông ấy không bao giờ không gọi điện hỏi thăm sức khỏe bố mẹ vào mỗi tối Chủ nhật.",
        "Ông ấy không bao giờ gọi điện hỏi thăm sức khỏe bố mẹ vào tối Chủ nhật.",
    ),
    (
        "khong_bao_gio_khong", "ngan",
        "Bác sĩ luôn giải thích cặn kẽ đơn thuốc cho từng bệnh nhân trước khi ra về.",
        "Bác sĩ chưa bao giờ không giải thích cặn kẽ đơn thuốc cho bệnh nhân trước khi ra về.",
        "Bác sĩ chưa bao giờ giải thích cặn kẽ đơn thuốc cho bệnh nhân trước khi ra về.",
    ),
    (
        "khong_bao_gio_khong", "ngan",
        "Lần nào đi công tác xa, chị cũng mang quà đặc sản về tặng đồng nghiệp.",
        "Chưa lần nào đi công tác xa mà chị không mang quà đặc sản về tặng đồng nghiệp.",
        "Chưa lần nào đi công tác xa mà chị mang quà đặc sản về tặng đồng nghiệp.",
    ),
    (
        "khong_bao_gio_khong", "ngan",
        "Hệ thống máy chủ luôn tự động sao lưu cơ sở dữ liệu vào lúc nửa đêm.",
        "Hệ thống máy chủ không bao giờ không tự động sao lưu cơ sở dữ liệu lúc nửa đêm.",
        "Hệ thống máy chủ không bao giờ tự động sao lưu cơ sở dữ liệu lúc nửa đêm.",
    ),
    (
        "khong_bao_gio_khong", "ngan",
        "Cậu sinh viên ấy luôn nộp bài tập thực hành đúng thời hạn giảng viên giao.",
        "Cậu sinh viên ấy chưa bao giờ không nộp bài tập thực hành đúng thời hạn giảng viên giao.",
        "Cậu sinh viên ấy chưa bao giờ nộp bài tập thực hành đúng thời hạn giảng viên giao.",
    ),
    (
        "khong_bao_gio_khong", "ngan",
        "Mỗi khi trời đổ mưa lớn, đoạn đường trũng này lúc nào cũng bị ngập nước.",
        "Không lần nào trời đổ mưa lớn mà đoạn đường trũng này không bị ngập nước.",
        "Không lần nào trời đổ mưa lớn mà đoạn đường trũng này bị ngập nước.",
    ),
    (
        "khong_bao_gio_khong", "ngan",
        "Cô quản thư luôn sắp xếp lại toàn bộ giá sách gọn gàng trước giờ đóng cửa.",
        "Cô quản thư không bao giờ không sắp xếp lại giá sách gọn gàng trước giờ đóng cửa.",
        "Cô quản thư không bao giờ sắp xếp lại giá sách trước giờ đóng cửa.",
    ),
    (
        "khong_bao_gio_khong", "ngan",
        "Huấn luyện viên luôn dành mười phút khởi động kỹ cho toàn đội trước buổi tập.",
        "Huấn luyện viên chưa bao giờ không dành mười phút khởi động kỹ cho toàn đội trước buổi tập.",
        "Huấn luyện viên chưa bao giờ dành mười phút khởi động cho toàn đội trước buổi tập.",
    ),
    (
        "khong_bao_gio_khong", "ngan",
        "Quán cà phê nhỏ này lúc nào cũng bật nhạc không lời dịu nhẹ vào buổi sáng.",
        "Quán cà phê nhỏ này không hôm nào không bật nhạc không lời dịu nhẹ vào buổi sáng.",
        "Quán cà phê nhỏ này không hôm nào bật nhạc không lời vào buổi sáng.",
    ),
    (
        "khong_bao_gio_khong", "ngan",
        "Người thợ sửa xe luôn kiểm tra lại phanh trước khi giao xe cho khách hàng.",
        "Người thợ sửa xe không bao giờ không kiểm tra lại phanh trước khi giao xe cho khách.",
        "Người thợ sửa xe không bao giờ kiểm tra lại phanh trước khi giao xe cho khách.",
    ),
    # --- Trung bình (10) ---
    (
        "khong_bao_gio_khong", "trung_binh",
        "Trong suốt năm năm làm việc tại công ty, trưởng phòng nhân sự luôn lắng nghe phản hồi của nhân viên mới sau tháng thử việc.",
        "Trong suốt năm năm làm việc tại công ty, trưởng phòng nhân sự chưa bao giờ không lắng nghe phản hồi của nhân viên mới sau tháng thử việc.",
        "Trong suốt năm năm làm việc tại công ty, trưởng phòng nhân sự chưa bao giờ lắng nghe phản hồi của nhân viên mới sau tháng thử việc.",
    ),
    (
        "khong_bao_gio_khong", "trung_binh",
        "Mỗi khi tổ chức chuyến tham quan dã ngoại cho học sinh, nhà trường luôn bố trí nhân viên y tế đi kèm để xử lý tình huống bất ngờ.",
        "Không lần nào tổ chức chuyến tham quan dã ngoại cho học sinh mà nhà trường không bố trí nhân viên y tế đi kèm để xử lý tình huống bất ngờ.",
        "Không lần nào tổ chức chuyến tham quan dã ngoại cho học sinh mà nhà trường bố trí nhân viên y tế đi kèm.",
    ),
    (
        "khong_bao_gio_khong", "trung_binh",
        "Trước mỗi đợt phát hành bản cập nhật phần mềm lớn, nhóm kiểm thử luôn chạy lại toàn bộ bộ kịch bản kiểm tra hồi quy tự động.",
        "Trước mỗi đợt phát hành bản cập nhật phần mềm lớn, nhóm kiểm thử không bao giờ không chạy lại toàn bộ kịch bản kiểm tra hồi quy tự động.",
        "Trước mỗi đợt phát hành bản cập nhật phần mềm lớn, nhóm kiểm thử không bao giờ chạy lại kịch bản kiểm tra hồi quy tự động.",
    ),
    (
        "khong_bao_gio_khong", "trung_binh",
        "Hễ bước vào mùa thu hoạch vải thiều hằng năm, các tuyến đường liên xã ở huyện Lục Ngạn lúc nào cũng tấp nập xe tải thu mua.",
        "Chưa năm nào bước vào mùa thu hoạch vải thiều mà các tuyến đường liên xã ở huyện Lục Ngạn không tấp nập xe tải thu mua.",
        "Chưa năm nào bước vào mùa thu hoạch vải thiều mà các tuyến đường liên xã ở huyện Lục Ngạn tấp nập xe tải thu mua.",
    ),
    (
        "khong_bao_gio_khong", "trung_binh",
        "Kể từ khi mở cửa hàng sách cũ bên bờ hồ, bác chủ tiệm luôn cẩn thận bọc giấy kính bảo vệ những ấn bản quý hiếm.",
        "Kể từ khi mở cửa hàng sách cũ bên bờ hồ, bác chủ tiệm chưa bao giờ không cẩn thận bọc giấy kính bảo vệ những ấn bản quý hiếm.",
        "Kể từ khi mở cửa hàng sách cũ bên bờ hồ, bác chủ tiệm chưa bao giờ bọc giấy kính bảo vệ những ấn bản quý hiếm.",
    ),
    (
        "khong_bao_gio_khong", "trung_binh",
        "Mỗi lần tiếp nhận khiếu nại về đơn hàng giao chậm, bộ phận chăm sóc khách hàng luôn phản hồi trong vòng hai mươi bốn giờ.",
        "Không lần nào tiếp nhận khiếu nại về đơn hàng giao chậm mà bộ phận chăm sóc khách hàng không phản hồi trong vòng hai mươi bốn giờ.",
        "Không lần nào tiếp nhận khiếu nại về đơn hàng giao chậm mà bộ phận chăm sóc khách hàng phản hồi trong vòng hai mươi bốn giờ.",
    ),
    (
        "khong_bao_gio_khong", "trung_binh",
        "Trước mỗi buổi biểu diễn hòa nhạc chính thức, nhạc trưởng và dàn nhạc luôn dành trọn một buổi chiều để tổng duyệt âm thanh.",
        "Trước mỗi buổi biểu diễn hòa nhạc chính thức, nhạc trưởng và dàn nhạc không bao giờ không dành trọn một buổi chiều để tổng duyệt âm thanh.",
        "Trước mỗi buổi biểu diễn hòa nhạc chính thức, nhạc trưởng và dàn nhạc không bao giờ dành buổi chiều để tổng duyệt âm thanh.",
    ),
    (
        "khong_bao_gio_khong", "trung_binh",
        "Mỗi khi giá xăng dầu thế giới tăng vọt trong nhiều tuần liên tiếp, chi phí vận chuyển hàng hóa tiêu dùng lúc nào cũng chịu áp lực tăng theo.",
        "Chưa bao giờ giá xăng dầu thế giới tăng vọt nhiều tuần liên tiếp mà chi phí vận chuyển hàng hóa tiêu dùng không chịu áp lực tăng theo.",
        "Chưa bao giờ giá xăng dầu thế giới tăng vọt nhiều tuần liên tiếp mà chi phí vận chuyển hàng hóa tiêu dùng chịu áp lực tăng theo.",
    ),
    (
        "khong_bao_gio_khong", "trung_binh",
        "Bất cứ khi nào có thông báo tuyển tình nguyện viên hỗ trợ kỳ thi đại học, câu lạc bộ sinh viên luôn huy động đủ quân số ngay trong ngày.",
        "Không lần nào có thông báo tuyển tình nguyện viên hỗ trợ kỳ thi đại học mà câu lạc bộ sinh viên không huy động đủ quân số ngay trong ngày.",
        "Không lần nào có thông báo tuyển tình nguyện viên hỗ trợ kỳ thi đại học mà câu lạc bộ sinh viên huy động đủ quân số.",
    ),
    (
        "khong_bao_gio_khong", "trung_binh",
        "Dù lịch làm việc cuối tuần rất bận rộn, anh Minh luôn dành thời gian đưa con trai ra công viên tập đạp xe vào chiều thứ Bảy.",
        "Dù lịch làm việc cuối tuần rất bận rộn, anh Minh chưa bao giờ không dành thời gian đưa con trai ra công viên tập đạp xe vào chiều thứ Bảy.",
        "Dù lịch làm việc cuối tuần rất bận rộn, anh Minh chưa bao giờ dành thời gian đưa con trai ra công viên tập đạp xe.",
    ),
    # --- Dài (10) ---
    (
        "khong_bao_gio_khong", "dai",
        "Trong suốt mười năm vận hành hệ thống giao dịch ngân hàng trực tuyến phục vụ hàng triệu tài khoản, trung tâm kỹ thuật luôn thực hiện diễn tập khôi phục sự cố định kỳ hai lần mỗi năm.",
        "Trong suốt mười năm vận hành hệ thống giao dịch ngân hàng trực tuyến phục vụ hàng triệu tài khoản, trung tâm kỹ thuật chưa bao giờ không thực hiện diễn tập khôi phục sự cố định kỳ hai lần mỗi năm.",
        "Trong suốt mười năm vận hành hệ thống giao dịch ngân hàng trực tuyến phục vụ hàng triệu tài khoản, trung tâm kỹ thuật chưa bao giờ thực hiện diễn tập khôi phục sự cố định kỳ.",
    ),
    (
        "khong_bao_gio_khong", "dai",
        "Mỗi dịp Tết Nguyên đán cận kề, các bến xe liên tỉnh lớn ở Hà Nội và Thành phố Hồ Chí Minh lúc nào cũng phải tăng cường thêm hàng trăm chuyến xe khách để đáp ứng nhu cầu về quê của người dân.",
        "Chưa một dịp Tết Nguyên đán nào cận kề mà các bến xe liên tỉnh lớn ở Hà Nội và Thành phố Hồ Chí Minh không phải tăng cường thêm hàng trăm chuyến xe khách để đáp ứng nhu cầu về quê của người dân.",
        "Chưa một dịp Tết Nguyên đán nào cận kề mà các bến xe liên tỉnh lớn ở Hà Nội và Thành phố Hồ Chí Minh phải tăng cường thêm chuyến xe khách cho người dân về quê.",
    ),
    (
        "khong_bao_gio_khong", "dai",
        "Trước khi công bố bất kỳ nghiên cứu lâm sàng nào trên tạp chí y học uy tín, hội đồng đạo đức bệnh viện luôn rà soát kỹ lưỡng toàn bộ quy trình thu thập dữ liệu và cam kết bảo mật thông tin bệnh nhân.",
        "Trước khi công bố bất kỳ nghiên cứu lâm sàng nào trên tạp chí y học uy tín, hội đồng đạo đức bệnh viện không bao giờ không rà soát kỹ lưỡng quy trình thu thập dữ liệu và cam kết bảo mật thông tin bệnh nhân.",
        "Trước khi công bố bất kỳ nghiên cứu lâm sàng nào trên tạp chí y học uy tín, hội đồng đạo đức bệnh viện không bao giờ rà soát quy trình thu thập dữ liệu hay cam kết bảo mật bệnh nhân.",
    ),
    (
        "khong_bao_gio_khong", "dai",
        "Kể từ khi khu bảo tồn thiên nhiên đất ngập nước triển khai chương trình tuần tra cộng đồng, đội kiểm lâm và người dân địa phương luôn ghi nhận sự quay trở lại của nhiều đàn chim di cư quý hiếm vào mùa đông.",
        "Kể từ khi khu bảo tồn thiên nhiên đất ngập nước triển khai chương trình tuần tra cộng đồng, chưa mùa đông nào đội kiểm lâm và người dân địa phương không ghi nhận sự quay trở lại của nhiều đàn chim di cư quý hiếm.",
        "Kể từ khi khu bảo tồn thiên nhiên đất ngập nước triển khai chương trình tuần tra cộng đồng, chưa mùa đông nào đội kiểm lâm và người dân địa phương ghi nhận sự quay trở lại của các đàn chim di cư.",
    ),
    (
        "khong_bao_gio_khong", "dai",
        "Mỗi khi hội đồng chấm luận văn thạc sĩ của khoa công nghệ thông tin nhóm họp vào cuối học kỳ, các giảng viên phản biện luôn yêu cầu học viên trình diễn trực tiếp chương trình thực nghiệm trước hội đồng.",
        "Không lần nào hội đồng chấm luận văn thạc sĩ của khoa công nghệ thông tin nhóm họp cuối học kỳ mà các giảng viên phản biện không yêu cầu học viên trình diễn trực tiếp chương trình thực nghiệm.",
        "Không lần nào hội đồng chấm luận văn thạc sĩ của khoa công nghệ thông tin nhóm họp cuối học kỳ mà các giảng viên phản biện yêu cầu học viên trình diễn chương trình thực nghiệm.",
    ),
    (
        "khong_bao_gio_khong", "dai",
        "Dù điều kiện thời tiết trên biển thay đổi thất thường vào những tháng cuối năm, trạm hải đăng ngoài đảo xa luôn duy trì nguồn sáng ổn định suốt đêm để dẫn đường an toàn cho tàu thuyền qua lại.",
        "Dù điều kiện thời tiết trên biển thay đổi thất thường vào những tháng cuối năm, trạm hải đăng ngoài đảo xa không bao giờ không duy trì nguồn sáng ổn định suốt đêm để dẫn đường an toàn cho tàu thuyền.",
        "Dù điều kiện thời tiết trên biển thay đổi thất thường vào những tháng cuối năm, trạm hải đăng ngoài đảo xa không bao giờ duy trì được nguồn sáng ổn định suốt đêm cho tàu thuyền.",
    ),
    (
        "khong_bao_gio_khong", "dai",
        "Mỗi khi một tuyến cao tốc liên vùng mới được khánh thành và thông xe toàn tuyến, hoạt động giao thương nông sản và du lịch cuối tuần giữa các tỉnh lân cận lúc nào cũng ghi nhận mức tăng trưởng mạnh.",
        "Chưa lần nào một tuyến cao tốc liên vùng mới được khánh thành và thông xe toàn tuyến mà hoạt động giao thương nông sản và du lịch cuối tuần giữa các tỉnh lân cận không ghi nhận mức tăng trưởng mạnh.",
        "Chưa lần nào một tuyến cao tốc liên vùng mới được khánh thành và thông xe toàn tuyến mà hoạt động giao thương nông sản và du lịch giữa các tỉnh lân cận ghi nhận mức tăng trưởng.",
    ),
    (
        "khong_bao_gio_khong", "dai",
        "Trong quá trình sản xuất gốm sứ thủ công xuất khẩu sang thị trường Nhật Bản, các nghệ nhân làng nghề luôn kiểm tra tỉ mỉ từng sản phẩm sau khi ra lò nhằm loại bỏ hoàn toàn các vết rạn men nhỏ.",
        "Trong quá trình sản xuất gốm sứ thủ công xuất khẩu sang thị trường Nhật Bản, các nghệ nhân làng nghề chưa bao giờ không kiểm tra tỉ mỉ từng sản phẩm sau khi ra lò để loại bỏ các vết rạn men nhỏ.",
        "Trong quá trình sản xuất gốm sứ thủ công xuất khẩu sang thị trường Nhật Bản, các nghệ nhân làng nghề chưa bao giờ kiểm tra từng sản phẩm sau khi ra lò để loại bỏ vết rạn men.",
    ),
    (
        "khong_bao_gio_khong", "dai",
        "Trước mỗi trận đấu quan trọng trên sân khách thuộc giải vô địch quốc gia, ban huấn luyện đội bóng luôn tổ chức buổi họp phân tích băng ghi hình chiến thuật của đối thủ trong ba trận gần nhất.",
        "Trước mỗi trận đấu quan trọng trên sân khách thuộc giải vô địch quốc gia, ban huấn luyện đội bóng không bao giờ không tổ chức buổi họp phân tích băng ghi hình chiến thuật của đối thủ trong ba trận gần nhất.",
        "Trước mỗi trận đấu quan trọng trên sân khách thuộc giải vô địch quốc gia, ban huấn luyện đội bóng không bao giờ tổ chức họp phân tích băng ghi hình chiến thuật của đối thủ.",
    ),
    (
        "khong_bao_gio_khong", "dai",
        "Mỗi khi nhà máy chế biến thủy sản tiếp nhận lô nguyên liệu mới từ các tàu đánh bắt xa bờ, bộ phận kiểm soát chất lượng luôn lấy mẫu kiểm nghiệm dư lượng kháng sinh trước khi đưa vào dây chuyền đông lạnh.",
        "Không lần nào nhà máy chế biến thủy sản tiếp nhận lô nguyên liệu mới từ tàu đánh bắt xa bờ mà bộ phận kiểm soát chất lượng không lấy mẫu kiểm nghiệm dư lượng kháng sinh trước khi đưa vào dây chuyền.",
        "Không lần nào nhà máy chế biến thủy sản tiếp nhận lô nguyên liệu mới từ tàu đánh bắt xa bờ mà bộ phận kiểm soát chất lượng lấy mẫu kiểm nghiệm dư lượng kháng sinh.",
    ),

    # =========================================================================
    # NHÓM 5: khong_co_gi_khong (30 ngữ cảnh: 10 ngắn, 10 trung bình, 10 dài)
    # =========================================================================
    # --- Ngắn (10) ---
    (
        "khong_co_gi_khong", "ngan",
        "Mọi vấn đề kỹ thuật trong bản thiết kế đều có thể khắc phục được.",
        "Không có vấn đề kỹ thuật nào trong bản thiết kế mà không khắc phục được.",
        "Không có vấn đề kỹ thuật nào trong bản thiết kế có thể khắc phục được.",
    ),
    (
        "khong_co_gi_khong", "ngan",
        "Tất cả các tỉnh đồng bằng sông Hồng đều đã phủ sóng mạng di động 4G.",
        "Không nơi nào ở đồng bằng sông Hồng không có sóng mạng di động 4G.",
        "Không nơi nào ở đồng bằng sông Hồng có sóng mạng di động 4G.",
    ),
    (
        "khong_co_gi_khong", "ngan",
        "Mọi hạng mục chi tiêu trong dự án đều phải có hóa đơn chứng từ hợp lệ.",
        "Không có hạng mục chi tiêu nào trong dự án không có hóa đơn chứng từ hợp lệ.",
        "Không có hạng mục chi tiêu nào trong dự án có hóa đơn chứng từ hợp lệ.",
    ),
    (
        "khong_co_gi_khong", "ngan",
        "Tất cả các trường tiểu học trong quận đều đã trang bị máy chiếu cho lớp học.",
        "Không trường tiểu học nào trong quận không được trang bị máy chiếu cho lớp học.",
        "Không trường tiểu học nào trong quận được trang bị máy chiếu cho lớp học.",
    ),
    (
        "khong_co_gi_khong", "ngan",
        "Mọi loại thuốc kê đơn bán tại nhà thuốc đều cần có nguồn gốc xuất xứ rõ ràng.",
        "Không loại thuốc kê đơn nào bán tại nhà thuốc lại không có nguồn gốc rõ ràng.",
        "Không loại thuốc kê đơn nào bán tại nhà thuốc có nguồn gốc rõ ràng.",
    ),
    (
        "khong_co_gi_khong", "ngan",
        "Mọi thành công bền vững đều đòi hỏi quá trình rèn luyện kiên trì lâu dài.",
        "Không có thành công bền vững nào mà không đòi hỏi quá trình rèn luyện kiên trì.",
        "Không có thành công bền vững nào đòi hỏi quá trình rèn luyện kiên trì.",
    ),
    (
        "khong_co_gi_khong", "ngan",
        "Tất cả các tuyến xe buýt mới đưa vào hoạt động đều lắp điều hòa nhiệt độ.",
        "Không tuyến xe buýt mới nào đưa vào hoạt động mà không lắp điều hòa nhiệt độ.",
        "Không tuyến xe buýt mới nào đưa vào hoạt động được lắp điều hòa nhiệt độ.",
    ),
    (
        "khong_co_gi_khong", "ngan",
        "Mọi tài liệu lưu trữ mật của cơ quan đều được mã hóa trước khi sao lưu.",
        "Không tài liệu lưu trữ mật nào của cơ quan không được mã hóa trước khi sao lưu.",
        "Không tài liệu lưu trữ mật nào của cơ quan được mã hóa trước khi sao lưu.",
    ),
    (
        "khong_co_gi_khong", "ngan",
        "Mọi công việc dù khó khăn đến đâu đều có thể giải quyết nếu cả nhóm đồng lòng.",
        "Không có việc gì dù khó khăn đến đâu mà không thể giải quyết nếu cả nhóm đồng lòng.",
        "Không có việc gì khó khăn mà có thể giải quyết dù cả nhóm đồng lòng.",
    ),
    (
        "khong_co_gi_khong", "ngan",
        "Tất cả các phòng nghỉ tại khu du lịch sinh thái đều hướng mặt ra phía biển.",
        "Không phòng nghỉ nào tại khu du lịch sinh thái không hướng mặt ra phía biển.",
        "Không phòng nghỉ nào tại khu du lịch sinh thái hướng mặt ra phía biển.",
    ),
    # --- Trung bình (10) ---
    (
        "khong_co_gi_khong", "trung_binh",
        "Tất cả các lô hàng nông sản xuất khẩu chính ngạch qua cửa khẩu phía Bắc đều phải trải qua khâu kiểm tra dư lượng thuốc bảo vệ thực vật.",
        "Không có lô hàng nông sản nào xuất khẩu chính ngạch qua cửa khẩu phía Bắc mà không phải trải qua khâu kiểm tra dư lượng thuốc bảo vệ thực vật.",
        "Không có lô hàng nông sản nào xuất khẩu chính ngạch qua cửa khẩu phía Bắc phải trải qua khâu kiểm tra dư lượng thuốc bảo vệ thực vật.",
    ),
    (
        "khong_co_gi_khong", "trung_binh",
        "Mọi quyết định thay đổi chính sách học phí tại trường đại học công lập đều cần được công bố công khai trước năm học mới.",
        "Không có quyết định thay đổi chính sách học phí nào tại trường đại học công lập mà không được công bố công khai trước năm học mới.",
        "Không có quyết định thay đổi chính sách học phí nào tại trường đại học công lập được công bố công khai trước năm học mới.",
    ),
    (
        "khong_co_gi_khong", "trung_binh",
        "Tất cả các công trình chung cư cao tầng xây dựng mới trong nội đô đều bắt buộc phải có hệ thống lối thoát hiểm riêng biệt.",
        "Không công trình chung cư cao tầng xây dựng mới nào trong nội đô mà không có hệ thống lối thoát hiểm riêng biệt.",
        "Không công trình chung cư cao tầng xây dựng mới nào trong nội đô có hệ thống lối thoát hiểm riêng biệt.",
    ),
    (
        "khong_co_gi_khong", "trung_binh",
        "Mọi mô hình học sâu khi huấn luyện trên tập dữ liệu mất cân bằng nặng đều chịu ảnh hưởng nhất định về độ chính xác trên lớp thiểu số.",
        "Không có mô hình học sâu nào huấn luyện trên tập dữ liệu mất cân bằng nặng mà không chịu ảnh hưởng về độ chính xác trên lớp thiểu số.",
        "Không có mô hình học sâu nào huấn luyện trên tập dữ liệu mất cân bằng nặng bị ảnh hưởng độ chính xác trên lớp thiểu số.",
    ),
    (
        "khong_co_gi_khong", "trung_binh",
        "Tất cả các di tích lịch sử cấp quốc gia trên địa bàn tỉnh đều đã được gắn mã QR giới thiệu thông tin song ngữ cho du khách.",
        "Không di tích lịch sử cấp quốc gia nào trên địa bàn tỉnh không được gắn mã QR giới thiệu thông tin song ngữ cho du khách.",
        "Không di tích lịch sử cấp quốc gia nào trên địa bàn tỉnh được gắn mã QR giới thiệu thông tin song ngữ.",
    ),
    (
        "khong_co_gi_khong", "trung_binh",
        "Mọi hợp đồng vay mua nhà tại ngân hàng thương mại đều quy định rõ biên độ điều chỉnh lãi suất sau thời gian ưu đãi ban đầu.",
        "Không có hợp đồng vay mua nhà nào tại ngân hàng thương mại mà không quy định rõ biên độ điều chỉnh lãi suất sau thời gian ưu đãi.",
        "Không có hợp đồng vay mua nhà nào tại ngân hàng thương mại quy định biên độ điều chỉnh lãi suất sau thời gian ưu đãi.",
    ),
    (
        "khong_co_gi_khong", "trung_binh",
        "Tất cả các xã miền núi thuộc chương trình mục tiêu quốc gia năm nay đều đã có đường bê tông nối liền tới trung tâm huyện.",
        "Không xã miền núi nào thuộc chương trình mục tiêu quốc gia năm nay mà không có đường bê tông nối liền tới trung tâm huyện.",
        "Không xã miền núi nào thuộc chương trình mục tiêu quốc gia năm nay có đường bê tông nối tới trung tâm huyện.",
    ),
    (
        "khong_co_gi_khong", "trung_binh",
        "Mọi bài viết đăng tải trên chuyên trang khoa học phổ thông của viện nghiên cứu đều trải qua quy trình biên tập kiểm chứng nguồn trích dẫn.",
        "Không có bài viết nào đăng tải trên chuyên trang khoa học phổ thông của viện nghiên cứu lại không qua quy trình biên tập kiểm chứng trích dẫn.",
        "Không có bài viết nào đăng tải trên chuyên trang khoa học phổ thông của viện nghiên cứu trải qua quy trình biên tập kiểm chứng trích dẫn.",
    ),
    (
        "khong_co_gi_khong", "trung_binh",
        "Tất cả các thiết bị y tế chẩn đoán hình ảnh nhập khẩu về bệnh viện đều phải trải qua bước hiệu chuẩn an toàn bức xạ trước khi dùng.",
        "Không thiết bị y tế chẩn đoán hình ảnh nhập khẩu nào về bệnh viện mà không trải qua bước hiệu chuẩn an toàn bức xạ trước khi dùng.",
        "Không thiết bị y tế chẩn đoán hình ảnh nhập khẩu nào về bệnh viện trải qua bước hiệu chuẩn an toàn bức xạ.",
    ),
    (
        "khong_co_gi_khong", "trung_binh",
        "Mọi ý tưởng khởi nghiệp công nghệ trong cuộc thi năm nay đều tập trung giải quyết một bài toán thực tiễn của đời sống đô thị.",
        "Không có ý tưởng khởi nghiệp công nghệ nào trong cuộc thi năm nay không tập trung giải quyết một bài toán thực tiễn của đời sống đô thị.",
        "Không có ý tưởng khởi nghiệp công nghệ nào trong cuộc thi năm nay giải quyết bài toán thực tiễn của đời sống đô thị.",
    ),
    # --- Dài (10) ---
    (
        "khong_co_gi_khong", "dai",
        "Theo quy định mới về quản lý an toàn thực phẩm tại chuỗi bếp ăn trường học, mọi suất ăn bán trú cung cấp cho học sinh tiểu học đều phải được lưu mẫu đối chứng đủ hai mươi bốn giờ.",
        "Theo quy định mới về quản lý an toàn thực phẩm tại chuỗi bếp ăn trường học, không có suất ăn bán trú nào cung cấp cho học sinh tiểu học mà không được lưu mẫu đối chứng đủ hai mươi bốn giờ.",
        "Theo quy định mới về quản lý an toàn thực phẩm tại chuỗi bếp ăn trường học, không có suất ăn bán trú nào cung cấp cho học sinh tiểu học được lưu mẫu đối chứng hai mươi bốn giờ.",
    ),
    (
        "khong_co_gi_khong", "dai",
        "Trong đợt kiểm tra định kỳ các nhà máy sản xuất vật liệu xây dựng dọc lưu vực sông, tất cả cơ sở đang hoạt động đều phải lắp đặt hệ thống quan trắc khí thải tự động truyền dữ liệu về sở tài nguyên.",
        "Trong đợt kiểm tra định kỳ các nhà máy sản xuất vật liệu xây dựng dọc lưu vực sông, không có cơ sở đang hoạt động nào mà không phải lắp hệ thống quan trắc khí thải tự động truyền dữ liệu về sở tài nguyên.",
        "Trong đợt kiểm tra định kỳ các nhà máy sản xuất vật liệu xây dựng dọc lưu vực sông, không có cơ sở đang hoạt động nào phải lắp hệ thống quan trắc khí thải tự động.",
    ),
    (
        "khong_co_gi_khong", "dai",
        "Với sự hỗ trợ của hạ tầng điện toán đám mây và các công cụ chia sẻ mã nguồn hiện đại, mọi công đoạn phát triển ứng dụng di động từ thiết kế đến kiểm thử đều có thể phối hợp từ xa hiệu quả.",
        "Với sự hỗ trợ của hạ tầng điện toán đám mây và các công cụ chia sẻ mã nguồn hiện đại, không có công đoạn phát triển ứng dụng di động nào từ thiết kế đến kiểm thử mà không thể phối hợp từ xa hiệu quả.",
        "Với sự hỗ trợ của hạ tầng điện toán đám mây và các công cụ chia sẻ mã nguồn hiện đại, không có công đoạn phát triển ứng dụng di động nào có thể phối hợp từ xa hiệu quả.",
    ),
    (
        "khong_co_gi_khong", "dai",
        "Sau khi dự án nâng cấp lưới điện nông thôn hoàn thành giai đoạn hai tại các tỉnh Tây Nguyên, tất cả các thôn bản vùng sâu vùng xa trong danh sách thụ hưởng đều đã được sử dụng điện lưới quốc gia ổn định.",
        "Sau khi dự án nâng cấp lưới điện nông thôn hoàn thành giai đoạn hai tại các tỉnh Tây Nguyên, không một thôn bản nào trong danh sách thụ hưởng lại không được sử dụng điện lưới quốc gia ổn định.",
        "Sau khi dự án nâng cấp lưới điện nông thôn hoàn thành giai đoạn hai tại các tỉnh Tây Nguyên, không một thôn bản nào trong danh sách thụ hưởng được sử dụng điện lưới quốc gia.",
    ),
    (
        "khong_co_gi_khong", "dai",
        "Ở các giải chạy marathon chuyên nghiệp tổ chức theo chuẩn quốc tế, mọi trạm tiếp nước đặt dọc cung đường thi đấu đều được bố trí thêm nhân viên y tế và thiết bị sơ cứu nhanh cho vận động viên.",
        "Ở các giải chạy marathon chuyên nghiệp tổ chức theo chuẩn quốc tế, không có trạm tiếp nước nào đặt dọc cung đường thi đấu mà không được bố trí nhân viên y tế và thiết bị sơ cứu nhanh cho vận động viên.",
        "Ở các giải chạy marathon chuyên nghiệp tổ chức theo chuẩn quốc tế, không có trạm tiếp nước nào dọc cung đường thi đấu được bố trí nhân viên y tế và thiết bị sơ cứu.",
    ),
    (
        "khong_co_gi_khong", "dai",
        "Trong bộ tiêu chuẩn đánh giá chất lượng dịch vụ logistics lạnh đối với hàng thủy sản tươi sống, mọi kho lưu trữ trung chuyển đều bắt buộc phải duy trì nhật ký theo dõi nhiệt độ liên tục theo thời gian thực.",
        "Trong bộ tiêu chuẩn đánh giá chất lượng dịch vụ logistics lạnh đối với hàng thủy sản tươi sống, không có kho lưu trữ trung chuyển nào không duy trì nhật ký theo dõi nhiệt độ liên tục theo thời gian thực.",
        "Trong bộ tiêu chuẩn đánh giá chất lượng dịch vụ logistics lạnh đối với hàng thủy sản tươi sống, không có kho lưu trữ trung chuyển nào duy trì nhật ký theo dõi nhiệt độ liên tục.",
    ),
    (
        "khong_co_gi_khong", "dai",
        "Khi rà soát toàn bộ hồ sơ đấu thầu xây dựng cầu vượt nút giao trọng điểm của thành phố, mọi gói thầu phụ liên quan đến kết cấu thép chịu lực đều phải trải qua bước thẩm định độc lập của đơn vị kiểm định.",
        "Khi rà soát toàn bộ hồ sơ đấu thầu xây dựng cầu vượt nút giao trọng điểm của thành phố, không có gói thầu phụ nào liên quan đến kết cấu thép chịu lực mà không qua bước thẩm định độc lập của đơn vị kiểm định.",
        "Khi rà soát toàn bộ hồ sơ đấu thầu xây dựng cầu vượt nút giao trọng điểm của thành phố, không có gói thầu phụ nào liên quan đến kết cấu thép chịu lực phải qua bước thẩm định độc lập.",
    ),
    (
        "khong_co_gi_khong", "dai",
        "Trong kho lưu trữ báo chí điện tử của thư viện quốc gia, mọi ấn phẩm xuất bản giai đoạn giữa thế kỷ hai mươi đều đã được số hóa độ phân giải cao nhằm phục vụ công tác tra cứu của giới nghiên cứu.",
        "Trong kho lưu trữ báo chí điện tử của thư viện quốc gia, không có ấn phẩm nào xuất bản giai đoạn giữa thế kỷ hai mươi mà không được số hóa độ phân giải cao để phục vụ tra cứu của giới nghiên cứu.",
        "Trong kho lưu trữ báo chí điện tử của thư viện quốc gia, không có ấn phẩm nào xuất bản giai đoạn giữa thế kỷ hai mươi được số hóa để phục vụ tra cứu.",
    ),
    (
        "khong_co_gi_khong", "dai",
        "Đối với chương trình tín dụng ưu đãi hỗ trợ chuyển đổi thiết bị tiết kiệm năng lượng cho doanh nghiệp vừa và nhỏ, mọi phương án vay vốn đạt tiêu chí kỹ thuật đều được giải ngân trong vòng mười ngày làm việc.",
        "Đối với chương trình tín dụng ưu đãi hỗ trợ chuyển đổi thiết bị tiết kiệm năng lượng cho doanh nghiệp vừa và nhỏ, không có phương án vay vốn đạt tiêu chí kỹ thuật nào mà không được giải ngân trong mười ngày làm việc.",
        "Đối với chương trình tín dụng ưu đãi hỗ trợ chuyển đổi thiết bị tiết kiệm năng lượng cho doanh nghiệp vừa và nhỏ, không có phương án vay vốn nào được giải ngân trong mười ngày làm việc.",
    ),
    (
        "khong_co_gi_khong", "dai",
        "Khi nhìn lại quá trình xây dựng thương hiệu cho các sản phẩm thủ công mỹ nghệ truyền thống tại làng lụa, mọi mẫu thiết kế mới ra mắt thị trường đều giữ lại họa tiết đặc trưng của văn hóa dân gian.",
        "Khi nhìn lại quá trình xây dựng thương hiệu cho các sản phẩm thủ công mỹ nghệ truyền thống tại làng lụa, không có mẫu thiết kế mới nào ra mắt thị trường mà không giữ lại họa tiết đặc trưng của văn hóa dân gian.",
        "Khi nhìn lại quá trình xây dựng thương hiệu cho các sản phẩm thủ công mỹ nghệ truyền thống tại làng lụa, không có mẫu thiết kế mới nào giữ lại họa tiết của văn hóa dân gian.",
    ),

    # =========================================================================
    # NHÓM 6: tu_vung_kep (30 ngữ cảnh: 10 ngắn, 10 trung bình, 10 dài)
    # (không ngừng, không tránh khỏi, không thiếu, không khỏi, chưa từng từ chối)
    # =========================================================================
    # --- Ngắn (10) ---
    (
        "tu_vung_kep", "ngan",
        "Đội ngũ kỹ sư liên tục cải tiến thuật toán để giảm độ trễ hệ thống.",
        "Đội ngũ kỹ sư không ngừng cải tiến thuật toán để giảm độ trễ hệ thống.",
        "Đội ngũ kỹ sư đã dừng việc cải tiến thuật toán giảm độ trễ hệ thống.",
    ),
    (
        "tu_vung_kep", "ngan",
        "Việc nâng cấp toàn bộ hạ tầng mạng chắc chắn sẽ gặp một số gián đoạn ngắn.",
        "Việc nâng cấp toàn bộ hạ tầng mạng không tránh khỏi một số gián đoạn ngắn.",
        "Việc nâng cấp toàn bộ hạ tầng mạng sẽ không gặp bất kỳ gián đoạn nào.",
    ),
    (
        "tu_vung_kep", "ngan",
        "Thị trường sách thiếu nhi trong nước hiện có rất nhiều tác phẩm sáng tạo.",
        "Thị trường sách thiếu nhi trong nước hiện không thiếu những tác phẩm sáng tạo.",
        "Thị trường sách thiếu nhi trong nước hiện rất thiếu các tác phẩm sáng tạo.",
    ),
    (
        "tu_vung_kep", "ngan",
        "Người dân sống ven sông cảm thấy lo lắng khi mực nước dâng cao nhanh chóng.",
        "Người dân sống ven sông không khỏi lo lắng khi mực nước dâng cao nhanh chóng.",
        "Người dân sống ven sông không hề lo lắng khi mực nước dâng cao.",
    ),
    (
        "tu_vung_kep", "ngan",
        "Chị ấy luôn sẵn sàng nhận lời hỗ trợ các đồng nghiệp mới vào phòng.",
        "Chị ấy chưa từng từ chối hỗ trợ các đồng nghiệp mới vào phòng.",
        "Chị ấy thường xuyên từ chối hỗ trợ các đồng nghiệp mới vào phòng.",
    ),
    (
        "tu_vung_kep", "ngan",
        "Nhu cầu tuyển dụng kỹ sư an ninh mạng đang tăng mạnh trong những năm gần đây.",
        "Nhu cầu tuyển dụng kỹ sư an ninh mạng không ngừng gia tăng những năm gần đây.",
        "Nhu cầu tuyển dụng kỹ sư an ninh mạng đã ngừng tăng trong những năm gần đây.",
    ),
    (
        "tu_vung_kep", "ngan",
        "Trong giai đoạn chuyển đổi mô hình kinh doanh, sai sót ban đầu là điều khó tránh.",
        "Trong giai đoạn chuyển đổi mô hình kinh doanh, sai sót ban đầu là điều không tránh khỏi.",
        "Trong giai đoạn chuyển đổi mô hình kinh doanh, sai sót ban đầu hoàn toàn không xảy ra.",
    ),
    (
        "tu_vung_kep", "ngan",
        "Khu phố cổ về đêm có rất nhiều cửa hàng ẩm thực mở cửa phục vụ du khách.",
        "Khu phố cổ về đêm không thiếu các cửa hàng ẩm thực mở cửa phục vụ du khách.",
        "Khu phố cổ về đêm rất thiếu cửa hàng ẩm thực mở cửa phục vụ du khách.",
    ),
    (
        "tu_vung_kep", "ngan",
        "Khán giả cảm thấy bất ngờ trước màn trình diễn ấn tượng của vận động viên trẻ.",
        "Khán giả không khỏi bất ngờ trước màn trình diễn ấn tượng của vận động viên trẻ.",
        "Khán giả hoàn toàn không bất ngờ trước màn trình diễn của vận động viên trẻ.",
    ),
    (
        "tu_vung_kep", "ngan",
        "Các nhà khoa học tiếp tục tìm kiếm vật liệu pin thân thiện hơn với môi trường.",
        "Các nhà khoa học không ngừng tìm kiếm vật liệu pin thân thiện hơn với môi trường.",
        "Các nhà khoa học đã ngừng tìm kiếm vật liệu pin thân thiện với môi trường.",
    ),
    # --- Trung bình (10) ---
    (
        "tu_vung_kep", "trung_binh",
        "Trong năm năm qua, các trường đại học kỹ thuật liên tục mở rộng hợp tác nghiên cứu ứng dụng cùng doanh nghiệp sản xuất.",
        "Trong năm năm qua, các trường đại học kỹ thuật không ngừng mở rộng hợp tác nghiên cứu ứng dụng cùng doanh nghiệp sản xuất.",
        "Trong năm năm qua, các trường đại học kỹ thuật đã ngừng mở rộng hợp tác nghiên cứu ứng dụng cùng doanh nghiệp.",
    ),
    (
        "tu_vung_kep", "trung_binh",
        "Khi thi công mở rộng tuyến đường huyết mạch vào giờ ban ngày, tình trạng ùn ứ giao thông cục bộ là điều chắc chắn xảy ra.",
        "Khi thi công mở rộng tuyến đường huyết mạch vào giờ ban ngày, tình trạng ùn ứ giao thông cục bộ là điều không tránh khỏi.",
        "Khi thi công mở rộng tuyến đường huyết mạch vào giờ ban ngày, tình trạng ùn ứ giao thông cục bộ hoàn toàn không xảy ra.",
    ),
    (
        "tu_vung_kep", "trung_binh",
        "Tại các tỉnh miền núi phía Bắc hiện nay có rất nhiều điểm du lịch cộng đồng giữ được nét văn hóa bản địa đặc sắc.",
        "Tại các tỉnh miền núi phía Bắc hiện nay không thiếu những điểm du lịch cộng đồng giữ được nét văn hóa bản địa đặc sắc.",
        "Tại các tỉnh miền núi phía Bắc hiện nay hầu như không có điểm du lịch cộng đồng nào giữ được nét văn hóa bản địa.",
    ),
    (
        "tu_vung_kep", "trung_binh",
        "Trước thông tin giá nguyên liệu đầu vào tăng mạnh ngay đầu quý hai, nhiều chủ xưởng dệt may cảm thấy băn khoăn về biên lợi nhuận.",
        "Trước thông tin giá nguyên liệu đầu vào tăng mạnh ngay đầu quý hai, nhiều chủ xưởng dệt may không khỏi băn khoăn về biên lợi nhuận.",
        "Trước thông tin giá nguyên liệu đầu vào tăng mạnh ngay đầu quý hai, các chủ xưởng dệt may không hề băn khoăn về biên lợi nhuận.",
    ),
    (
        "tu_vung_kep", "trung_binh",
        "Trong suốt thời gian phụ trách câu lạc bộ lập trình sinh viên, anh Tuấn luôn sẵn lòng nhận lời hướng dẫn các nhóm tham dự thi quốc gia.",
        "Trong suốt thời gian phụ trách câu lạc bộ lập trình sinh viên, anh Tuấn chưa từng từ chối hướng dẫn các nhóm tham dự thi quốc gia.",
        "Trong suốt thời gian phụ trách câu lạc bộ lập trình sinh viên, anh Tuấn nhiều lần từ chối hướng dẫn các nhóm tham dự thi quốc gia.",
    ),
    (
        "tu_vung_kep", "trung_binh",
        "Các bệnh viện tuyến trung ương đang liên tục đầu tư thêm thiết bị xét nghiệm tự động để rút ngắn thời gian trả kết quả cho người bệnh.",
        "Các bệnh viện tuyến trung ương không ngừng đầu tư thêm thiết bị xét nghiệm tự động để rút ngắn thời gian trả kết quả cho người bệnh.",
        "Các bệnh viện tuyến trung ương đã dừng đầu tư thiết bị xét nghiệm tự động rút ngắn thời gian trả kết quả cho người bệnh.",
    ),
    (
        "tu_vung_kep", "trung_binh",
        "Khi thực hiện sáp nhập hai hệ thống cơ sở dữ liệu khách hàng khác cấu trúc, những xung đột định dạng ban đầu là điều khó tránh.",
        "Khi thực hiện sáp nhập hai hệ thống cơ sở dữ liệu khách hàng khác cấu trúc, những xung đột định dạng ban đầu là điều không tránh khỏi.",
        "Khi thực hiện sáp nhập hai hệ thống cơ sở dữ liệu khách hàng khác cấu trúc, hoàn toàn không có xung đột định dạng nào phát sinh.",
    ),
    (
        "tu_vung_kep", "trung_binh",
        "Trong lĩnh vực thương mại điện tử hiện đại, có rất nhiều ví dụ thành công nhờ tận dụng tốt kênh bán hàng trực tiếp kết hợp giao nhanh.",
        "Trong lĩnh vực thương mại điện tử hiện đại, không thiếu những ví dụ thành công nhờ tận dụng tốt kênh bán hàng trực tiếp kết hợp giao nhanh.",
        "Trong lĩnh vực thương mại điện tử hiện đại, không có ví dụ thành công nào nhờ tận dụng kênh bán hàng trực tiếp kết hợp giao nhanh.",
    ),
    (
        "tu_vung_kep", "trung_binh",
        "Khi đọc lại những bức thư tay của các chiến sĩ gửi từ chiến trường năm xưa, thế hệ trẻ hôm nay cảm thấy xúc động và tự hào sâu sắc.",
        "Khi đọc lại những bức thư tay của các chiến sĩ gửi từ chiến trường năm xưa, thế hệ trẻ hôm nay không khỏi xúc động và tự hào sâu sắc.",
        "Khi đọc lại những bức thư tay của các chiến sĩ gửi từ chiến trường năm xưa, thế hệ trẻ hôm nay không cảm thấy xúc động hay tự hào.",
    ),
    (
        "tu_vung_kep", "trung_binh",
        "Nhờ kiên trì áp dụng quy trình kiểm soát dịch bệnh chặt chẽ, hợp tác xã chăn nuôi liên tục mở rộng quy mô đàn gia cầm sạch bệnh.",
        "Nhờ kiên trì áp dụng quy trình kiểm soát dịch bệnh chặt chẽ, hợp tác xã chăn nuôi không ngừng mở rộng quy mô đàn gia cầm sạch bệnh.",
        "Dù áp dụng quy trình kiểm soát dịch bệnh, hợp tác xã chăn nuôi đã ngừng mở rộng quy mô đàn gia cầm.",
    ),
    # --- Dài (10) ---
    (
        "tu_vung_kep", "dai",
        "Trong bối cảnh xu hướng tiêu dùng xanh đang lan rộng mạnh mẽ tại nhiều quốc gia phát triển, các doanh nghiệp dệt may Việt Nam liên tục cải tiến công nghệ nhuộm tiết kiệm nước và tái chế sợi vải.",
        "Trong bối cảnh xu hướng tiêu dùng xanh đang lan rộng mạnh mẽ tại nhiều quốc gia phát triển, các doanh nghiệp dệt may Việt Nam không ngừng cải tiến công nghệ nhuộm tiết kiệm nước và tái chế sợi vải.",
        "Trong bối cảnh xu hướng tiêu dùng xanh đang lan rộng tại nhiều quốc gia phát triển, các doanh nghiệp dệt may Việt Nam đã ngừng cải tiến công nghệ nhuộm tiết kiệm nước và tái chế sợi vải.",
    ),
    (
        "tu_vung_kep", "dai",
        "Khi chuyển đổi toàn bộ quy trình quản lý hồ sơ giấy truyền thống sang hệ thống lưu trữ số hóa tập trung, việc phát sinh một số lúng túng kỹ thuật ở giai đoạn đầu là điều chắc chắn xảy ra.",
        "Khi chuyển đổi toàn bộ quy trình quản lý hồ sơ giấy truyền thống sang hệ thống lưu trữ số hóa tập trung, việc phát sinh một số lúng túng kỹ thuật ở giai đoạn đầu là điều không tránh khỏi.",
        "Khi chuyển đổi toàn bộ quy trình quản lý hồ sơ giấy truyền thống sang hệ thống lưu trữ số hóa tập trung, hoàn toàn không phát sinh bất kỳ lúng túng kỹ thuật nào ở giai đoạn đầu.",
    ),
    (
        "tu_vung_kep", "dai",
        "Nhìn vào bức tranh khởi nghiệp đổi mới sáng tạo tại các đô thị lớn suốt thập kỷ qua, có rất nhiều nhóm sáng lập trẻ đã vươn ra thị trường khu vực bằng những sản phẩm phần mềm giàu tính ứng dụng.",
        "Nhìn vào bức tranh khởi nghiệp đổi mới sáng tạo tại các đô thị lớn suốt thập kỷ qua, không thiếu những nhóm sáng lập trẻ đã vươn ra thị trường khu vực bằng các sản phẩm phần mềm giàu tính ứng dụng.",
        "Nhìn vào bức tranh khởi nghiệp đổi mới sáng tạo tại các đô thị lớn suốt thập kỷ qua, hầu như không có nhóm sáng lập trẻ nào vươn ra thị trường khu vực bằng sản phẩm phần mềm.",
    ),
    (
        "tu_vung_kep", "dai",
        "Khi chứng kiến tốc độ hồi phục ấn tượng của lượng khách quốc tế đến các tỉnh miền Trung ngay sau đợt quảng bá du lịch mùa hè, nhiều chuyên gia kinh tế cảm thấy lạc quan về triển vọng ngành dịch vụ.",
        "Khi chứng kiến tốc độ hồi phục ấn tượng của lượng khách quốc tế đến các tỉnh miền Trung ngay sau đợt quảng bá du lịch mùa hè, nhiều chuyên gia kinh tế không khỏi lạc quan về triển vọng ngành dịch vụ.",
        "Khi chứng kiến tốc độ hồi phục của lượng khách quốc tế đến các tỉnh miền Trung sau đợt quảng bá du lịch mùa hè, các chuyên gia kinh tế không hề lạc quan về triển vọng ngành dịch vụ.",
    ),
    (
        "tu_vung_kep", "dai",
        "Trong suốt hai mươi năm gắn bó với công tác khám chữa bệnh thiện nguyện tại các xã vùng cao biên giới, đoàn bác sĩ tình nguyện luôn sẵn lòng nhận lời tham gia mọi đợt hỗ trợ khẩn cấp sau thiên tai.",
        "Trong suốt hai mươi năm gắn bó với công tác khám chữa bệnh thiện nguyện tại các xã vùng cao biên giới, đoàn bác sĩ tình nguyện chưa từng từ chối tham gia bất kỳ đợt hỗ trợ khẩn cấp nào sau thiên tai.",
        "Trong suốt hai mươi năm gắn bó với công tác khám chữa bệnh tại các xã vùng cao biên giới, đoàn bác sĩ tình nguyện đã nhiều lần từ chối tham gia các đợt hỗ trợ khẩn cấp sau thiên tai.",
    ),
    (
        "tu_vung_kep", "dai",
        "Để đáp ứng tiêu chuẩn ngày càng cao của độc giả trẻ ưa chuộng trải nghiệm tương tác trực quan, các tòa soạn báo điện tử đang liên tục thử nghiệm định dạng bài viết đa phương tiện kết hợp đồ họa dữ liệu.",
        "Để đáp ứng tiêu chuẩn ngày càng cao của độc giả trẻ ưa chuộng trải nghiệm tương tác trực quan, các tòa soạn báo điện tử không ngừng thử nghiệm định dạng bài viết đa phương tiện kết hợp đồ họa dữ liệu.",
        "Trước nhu cầu của độc giả trẻ ưa chuộng trải nghiệm tương tác trực quan, các tòa soạn báo điện tử đã ngừng thử nghiệm định dạng bài viết đa phương tiện kết hợp đồ họa dữ liệu.",
    ),
    (
        "tu_vung_kep", "dai",
        "Khi tổ chức một sự kiện thể thao cộng đồng ngoài trời với quy mô hơn mười nghìn vận động viên tham gia cùng lúc, những thay đổi đột ngột về thời tiết có thể dẫn tới điều chỉnh lịch xuất phát là điều khó tránh.",
        "Khi tổ chức một sự kiện thể thao cộng đồng ngoài trời với quy mô hơn mười nghìn vận động viên tham gia cùng lúc, việc phải điều chỉnh lịch xuất phát do thời tiết đột ngột là điều không tránh khỏi.",
        "Khi tổ chức một sự kiện thể thao cộng đồng ngoài trời với hơn mười nghìn vận động viên tham gia, việc điều chỉnh lịch xuất phát do thời tiết là điều không bao giờ xảy ra.",
    ),
    (
        "tu_vung_kep", "dai",
        "Trong lịch sử phát triển của nền âm nhạc dân gian Việt Nam trải dài từ Bắc vào Nam, có rất nhiều làn điệu cổ truyền mang đậm hơi thở sinh hoạt lao động và đời sống tinh thần của từng vùng miền.",
        "Trong lịch sử phát triển của nền âm nhạc dân gian Việt Nam trải dài từ Bắc vào Nam, không thiếu những làn điệu cổ truyền mang đậm hơi thở sinh hoạt lao động và đời sống tinh thần của từng vùng miền.",
        "Trong lịch sử phát triển của nền âm nhạc dân gian Việt Nam từ Bắc vào Nam, rất thiếu những làn điệu cổ truyền mang hơi thở sinh hoạt lao động của từng vùng miền.",
    ),
    (
        "tu_vung_kep", "dai",
        "Sau khi xem xong bản báo cáo tổng kết lượng rác thải tái chế tăng gấp ba lần chỉ sau sáu tháng triển khai phân loại tại nguồn, ban quản lý khu đô thị cảm thấy phấn khởi và quyết định nhân rộng mô hình.",
        "Sau khi xem xong bản báo cáo tổng kết lượng rác thải tái chế tăng gấp ba lần chỉ sau sáu tháng triển khai phân loại tại nguồn, ban quản lý khu đô thị không khỏi phấn khởi và quyết định nhân rộng mô hình.",
        "Sau khi xem bản báo cáo tổng kết lượng rác thải tái chế tăng gấp ba lần sau sáu tháng phân loại tại nguồn, ban quản lý khu đô thị không hề phấn khởi và từ chối nhân rộng mô hình.",
    ),
    (
        "tu_vung_kep", "dai",
        "Với mục tiêu xây dựng đội ngũ nghiên cứu trí tuệ nhân tạo đủ năng lực cạnh tranh quốc tế, các phòng thí nghiệm trọng điểm tại đại học lớn đang liên tục thu hút nhân tài và mở rộng kho học liệu mở.",
        "Với mục tiêu xây dựng đội ngũ nghiên cứu trí tuệ nhân tạo đủ năng lực cạnh tranh quốc tế, các phòng thí nghiệm trọng điểm tại đại học lớn không ngừng thu hút nhân tài và mở rộng kho học liệu mở.",
        "Trước mục tiêu xây dựng đội ngũ nghiên cứu trí tuệ nhân tạo cạnh tranh quốc tế, các phòng thí nghiệm trọng điểm tại đại học lớn đã dừng thu hút nhân tài và ngừng mở rộng kho học liệu mở.",
    ),
]


def build_and_save(seed: int = 42) -> dict[str, Any]:
    """Chia 180 ngữ cảnh theo cấu trúc & bậc độ dài -> xuất train/dev/test (0% rò rỉ)."""
    rng = random.Random(seed)
    OUT_RAW_DIR.mkdir(parents=True, exist_ok=True)

    # Nhóm theo (cấu_trúc, bậc_độ_dài): 6 x 3 = 18 ô, mỗi ô có đúng 10 ngữ cảnh.
    # Chia đều từng ô: 7 train (trừ 1 ô? Để chính xác 20/4/6 mỗi nhóm cấu trúc:
    # Trong mỗi nhóm 30 ngữ cảnh gồm 10 ngắn / 10 TB / 10 dài:
    # - Chọn đúng 6 test = 2 ngắn + 2 TB + 2 dài
    # - Chọn đúng 4 dev  = 1 ngắn + 2 TB + 1 dài (hoặc xoay vòng để tổng 6 nhóm = 8 ngắn / 8 TB / 8 dài!)
    # - Còn lại 20 train = 7/6/7 (xoay vòng để tổng 6 nhóm = 40 ngắn / 40 TB / 40 dài!)
    by_group_tier: dict[tuple[str, str], list[tuple[str, str, str, str, str]]] = {}
    for item in TRIPLETS:
        by_group_tier.setdefault((item[0], item[1]), []).append(item)

    groups = [
        "khong_the_khong",
        "khong_phai_khong",
        "khong_ai_khong",
        "khong_bao_gio_khong",
        "khong_co_gi_khong",
        "tu_vung_kep",
    ]
    tiers = ["ngan", "trung_binh", "dai"]

    # Xoay vòng phân bổ dev (1,1,2 / 1,2,1 / 2,1,1) để tổng 6 nhóm:
    # - train: đúng 40 ngắn, 40 TB, 40 dài (= 120 ngữ cảnh = 240 cặp)
    # - dev:   đúng  8 ngắn,  8 TB,  8 dài (=  24 ngữ cảnh =  48 cặp)
    # - test:  đúng 12 ngắn, 12 TB, 12 dài (=  36 ngữ cảnh =  72 cặp)
    dev_patterns = [
        {"ngan": 2, "trung_binh": 1, "dai": 1},
        {"ngan": 1, "trung_binh": 2, "dai": 1},
        {"ngan": 1, "trung_binh": 1, "dai": 2},
    ]

    split_triplets: dict[str, list[tuple[str, str, str, str, str]]] = {"train": [], "dev": [], "test": []}
    for g_idx, g in enumerate(groups):
        dev_quota = dev_patterns[g_idx % 3]
        for t in tiers:
            pool = list(by_group_tier[(g, t)])
            assert len(pool) == 10, f"Ô ({g}, {t}) phải có đúng 10 ngữ cảnh, hiện có {len(pool)}"
            rng.shuffle(pool)
            n_test = 2
            n_dev = dev_quota[t]
            split_triplets["test"].extend(pool[:n_test])
            split_triplets["dev"].extend(pool[n_test : n_test + n_dev])
            split_triplets["train"].extend(pool[n_test + n_dev :])

    splits_records: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "test": []}
    for sp_name, items in split_triplets.items():
        records: list[dict[str, Any]] = []
        for idx, (grp, tier, sent_a, sent_b, sent_c) in enumerate(items):
            a = clean_text(sent_a)
            b = clean_text(sent_b)
            c = clean_text(sent_c)

            # Đảo vị trí (s1, s2) luân phiên 50/50 để câu phủ định kép không luôn cố định ở s2
            if idx % 2 == 0:
                pos_s1, pos_s2 = a, b
                neg_s1, neg_s2 = b, c
            else:
                pos_s1, pos_s2 = b, a
                neg_s1, neg_s2 = c, b

            base_hash = hashlib.md5(f"{grp}|{tier}|{a}|{b}".encode("utf-8")).hexdigest()[:10]
            records.append(
                {
                    "id": f"ai_dneg_{sp_name}_{base_hash}_pos",
                    "sentence1": pos_s1,
                    "sentence2": pos_s2,
                    "label": 1,
                    "type": "ai__double_neg_pos",
                    "source": "AI_DoubleNeg",
                    "jac_score": jaccard_pct(pos_s1, pos_s2),
                    "double_neg_group": grp,
                    "length_tier": tier,
                }
            )
            records.append(
                {
                    "id": f"ai_dneg_{sp_name}_{base_hash}_neg",
                    "sentence1": neg_s1,
                    "sentence2": neg_s2,
                    "label": 0,
                    "type": "ai__double_neg_neg",
                    "source": "AI_DoubleNeg",
                    "jac_score": jaccard_pct(neg_s1, neg_s2),
                    "double_neg_group": grp,
                    "length_tier": tier,
                }
            )

        rng.shuffle(records)
        splits_records[sp_name] = records
        (OUT_RAW_DIR / f"double_neg_{sp_name}.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # Kiểm định toàn diện: cân bằng nhãn, cấu trúc, bậc độ dài, min/mean/max từ, 0% rò rỉ
    sent_sets = {
        sp: {clean_text(r["sentence1"]).lower() for r in recs}
        | {clean_text(r["sentence2"]).lower() for r in recs}
        for sp, recs in splits_records.items()
    }
    leakage = {
        "train_dev_sentences": len(sent_sets["train"] & sent_sets["dev"]),
        "train_test_sentences": len(sent_sets["train"] & sent_sets["test"]),
        "dev_test_sentences": len(sent_sets["dev"] & sent_sets["test"]),
    }

    report: dict[str, Any] = {"seed": seed, "tong_ngu_canh": len(TRIPLETS), "kiem_tra_ro_ri_cau_don": leakage, "splits": {}}
    for sp, recs in splits_records.items():
        w_all = [word_count(r["sentence1"]) for r in recs] + [word_count(r["sentence2"]) for r in recs]
        w_pair = [word_count(r["sentence1"]) + word_count(r["sentence2"]) for r in recs]
        report["splits"][sp] = {
            "tong_cap": len(recs),
            "theo_nhan": dict(sorted(Counter(r["label"] for r in recs).items())),
            "theo_cau_truc": dict(sorted(Counter(r["double_neg_group"] for r in recs).items())),
            "theo_bac_do_dai": dict(sorted(Counter(r["length_tier"] for r in recs).items())),
            "so_tu_cau_don": {
                "min": int(min(w_all)),
                "mean": round(float(np.mean(w_all)), 2),
                "median": round(float(np.median(w_all)), 1),
                "max": int(max(w_all)),
            },
            "so_tu_cap_cau": {
                "min": int(min(w_pair)),
                "mean": round(float(np.mean(w_pair)), 2),
                "max": int(max(w_pair)),
            },
        }

    (OUT_RAW_DIR / "thong_ke_phu_dinh_kep.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    summary = build_and_save(seed=42)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
