# -*- coding: utf-8 -*-
"""ACE — Agentic Context Engineering cho ViNumQA (nấc 5 của lộ trình).

ACE không đổi trọng số. Nó học một **playbook** — danh sách bullet chiến lược rút ra
từ chính lỗi của model trên tập train — rồi **truy hồi top-k bullet liên quan cho từng
câu hỏi** và chèn vào prompt lúc inference.

Nguồn tham chiếu lịch sử là notebook ACE cho FinQA tiếng Anh, được mô tả trong
``docs/references.md``. Các điều chỉnh cho ViNumQA được ghi trong từng module:
bỏ ``const_*``,
``table_*`` đọc theo nhãn hàng, và embedding đa ngữ.
"""
from . import clusters, playbook, reflector, trainer

__all__ = ["clusters", "playbook", "reflector", "trainer"]
