# -*- coding: utf-8 -*-
"""ViNumQA — suy luận số học trên báo cáo tài chính tiếng Việt với Qwen3-8B.

Lõi dùng chung cho mười notebook 00–09: kiểm tra dữ liệu, prompt cơ bản,
thiết kế prompt, SFT, tự đánh giá, ACE, ma trận tổ hợp 2×2, lấy mẫu và truy hồi,
chọn ứng viên, báo cáo. Xem ``notebooks/README.md`` để đối chiếu cấu hình đầu ra.

Bố cục
------
========================  =====================================================
``dsl``                   Executor DSL + chấm PA/EA (đã đối chiếu nhãn vàng)
``data``                  Nạp ViNumQA, tách nguồn, audit nhiễu nhãn
``prompts``               Thang prompt lồng nhau: basic ⊂ no_fewshot ⊂ engineered
``pipeline``              ``run_pipeline`` dùng chung cho mọi nấc
``fewshot``               Truy hồi ví dụ từ train theo BM25
``sft``                   Dựng dữ liệu SFT (rejection sampling) + cấu hình LoRA
``stats``                 McNemar theo cặp + bootstrap CI
``io_utils``              Ghi artifact, chấm lại dự đoán đã lưu
``ace``                   Playbook, truy hồi, Reflector, vòng lặp ACE
========================  =====================================================

Phần cần GPU nhận ``generate_fn`` **tiêm từ ngoài vào**, nên toàn bộ package test
được trên CPU mà không cần model.
"""

__version__ = "2.0.0"

from . import data, dsl, fewshot, io_utils, pipeline, prompts, sft, stats

__all__ = ["dsl", "data", "prompts", "pipeline", "fewshot", "sft", "stats", "io_utils",
           "ace", "__version__"]
