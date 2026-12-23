"""Tên cấu hình chuẩn và khả năng đọc lại kết quả dùng tên lịch sử."""
from pathlib import Path

STAGE_ALIASES = {
    "01_basic": "01_basic_prompt",
    "02_prompt_eng": "02_engineered_prompt",
    "03_sft": "03_sft",
    "04_selfeval_base": "04_self_evaluation",
    "04_selfeval_base_moi": "04_self_evaluation_sampling",
    "05_ace_base": "05_ace",
    "05_ace_random_base": "05_ace_random_control",
    "05c_ace_basic_base": "05_basic_ace",
    "05c_ace_basic_random_base": "05_basic_ace_random_control",
    "06_comb_E_A": "06_prompt_ace",
    "08_tu_nhat_quan": "08_self_consistency",
    "09_vidu_dong": "09_example_retrieval",
    "10_bo_chon": "10_candidate_selection",
}

ACE_TAG_ALIASES = {"ace_base": "ace_engineered", "ace_basic_base": "ace_basic"}

__all__ = ["STAGE_ALIASES", "canonical_stage_name", "resolve_stage_path",
           "canonical_ace_tag", "resolve_ace_path"]


def canonical_stage_name(name: str) -> str:
    """Đổi định danh lịch sử sang tên chuẩn; tên chưa đăng ký được giữ nguyên."""
    return STAGE_ALIASES.get(name, name)


def resolve_stage_path(directory, stage: str, kind="jsonl") -> str:
    """Ưu tiên file chuẩn; chỉ đọc tên cũ nếu file chuẩn chưa có.

    Hàm dành cho đọc dữ liệu. Các notebook luôn ghi bằng tên chuẩn.
    """
    suffix = {"jsonl": ".jsonl", "meta": "_meta.json"}[kind]
    canonical = canonical_stage_name(stage)
    names = [canonical] + [old for old, new in STAGE_ALIASES.items()
                           if new == canonical and old != canonical]
    for name in names:
        candidate = Path(directory) / (name + suffix)
        if candidate.is_file():
            return str(candidate)
    return str(Path(directory) / (canonical + suffix))


def canonical_ace_tag(tag: str) -> str:
    """Chuẩn hóa tag của playbook và checkpoint ACE cũ."""
    return ACE_TAG_ALIASES.get(tag, tag)


def resolve_ace_path(directory, tag: str, kind="playbook") -> str:
    """Đọc playbook/checkpoint cũ mà vẫn ưu tiên tên chuẩn; không ghi file."""
    suffix = {"playbook": ".txt", "progress": ".json"}[kind]
    canonical = canonical_ace_tag(tag)
    names = [canonical] + [old for old, new in ACE_TAG_ALIASES.items()
                           if new == canonical]
    for name in names:
        candidate = Path(directory) / f"{kind}_{name}{suffix}"
        if candidate.is_file():
            return str(candidate)
    return str(Path(directory) / f"{kind}_{canonical}{suffix}")
