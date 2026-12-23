"""Đọc kết quả trên Drive cũ sau khi chuẩn hóa tên cấu hình."""
import json
from pathlib import Path

import pytest

from vinumqa.stages import canonical_ace_tag, resolve_ace_path, resolve_stage_path


@pytest.mark.parametrize('legacy,canonical', [
    ('08_tu_nhat_quan', '08_self_consistency'),
    ('09_vidu_dong', '09_example_retrieval'),
    ('10_bo_chon', '10_candidate_selection'),
])
@pytest.mark.parametrize('kind,suffix', [('jsonl', '.jsonl'), ('meta', '_meta.json')])
def test_existing_drive_results_remain_readable(tmp_path, legacy, canonical, kind, suffix):
    original = tmp_path / (legacy + suffix)
    original.write_text(json.dumps({'id': 'original-run', 'ea': True}), encoding='utf-8')
    resolved = Path(resolve_stage_path(tmp_path, canonical, kind))
    assert json.loads(resolved.read_text(encoding='utf-8'))['id'] == 'original-run'
    assert sorted(p.name for p in tmp_path.iterdir()) == [original.name]


def test_current_result_takes_precedence_over_legacy_result(tmp_path):
    (tmp_path / '10_bo_chon.jsonl').write_text('old', encoding='utf-8')
    (tmp_path / '10_candidate_selection.jsonl').write_text('new', encoding='utf-8')
    resolved = Path(resolve_stage_path(tmp_path, '10_bo_chon'))
    assert resolved.read_text(encoding='utf-8') == 'new'


def test_missing_result_resolves_to_current_output_name(tmp_path):
    assert Path(resolve_stage_path(tmp_path, '09_vidu_dong')).name == '09_example_retrieval.jsonl'
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('legacy,canonical', [
    ('ace_base', 'ace_engineered'), ('ace_basic_base', 'ace_basic'),
])
@pytest.mark.parametrize('kind,suffix', [('playbook', '.txt'), ('progress', '.json')])
def test_legacy_ace_artifacts_remain_readable(tmp_path, legacy, canonical, kind, suffix):
    original = tmp_path / f'{kind}_{legacy}{suffix}'
    original.write_text('saved-artifact', encoding='utf-8')
    resolved = Path(resolve_ace_path(tmp_path, canonical, kind))
    assert resolved.read_text(encoding='utf-8') == 'saved-artifact'
    assert canonical_ace_tag(legacy) == canonical
    assert sorted(p.name for p in tmp_path.iterdir()) == [original.name]


def test_current_ace_checkpoint_takes_precedence(tmp_path):
    (tmp_path / 'progress_ace_base.json').write_text('old', encoding='utf-8')
    (tmp_path / 'progress_ace_engineered.json').write_text('new', encoding='utf-8')
    resolved = Path(resolve_ace_path(tmp_path, 'ace_base', 'progress'))
    assert resolved.read_text(encoding='utf-8') == 'new'


def test_missing_ace_artifact_resolves_to_current_output_name(tmp_path):
    assert Path(resolve_ace_path(tmp_path, 'ace_base')).name == 'playbook_ace_engineered.txt'
    assert not list(tmp_path.iterdir())
