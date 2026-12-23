"""Kiểm tra liên kết tài liệu và đối chiếu kết quả đã lưu với dữ liệu gốc.

    python tools/audit_repository.py

Chỉ đọc dữ liệu, không cần mô hình hoặc GPU và không ghi lại kết quả thí nghiệm.
"""
from __future__ import annotations

import csv
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def audit_repository() -> list[str]:
    from vinumqa import data, dsl, pipeline, stats

    errors = []
    documents = sorted(ROOT.glob('README*.md')) + [
        p for folder in ('docs', 'data', 'results', 'notebooks', 'vinumqa')
        for p in (ROOT / folder).rglob('*.md')]
    for path in documents:
        source = path.read_text(encoding='utf-8')
        partner_name = path.name[:-6] + '.md' if path.name.endswith('.vi.md') else path.stem + '.vi.md'
        if not path.with_name(partner_name).is_file() or f']({partner_name})' not in source:
            errors.append(f'{path.relative_to(ROOT)}: thiếu bản dịch hoặc liên kết chuyển ngôn ngữ')
        for link in re.findall(r'!?\[[^\]]*\]\(([^\s)]+)\)', source):
            parsed = urlsplit(link)
            if parsed.scheme or parsed.netloc or not parsed.path:
                continue
            target = path.parent / unquote(parsed.path)
            if not target.exists():
                errors.append(f'{path.relative_to(ROOT)}: liên kết hỏng {link}')

    notebooks = sorted((ROOT / 'notebooks').glob('*.ipynb'))
    if [p.name[:2] for p in notebooks] != [f'{i:02}' for i in range(10)]:
        errors.append('Notebook phải được đánh số liên tục từ 00 đến 09.')
    for path in notebooks:
        nb = json.loads(path.read_text(encoding='utf-8'))
        source = '\n'.join(''.join(c['source']) for c in nb['cells'])
        if not ''.join(nb['cells'][0]['source']).startswith(f'# {path.name[:2]} '):
            errors.append(f'{path.name}: tiêu đề không khớp số thứ tự')
        prefix = 'https://colab.research.google.com/github/ThanhDatVN/vinumqa-numerical-reasoning/blob/main/notebooks/'
        for name in re.findall(re.escape(prefix) + r'([\w]+\.ipynb)', source):
            if not (ROOT / 'notebooks' / name).is_file():
                errors.append(f'{path.name}: liên kết Colab hỏng {name}')

    samples = data.load_all(str(ROOT / 'data'))['test']
    ids = [s['id'] for s in samples]
    stages, metadata = {}, {}
    for path in sorted((ROOT / 'results/stages').glob('*.jsonl')):
        stage = path.stem
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()
                if line.strip()]
        meta_path = path.with_name(stage + '_meta.json')
        if not meta_path.is_file():
            errors.append(f'{stage}: thiếu metadata')
            continue
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        if meta.get('stage') != stage:
            errors.append(f'{stage}: tên trong metadata không khớp tên file')
        stages[stage], metadata[stage] = rows, meta
        if [r['id'] for r in rows] != ids:
            errors.append(f'{stage}: thiếu mẫu, thừa mẫu hoặc lệch thứ tự test')
            continue
        summary = pipeline.summarize(rows, stage)
        for key in ('n', 'EA', 'PA_strict', 'PA_loose', 'no_program', 'exec_none'):
            if abs(summary[key] - meta['metrics'][key]) > 1e-10:
                errors.append(f'{stage}: metadata lệch chỉ số {key}')
        for row, sample in zip(rows, samples):
            gold = sample['qa']
            if row['gold_program'] != gold['program'] or str(row['gold_answer']) != str(gold['exe_ans']):
                errors.append(f'{stage}/{row["id"]}: nhãn không khớp dữ liệu test')
            value = dsl.execute_program(row['final_program'], sample['table'])
            actual = (dsl.check_ea(value, gold['exe_ans']),
                      *dsl.check_pa(row['final_program'], gold['program']))
            saved = (row['ea'], row['pa_strict'], row['pa_loose'])
            if actual != saved:
                errors.append(f'{stage}/{row["id"]}: cờ chấm lệch khi thực thi lại')

    if not stages:
        errors.append('Không tìm thấy kết quả từng mẫu trong results/stages/.')
    for path in sorted((ROOT / 'results').glob('metrics*.csv')):
        with path.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                stage = row['nac']
                if stage not in metadata:
                    errors.append(f'{path.name}: cấu hình không tồn tại {stage}')
                    continue
                for key in ('EA', 'PA_strict', 'PA_loose', 'no_program', 'exec_none'):
                    if abs(float(row[key]) - 100 * metadata[stage]['metrics'][key]) > 0.0051:
                        errors.append(f'{path.name}/{stage}: lệch {key}')
    # Một số dòng CSV so biến thể tính lại trên CPU, không có file stage riêng.
    derived_pairs = {}
    sampled = {}
    for stage in ('08_self_consistency', '09_example_retrieval'):
        if stage not in stages:
            continue
        count = max(r.get('k_da_sinh') or 1 for r in stages[stage])
        sampled[stage, 1] = pipeline.tu_nhat_quan(stages[stage], samples, 1)
        sampled[stage, count] = pipeline.tu_nhat_quan(stages[stage], samples, count)
        derived_pairs[f'self-consistency k=1→{count} [{stage}]'] = (
            sampled[stage, 1], sampled[stage, count])
    for count in (1, 5):
        if all((stage, count) in sampled for stage in ('08_self_consistency', '09_example_retrieval')):
            derived_pairs[f'ví dụ truy hồi (k={count})'] = (
                sampled['08_self_consistency', count], sampled['09_example_retrieval', count])
    if '02_engineered_prompt' in stages and ('08_self_consistency', 1) in sampled:
        derived_pairs['nhiệt độ 0.1 → cao (k=1, cùng prompt)'] = (
            stages['02_engineered_prompt'], sampled['08_self_consistency', 1])
    gated = {}
    pairs = 0
    reported_pairs = set()
    for path in sorted((ROOT / 'results').glob('statistical_tests*.csv')):
        with path.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                pairs += 1
                base, variant, key = row['base'], row['variant'], row['chi_so']
                reported_pairs.add((base, variant, key))
                if base == 'trước' and variant == 'sau':
                    pair = derived_pairs.get(row['so_sanh'])
                elif base in stages and variant.endswith('_gated'):
                    if base not in gated:
                        gated[base] = pipeline.ap_cong_buoc2(stages[base], samples)
                    pair = stages[base], gated[base]
                elif base in stages and variant in stages:
                    pair = stages[base], stages[variant]
                else:
                    pair = None
                if pair is None:
                    errors.append(f'{path.name}: thiếu cấu hình của cặp {base} → {variant}')
                    continue
                a = [bool(r[key]) for r in pair[0]]
                b = [bool(r[key]) for r in pair[1]]
                result = stats.mcnemar_exact(a, b)
                delta = (sum(b) - sum(a)) / len(a)
                if (result['b'] != int(row['b']) or result['c'] != int(row['c'])
                        or abs(result['p_value'] - float(row['p_value'])) > 0.0000051
                        or abs(delta - float(row['delta'])) > 0.000051):
                    errors.append(f'{path.name}: kiểm định lệch {base} → {variant} [{key}]')

    # Chặn hồi quy dùng dòng liền kề làm mốc ở các chỗ rẽ nhánh, hoặc bỏ sót bộ chọn.
    expected_parents = {
        '04_self_evaluation': '02_engineered_prompt',
        '06_prompt_ace': '02_engineered_prompt',
        '08_self_consistency': '02_engineered_prompt',
        '10_candidate_selection': '09_example_retrieval',
    }
    report = json.loads((ROOT / 'notebooks/09_final_report.ipynb').read_text(encoding='utf-8'))
    parents = {}
    for cell in report['cells']:
        code = ''.join(cell['source'])
        if cell['cell_type'] != 'code' or 'CHA = {' not in code:
            continue
        for node in ast.parse(code).body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'CHA'
                                                   for t in node.targets):
                parents = ast.literal_eval(node.value)
    for child, parent in expected_parents.items():
        if child not in parents or parents[child][0] != parent:
            errors.append(f'Notebook báo cáo: sai cấu hình cha của {child}')
        if child in stages and parent in stages:
            for key in ('ea', 'pa_strict'):
                if (parent, child, key) not in reported_pairs:
                    errors.append(f'CSV báo cáo: thiếu phép so {parent} → {child} [{key}]')

    # Hai README phải báo cùng chỉ số và hiệu số so với đúng cấu hình cha.
    for document in ROOT.glob('README*.md'):
        for line in document.read_text(encoding='utf-8').splitlines():
            if not line.startswith('|'):
                continue
            columns = [value.strip().strip('*').strip('`') for value in line.strip('|').split('|')]
            if len(columns) != 6 or columns[0] not in metadata:
                continue
            stage, parent = columns[0], columns[2]
            metrics = metadata[stage]['metrics']
            for column, key in ((3, 'EA'), (4, 'PA_strict')):
                if abs(float(columns[column].replace(',', '.')) - metrics[key] * 100) > 0.0051:
                    errors.append(f'{document.name}: số liệu {key} không khớp {stage}')
            if parent in metadata:
                if stage not in parents or parents[stage][0] != parent:
                    errors.append(f'{document.name}: mốc so sánh không khớp {stage}')
                delta = (metrics['EA'] - metadata[parent]['metrics']['EA']) * 100
                if abs(float(columns[5].replace(',', '.').replace('−', '-')) - delta) > 0.0051:
                    errors.append(f'{document.name}: hiệu số EA không khớp {stage}')

    from vinumqa.stages import STAGE_ALIASES
    naming = json.loads((ROOT / 'results/stage_names.json').read_text(encoding='utf-8'))
    if {old: info['canonical'] for old, info in naming['stages'].items()} != STAGE_ALIASES:
        errors.append('Bảng tên cấu hình không khớp bộ nạp dữ liệu.')
    for old, info in naming['stages'].items():
        prediction = ROOT / 'results/stages' / (info['canonical'] + '.jsonl')
        if not prediction.is_file() or hashlib.sha256(prediction.read_bytes()).hexdigest() != info['prediction_sha256']:
            errors.append(f'Dự đoán thay đổi khi đổi tên cấu hình {old}.')

    provenance_path = ROOT / 'results/report_metadata.json'
    if not provenance_path.is_file():
        errors.append('Thiếu results/report_metadata.json của báo cáo hiện tại.')
    else:
        provenance = json.loads(provenance_path.read_text(encoding='utf-8'))
        for section, folder in (('input_sha256', ROOT / 'results/stages'),
                                ('source_sha256', ROOT)):
            for name, digest in provenance[section].items():
                path = folder / name
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    errors.append(f'Hồ sơ báo cáo lệch {section}: {name}')

    print(f'   {len(documents)} tài liệu · {len(notebooks)} notebook · '
          f'{len(stages)} cấu hình × {len(samples)} mẫu · {pairs} dòng kiểm định')
    return errors


def main() -> int:
    errors = audit_repository()
    for error in errors:
        print('   •', error)
    print('   ✅ Hồ sơ nhất quán' if not errors else f'   ⛔ {len(errors)} vấn đề')
    return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())
