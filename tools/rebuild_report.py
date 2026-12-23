"""Dựng báo cáo CPU từ các dự đoán đã lưu, giữ nguyên đầu vào.

    python tools/rebuild_report.py --source results/stages --output outputs/report

Chạy các ô phân tích của notebook 09 bằng môi trường Python hiện tại. Bỏ ô cài gói;
không tải mô hình, gọi API hoặc ghi cấu hình vào thư mục người dùng.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import shutil
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'notebooks/09_final_report.ipynb'


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rebuild_report(source: Path, output: Path) -> None:
    source, output = source.resolve(), output.resolve()
    if not source.is_dir() or not list(source.glob('*.jsonl')):
        raise ValueError(f'Không tìm thấy các file cấu hình JSONL tại {source}')
    nb = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    log = io.StringIO()
    count = 0
    with tempfile.TemporaryDirectory(prefix='vinumqa-report-') as temporary:
        work = Path(temporary)
        shutil.copytree(source, work / 'stages')
        try:
            with redirect_stdout(log), redirect_stderr(log), \
                    patch.dict(os.environ, {'VINUMQA_OUTPUT_DIR': str(work),
                                            'VINUMQA_CONFIG_PATH': str(work / 'paths.json'),
                                            'MPLBACKEND': 'Agg'}), \
                    patch('matplotlib.pyplot.show'):
                namespace = {'__name__': '__main__'}
                for index, cell in enumerate(nb['cells']):
                    if cell['cell_type'] != 'code':
                        continue
                    code = ''.join(cell['source'])
                    if '!pip' in code or '%pip' in code:
                        continue
                    code = code.replace('REPO_DIR = ""', f'REPO_DIR = {str(ROOT)!r}')
                    exec(compile(code, f'09-report#{index}', 'exec'), namespace)
                    count += 1
        except Exception:
            print(log.getvalue())
            raise

        # Sao chép sau khi mọi ô chạy xong để tránh xuất bản một phần báo cáo lỗi.
        exports = {name: next(work.glob(pattern)) for name, pattern in (
            ('metrics.csv', 'metrics_*.csv'),
            ('statistical_tests.csv', 'statistical_tests_*.csv'),
            ('report.png', 'report_*.png'))}
        code_files = sorted((ROOT / 'vinumqa').rglob('*.py')) + [NOTEBOOK, Path(__file__).resolve()]
        provenance = {
            'generated_at_utc': datetime.now(timezone.utc).isoformat(),
            'notebook': str(NOTEBOOK.relative_to(ROOT).as_posix()),
            'code_cells_executed': count,
            'python': platform.python_version(),
            'packages': {name: importlib.metadata.version(name)
                         for name in ('numpy', 'pandas', 'matplotlib')},
            'source_sha256': {path.relative_to(ROOT).as_posix(): _digest(path) for path in code_files},
            'input_sha256': {path.name: _digest(path) for path in sorted(source.iterdir())
                             if path.suffix in ('.json', '.jsonl')},
        }
        output.mkdir(parents=True, exist_ok=True)
        for name, path in exports.items():
            shutil.copyfile(path, output / name)
        (output / 'report_metadata.json').write_text(
            json.dumps(provenance, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8', newline='\n')
    print(f'Đã chạy {count} ô CPU; báo cáo ghi tại {output}')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', type=Path, default=ROOT / 'results/stages')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/report')
    args = parser.parse_args()
    rebuild_report(args.source, args.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
