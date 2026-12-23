# -*- coding: utf-8 -*-
"""Dựng bộ hình cho tài liệu từ kết quả đã lưu.

    python tools/generate_figures.py [--source results/stages] [--output docs/figures]

Đọc thẳng file nấc (`*.jsonl` + `*_meta.json`) và tính lại mọi con số, nên hình luôn
khớp số trong tài liệu. Không cần GPU.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, GOC)
LANGUAGE = "vi"


def _text(vi, en):
    """Chọn ngôn ngữ nhãn hình, giữ nguyên số liệu và định danh cấu hình."""
    return en if LANGUAGE == "en" else vi

# Bảng màu dịu, phân biệt được cả khi in đen trắng nhờ khác độ đậm.
XANH, XAM, DO, CAM, TIM = "#2f6f9f", "#b0b7bd", "#a63d40", "#d9a441", "#6b5b95"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "legend.frameon": False, "figure.autolayout": False,
})


def nap(nguon):
    nac, meta = {}, {}
    for f in sorted(os.listdir(nguon)):
        if not f.endswith(".jsonl"):
            continue
        t = f[:-6]
        with open(os.path.join(nguon, f), encoding="utf-8") as stream:
            nac[t] = [json.loads(line) for line in stream if line.strip()]
        mp = os.path.join(nguon, f"{t}_meta.json")
        if os.path.exists(mp):
            with open(mp, encoding="utf-8") as stream:
                meta[t] = json.load(stream)
    return nac, meta


def mcnemar(x, y, key="ea"):
    """Trả (Δ điểm, hỏng, sửa, ngưỡng xấp xỉ 95 %), sau khi kiểm thứ tự mẫu."""
    if not x or [r['id'] for r in x] != [r['id'] for r in y]:
        raise ValueError('Hai cấu hình phải có cùng mẫu và cùng thứ tự.')
    n = len(x)
    b = sum(1 for p, q in zip(x, y) if p[key] and not q[key])
    c = sum(1 for p, q in zip(x, y) if q[key] and not p[key])
    ng = 1.96 * math.sqrt(b + c) / n * 100 if b + c else 0.0
    return (c - b) / n * 100, b, c, ng


def _ghi(fig, ra, ten):
    p = os.path.join(ra, ten)
    fig.savefig(p)
    plt.close(fig)
    print(f"  {p}")


# ═══════════════════════════════ 1. thang bậc ═══════════════════════════════
def hinh_thang_bac(nac, meta, ra):
    thu_tu = ["01_basic_prompt", "02_engineered_prompt", "03_sft", "04_self_evaluation", "05_ace",
              "06_prompt_ace", "08_self_consistency", "09_example_retrieval", "10_candidate_selection"]
    nhan = _text(
        ["01\ncơ bản", "02 ← 01\nprompt", "03 ← 02\nSFT", "04 ← 02\ntự đánh giá",
         "05 ← 04\nACE", "06 ← 02\nACE riêng", "08 ← 02\nK=5 + sửa",
         "09 ← 08\ntruy hồi", "10 ← 09\nbộ chọn"],
        ["01\nbasic", "02 ← 01\nprompt", "03 ← 02\nSFT", "04 ← 02\nself-eval",
         "05 ← 04\nACE", "06 ← 02\nACE only", "08 ← 02\nK=5 + repair",
         "09 ← 08\nretrieval", "10 ← 09\nselector"])
    co = [s for s in thu_tu if s in nac]
    nhan = [n for s, n in zip(thu_tu, nhan) if s in nac]
    ea = [meta[s]["metrics"]["EA"] * 100 for s in co]
    pa = [meta[s]["metrics"]["PA_strict"] * 100 for s in co]

    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = range(len(co))
    w = 0.38
    mau = [XANH if s != co[-1] else "#1b4f72" for s in co]
    ax.bar([i - w / 2 for i in x], ea, w, color=mau, label="EA")
    ax.bar([i + w / 2 for i in x], pa, w, color=XAM, label="PA_strict")
    for i, (e, p) in enumerate(zip(ea, pa)):
        ax.text(i - w / 2, e + 1.1, f"{e:.1f}", ha="center", fontsize=7.5)
        ax.text(i + w / 2, p + 1.1, f"{p:.1f}", ha="center", fontsize=7.5, color="#555")
    ax.set_xticks(list(x))
    ax.set_xticklabels(nhan, fontsize=7.5)
    ax.set_ylim(0, 92)
    ax.set_ylabel("%")
    ax.set_title(_text(
        f"Kết quả theo cấu hình — Qwen3-8B, ViNumQA test ({len(nac[co[0]])} mẫu)",
        f"Results by configuration — Qwen3-8B, ViNumQA test ({len(nac[co[0]])} questions)"))
    ax.legend(loc="upper left", fontsize=8)
    _ghi(fig, ra, "01_experiment_tree.png")


# ═══════════════════════ 2. đóng góp từng kỹ thuật ═══════════════════════
def hinh_dong_gop(nac, ra):
    from vinumqa import stats
    CAP = [("Prompt engineering", "01_basic_prompt", "02_engineered_prompt"),
           (_text("ACE — nội dung playbook\n(trên prompt cơ bản)",
                  "ACE — playbook content\n(basic prompt)"), "01_basic_prompt",
            "05_basic_ace_random_control"),
           (_text("K=5 + tăng nhiệt độ + sửa lỗi", "K=5 + temperature + repair"),
            "02_engineered_prompt", "08_self_consistency"),
           (_text("Truy hồi BM25 + số ví dụ 2 → 3", "BM25 retrieval + examples 2 → 3"),
            "08_self_consistency", "09_example_retrieval"),
           (_text("ACE — cơ chế truy hồi", "ACE — retrieval"), "05_ace_random_control", "05_ace"),
           (_text("SFT trên dữ liệu tự sinh", "SFT on self-generated data"), "02_engineered_prompt", "03_sft"),
           ("Self-eval", "02_engineered_prompt", "04_self_evaluation"),
           (_text("Bộ chọn", "Candidate selector"), "09_example_retrieval", "10_candidate_selection"),
           (_text("ACE — nội dung playbook\n(trên prompt đầy đủ)",
                  "ACE — playbook content\n(engineered prompt)"), "04_self_evaluation",
            "05_ace_random_control"),
           (_text("Self-eval trên cấu\nhình tốt nhất", "Self-eval with best\nsampling settings"),
            "09_example_retrieval", "04_self_evaluation_sampling")]
    d = []
    for title, base, variant in CAP:
        if base not in nac or variant not in nac:
            continue
        comparison = stats.compare_pair(nac[base], nac[variant], verbose=False)
        lo, hi = comparison['ci95']
        significant = comparison['p_value'] < 0.05 and not lo <= 0 <= hi
        d.append((title, *mcnemar(nac[base], nac[variant]), significant))
    d.sort(key=lambda r: r[1])

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    y = range(len(d))
    for i, (t, dd, _b, _c, ng, vuot) in enumerate(d):
        ax.barh(i, dd, 0.62, color=(XANH if dd > 0 else DO) if vuot else XAM,
                zorder=3)
        ax.plot([ng, ng], [i - 0.34, i + 0.34], color="#333", lw=1.1, zorder=4)
        ax.plot([-ng, -ng], [i - 0.34, i + 0.34], color="#333", lw=1.1, zorder=4)
        # Đặt nhãn ra NGOÀI cả cột lẫn vạch ngưỡng, nếu không hai thứ đè nhau ở
        # những cặp có hiệu ứng nhỏ hơn ngưỡng — đúng nhóm cần đọc kỹ nhất.
        mep = max(abs(dd), ng) + 0.5
        ax.text(mep if dd >= 0 else -mep, i, f"{dd:+.2f}",
                va="center", ha="left" if dd >= 0 else "right", fontsize=8,
                fontweight="bold" if vuot else "normal")
    ax.axvline(0, color="#333", lw=0.9)
    ax.set_yticks(list(y))
    ax.set_yticklabels([r[0] for r in d], fontsize=8)
    ax.set_xlabel(_text("Δ EA (điểm phần trăm)", "Δ EA (percentage points)"))
    ax.set_title(_text("Hiệu số EA theo từng cặp cấu hình", "EA differences by comparison pair"))
    ax.set_xlim(-6, 29)
    ax.text(0.985, 0.045,
            _text("vạch dọc = ngưỡng xấp xỉ 95 %\n"
                  "cột đậm: McNemar p<0,05 và KTC không chứa 0; chưa hiệu chỉnh nhiều phép so",
                  "markers: approximate 95% threshold\n"
                  "colored bars: McNemar p<0.05 and CI excludes 0; no multiple-test adjustment"),
            transform=ax.transAxes, ha="right", fontsize=7.3, color="#444")
    _ghi(fig, ra, "02_method_effects.png")


# ═══════════════ 3. đường cong số mẫu và trần best-of-K ═══════════════
def hinh_duong_cong_k(nac, ra):
    from vinumqa import data, pipeline
    if "09_example_retrieval" not in nac:
        return
    test = data.load_all(os.path.join(GOC, "data"))["test"]
    r9 = nac["09_example_retrieval"]
    ks = list(range(1, (r9[0].get("k_da_sinh") or 5) + 1))
    ea = [pipeline.summarize(pipeline.tu_nhat_quan(r9, test, k), "")["EA"] * 100 for k in ks]
    tran = pipeline.tran_best_of_k(r9)["EA_tran"] * 100

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(ks, ea, "o-", color=XANH, lw=2, ms=6,
            label=_text("bỏ phiếu theo giá trị", "vote by executed value"), zorder=3)
    ax.axhline(tran, color=XAM, lw=1.6, ls="--",
               label=_text(f"trần best-of-{ks[-1]} ({tran:.2f})",
                           f"best-of-{ks[-1]} ceiling ({tran:.2f})"))
    if "10_candidate_selection" in nac:
        bc = sum(r["ea"] for r in nac["10_candidate_selection"]) / len(nac["10_candidate_selection"]) * 100
        ax.plot([ks[-1]], [bc], "D", color=DO, ms=7, zorder=4,
                label=_text(f"bộ chọn ({bc:.2f})", f"selector ({bc:.2f})"))
    ax.fill_between([ks[0], ks[-1]], ea[-1], tran, color=CAM, alpha=0.13, zorder=0)
    ax.annotate(_text(f"{tran - ea[-1]:.2f} điểm\nchưa khai thác",
                      f"{tran - ea[-1]:.2f} points\nunrealized"),
                xy=(ks[-1] - 0.9, (ea[-1] + tran) / 2), fontsize=8, color="#8a6d2f",
                ha="center", va="center")
    for k, v in zip(ks, ea):
        ax.text(k, v - 1.25, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(ks)
    ax.set_xlabel(_text("số mẫu k", "number of samples, k"))
    ax.set_ylabel("EA (%)")
    ax.set_ylim(min(ea) - 3, tran + 2.2)
    ax.set_title(_text("Bỏ phiếu trước lượt sửa, trong phạm vi K=1…5",
                       "Voting before repair, within K=1…5"))
    ax.legend(loc="lower right", fontsize=8)
    _ghi(fig, ra, "03_sample_count.png")


# ═══════════════════ 4. ACE: nội dung vs cơ chế truy hồi ═══════════════════
def hinh_ace(nac, meta, ra):
    bo = [(_text("prompt cơ bản", "basic prompt"), "01_basic_prompt", "05_basic_ace_random_control", "05_basic_ace"),
          (_text("prompt đầy đủ", "engineered prompt"), "04_self_evaluation", "05_ace_random_control", "05_ace")]
    bo = [b for b in bo if all(x in nac for x in b[1:])]
    if not bo:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.0))

    nh, nd, tr = [], [], []
    for ten, moc, ran, ace in bo:
        nh.append(ten)
        nd.append(mcnemar(nac[moc], nac[ran])[0])
        tr.append(mcnemar(nac[ran], nac[ace])[0])
    x = range(len(nh))
    w = 0.34
    ax1.bar([i - w / 2 for i in x], nd, w, color=XANH, label=_text("nội dung playbook", "playbook content"))
    ax1.bar([i + w / 2 for i in x], tr, w, color=XAM, label=_text("cơ chế truy hồi", "retrieval"))
    for i, (a, b) in enumerate(zip(nd, tr)):
        ax1.text(i - w / 2, a + (0.5 if a >= 0 else -1.4), f"{a:+.2f}",
                 ha="center", fontsize=8, fontweight="bold")
        ax1.text(i + w / 2, b + 0.5, f"{b:+.2f}", ha="center", fontsize=8)
    ax1.axhline(0, color="#333", lw=0.9)
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(nh)
    ax1.set_ylabel(_text("Δ EA (điểm)", "Δ EA (percentage points)"))
    ax1.set_title(_text("ACE: nội dung học được và cơ chế truy hồi", "ACE: learned content and retrieval"))
    ax1.legend(fontsize=8, loc="upper right")
    ax1.set_ylim(min(nd + tr + [0]) - 2.5, max(nd + tr + [0]) + 2.5)

    for ten, f, mau in ((_text("prompt cơ bản", "basic prompt"), "05_basic_ace", XANH),
                        (_text("prompt đầy đủ", "engineered prompt"), "05_ace", XAM)):
        if f not in meta:
            continue
        el = meta[f].get("eval_log") or []
        v = [e.get("composite", 0) for e in el]
        rounds = [e.get("round", i) + 1 for i, e in enumerate(el)]
        ax2.plot(rounds, v, "o-", color=mau, lw=1.9, ms=5, label=ten)
        ax2.set_xticks(rounds)
    ax2.set_xlabel(_text("số vòng đã hoàn thành (0 = playbook rỗng)",
                         "completed rounds (0 = empty playbook)"))
    ax2.set_ylabel(_text("điểm tổng hợp 0,6·EA + 0,4·PA", "composite score: 0.6·EA + 0.4·PA"))
    ax2.set_title(_text("Đường học: tăng đơn điệu hay dao động", "Development learning curves"))
    ax2.legend(fontsize=8, loc="lower right")
    _ghi(fig, ra, "04_context_engineering.png")


# ══════════════════════════ 5. phân loại lỗi ══════════════════════════
def hinh_loi(meta, ra):
    thu_tu = [s for s in ("02_engineered_prompt", "03_sft", "04_self_evaluation", "05_ace",
                          "08_self_consistency", "09_example_retrieval", "10_candidate_selection") if s in meta]
    nhan = {"dung_phep_sai_so_lieu": _text("đúng phép, sai số liệu", "correct operations, wrong values"),
            "thua_buoc": _text("thừa bước", "extra steps"),
            "thieu_buoc": _text("thiếu bước", "missing steps"),
            "dung_so_buoc_sai_phep": _text("đúng số bước, sai phép", "correct step count, wrong operations"),
            "lam_dung_table": _text("lạm dụng table_*", "overuse of table_*"),
            "bo_qua_table": _text("bỏ qua table_*", "omitted table_*")}
    mau = {"dung_phep_sai_so_lieu": DO, "thua_buoc": CAM, "thieu_buoc": TIM,
           "dung_so_buoc_sai_phep": XANH, "lam_dung_table": "#7fa8c9",
           "bo_qua_table": XAM}
    n = meta[thu_tu[0]]["metrics"]["n"]

    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    duoi = [0.0] * len(thu_tu)
    for k in nhan:
        v = [(meta[s]["metrics"].get("vi_sao_sai") or {}).get("theo_kieu", {}).get(k, 0)
             / n * 100 for s in thu_tu]
        ax.bar(range(len(thu_tu)), v, 0.62, bottom=duoi, color=mau[k], label=nhan[k])
        duoi = [a + b for a, b in zip(duoi, v)]
    for i, t in enumerate(duoi):
        ax.text(i, t + 0.5, f"{t:.1f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(range(len(thu_tu)))
    ax.set_xticklabels([s.split("_")[0] for s in thu_tu])
    ax.set_ylabel(_text("% tổng số mẫu", "% of all questions"))
    ax.set_title(_text("Phân nhóm sai khác chương trình qua các cấu hình",
                       "Structural program-error categories by configuration"))
    ax.legend(fontsize=7.6, ncol=2, loc="upper right")
    ax.set_ylim(0, max(duoi) * 1.32)
    _ghi(fig, ra, "05_error_analysis.png")


# ═════════════════════════════ 6. bộ chọn ═════════════════════════════
def hinh_bo_chon(nac, ra):
    from vinumqa import pipeline
    if "09_example_retrieval" not in nac or "10_candidate_selection" not in nac:
        return
    r9, r10 = nac["09_example_retrieval"], nac["10_candidate_selection"]
    uv = [pipeline.nhom_ung_vien(r) for r in r9]
    can = [i for i, u in enumerate(uv) if len(u) >= 2]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.0),
                                   gridspec_kw={"width_ratios": [1, 1.25]})
    from collections import Counter
    c = Counter(len(u) for u in uv)
    ks = sorted(c)
    ax1.bar([str(k) for k in ks], [c[k] for k in ks],
            color=[XAM if k < 2 else XANH for k in ks], width=0.62)
    for i, k in enumerate(ks):
        ax1.text(i, c[k] + 6, str(c[k]), ha="center", fontsize=8, fontweight="bold")
    ax1.set_xlabel(_text("số giá trị phân biệt trong 5 mẫu", "distinct executed values in 5 samples"))
    ax1.set_ylabel(_text("số câu", "questions"))
    ax1.set_title(_text("Ba phần tư số câu không có gì để chọn", "Most questions need no selection"))
    ax1.set_ylim(0, max(c.values()) * 1.18)

    dat = [sum(r9[i]["ea"] for i in can) / len(can) * 100,
           sum(r10[i]["ea"] for i in can) / len(can) * 100,
           sum(1 for i in can if any(r9[i]["cac_ea"])) / len(can) * 100]
    ax2.bar(range(3), dat, 0.55, color=[XAM, XANH, "#dfe4e8"])
    for i, v in enumerate(dat):
        ax2.text(i, v + 1.4, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
    ax2.set_xticks(range(3))
    ax2.set_xticklabels(_text(["bỏ phiếu\ntheo số đông", "bộ chọn\n(model tự chấm)",
                               "trần\n(có mẫu đúng)"],
                              ["value-based\nvoting", "model-based\nselector",
                               "ceiling\n(correct candidate exists)"]), fontsize=8.5)
    ax2.set_ylabel("EA (%)")
    ax2.set_ylim(0, 92)
    ax2.set_title(_text(f"Trên {len(can)} câu có nhiều hơn một đáp án",
                        f"{len(can)} questions with multiple candidates"))
    lap = (dat[1] - dat[0]) / (dat[2] - dat[0]) * 100
    ax2.text(0.5, 0.06, _text(f"lấp {lap:.0f} % khoảng cách tới trần",
                             f"closes {lap:.0f}% of the gap to the ceiling"),
             transform=ax2.transAxes, ha="center", fontsize=8.5, color="#444")
    _ghi(fig, ra, "06_candidate_selection.png")


def main():
    global LANGUAGE
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=os.path.join(GOC, "results", "stages"))
    ap.add_argument("--output", default=os.path.join(GOC, "docs", "figures"))
    ap.add_argument("--language", choices=("en", "vi"), default="vi",
                    help="figure-label language (default: vi)")
    a = ap.parse_args()
    LANGUAGE = a.language
    if not os.path.isdir(a.source):
        print(f"Không thấy {a.source} — cần thư mục nấc đã chạy.")
        return 1
    os.makedirs(a.output, exist_ok=True)
    nac, meta = nap(a.source)
    print(f"  {len(nac)} nấc đọc từ {a.source}")
    hinh_thang_bac(nac, meta, a.output)
    hinh_dong_gop(nac, a.output)
    hinh_duong_cong_k(nac, a.output)
    hinh_ace(nac, meta, a.output)
    hinh_loi(meta, a.output)
    hinh_bo_chon(nac, a.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
