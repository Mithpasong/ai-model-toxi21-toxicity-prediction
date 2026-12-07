"""README에 넣을 그래프를 만든다.

실행: .venv\\Scripts\\python -m tox21.figures
결과: docs/images/*.png

색은 색각 이상(CVD)에서도 구분되도록 검증된 3색만 쓴다.
대비가 낮은 두 색이 있어 모든 수치를 직접 라벨로도 적는다(색에만 의존하지 않기).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import analyze as A  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parent.parent
IMAGE_DIR = PROJECT_DIR / "docs" / "images"
RESULT_DIR = PROJECT_DIR / "results"

# 검증을 통과한 3색 (validate_palette.js, light mode, all-pairs PASS)
COLORS = {
    "랜덤포레스트 + 지문": "#257de0",
    "GNN 멀티태스크": "#f47230",
    "로지스틱 회귀 + 지문": "#00b894",
}
ORDER = list(COLORS)
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

SHORT = {
    "랜덤포레스트 + 지문": "랜덤포레스트",
    "GNN 멀티태스크": "GNN",
    "로지스틱 회귀 + 지문": "로지스틱 회귀",
}


def setup() -> None:
    plt.rcParams.update(
        {
            "font.family": ["Malgun Gothic", "sans-serif"],
            "axes.unicode_minus": False,  # 한글 폰트에 마이너스 기호가 없어 깨진다
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK2,
            "text.color": INK,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "grid.color": GRID,
            "axes.titlesize": 13,
            "font.size": 10,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
        }
    )


def tidy(ax, xlabel: str = "", title: str = "", subtitle: str = "") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    if title:
        ax.set_title(title, loc="left", pad=22 if subtitle else 10, color=INK, fontweight="bold")
    if subtitle:
        ax.text(0, 1.015, subtitle, transform=ax.transAxes, fontsize=9, color=INK2)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9)


def fig_model_comparison(runs: dict[str, pd.DataFrame], n_boot: int, seed: int) -> None:
    """모델별 평균 ROC-AUC와 95% 신뢰구간. 이 프로젝트의 핵심 그림."""
    rows = []
    for name in ORDER:
        dist = A.mean_auc_distribution(runs[name], n_boot, seed)
        lo, hi = A.ci(dist)
        rows.append((name, float(dist.mean()), lo, hi))

    fig, ax = plt.subplots(figsize=(8.2, 3.1))
    for i, (name, mean, lo, hi) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([lo, hi], [y, y], color=COLORS[name], linewidth=2, solid_capstyle="round")
        ax.plot([mean], [y], "o", color=COLORS[name], markersize=10,
                markeredgecolor="white", markeredgewidth=2, zorder=3)
        ax.text(hi + 0.004, y, f"{mean:.3f}  [{lo:.3f} ~ {hi:.3f}]",
                va="center", fontsize=9.5, color=INK)

    ax.axvline(0.5, color=AXIS, linewidth=1, linestyle=":")
    ax.text(0.504, -0.75, "0.5 = 찍기", fontsize=8.5, color=INK2, ha="left")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([SHORT[n] for n in reversed(ORDER)], fontsize=10.5, color=INK)
    ax.set_ylim(-1.0, len(rows) - 0.4)
    ax.set_xlim(0.49, 0.90)
    ax.grid(axis="x", linewidth=0.8)
    ax.set_axisbelow(True)
    tidy(ax, "테스트 평균 ROC-AUC (12개 독성 경로)",
         "모델별 성능과 95% 신뢰구간",
         f"부트스트랩 {n_boot}회 · 골격(scaffold) 기준 분할 · 값이 클수록 좋음")
    fig.savefig(IMAGE_DIR / "model_comparison.png")
    plt.close(fig)


def fig_per_task(runs: dict[str, pd.DataFrame], ci_table: pd.DataFrame) -> None:
    """과제별 ROC-AUC. 신뢰구간이 얼마나 넓은지 함께 보여준다."""
    rf = ci_table[ci_table["model"] == "랜덤포레스트 + 지문"].set_index("task")
    tasks = rf.sort_values("roc_auc").index.tolist()
    values = {
        name: ci_table[ci_table["model"] == name].set_index("task")["roc_auc"] for name in ORDER
    }

    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    for i, task in enumerate(tasks):
        lo, hi = rf.loc[task, "ci_low"], rf.loc[task, "ci_high"]
        ax.plot([lo, hi], [i, i], color="#d6d6d6", linewidth=5, solid_capstyle="round", zorder=1)
    for name in ORDER:
        ax.plot(
            [values[name][t] for t in tasks], range(len(tasks)), "o",
            color=COLORS[name], markersize=8, markeredgecolor="white", markeredgewidth=1.5,
            linestyle="none", label=SHORT[name], zorder=3,
        )
    for i, task in enumerate(tasks):
        ax.text(1.005, i, f"양성 {int(rf.loc[task, 'test_pos'])}개",
                fontsize=8.5, color=INK2, va="center", transform=ax.get_yaxis_transform())

    ax.axvline(0.5, color=AXIS, linewidth=1, linestyle=":")
    ax.set_yticks(range(len(tasks)))
    ax.set_yticklabels(tasks, fontsize=9.5, color=INK)
    ax.set_xlim(0.45, 1.0)
    ax.grid(axis="x", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=9.5)
    tidy(ax, "테스트 ROC-AUC",
         "독성 경로별 성능",
         "회색 막대 = 랜덤포레스트의 95% 신뢰구간 · 양성이 적은 과제일수록 구간이 넓다")
    fig.savefig(IMAGE_DIR / "per_task_auc.png")
    plt.close(fig)


def fig_calibration(runs: dict[str, pd.DataFrame]) -> None:
    """모델이 말한 확률과 실제 양성 비율. 대각선에 가까울수록 정직하다."""
    cal = A.calibration(runs, bins=5)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1.5, linestyle="--", zorder=1)
    # 대각선 위에 글자를 얹으면 다른 라벨과 겹친다. 설명은 부제목으로 옮긴다.

    ends = {}
    for name in ORDER:
        part = cal[cal["model"] == name]
        ax.plot(part["평균확률"], part["실제비율"], "-o", color=COLORS[name], linewidth=2,
                markersize=8, markeredgecolor="white", markeredgewidth=1.5,
                label=SHORT[name], zorder=3)
        ends[name] = part.iloc[-1]

    # 선 사이에 라벨을 끼워 넣으면 겹친다. 가장 중요한 하나만 지시선으로 달고
    # 나머지는 빈 공간(대각선 위쪽)에 글로 적는다.
    rf = ends["랜덤포레스트 + 지문"]
    ax.annotate(
        f"랜덤포레스트: {rf['평균확률']:.0%}라고 한 분자의 실제 양성률 {rf['실제비율']:.0%}",
        xy=(rf["평균확률"], rf["실제비율"]), xytext=(0.30, 0.90),
        fontsize=8.5, color=INK, ha="left", va="center",
        arrowprops={"arrowstyle": "-", "color": AXIS, "linewidth": 1},
    )
    gnn, lr = ends["GNN 멀티태스크"], ends["로지스틱 회귀 + 지문"]
    ax.text(
        0.035, 0.63,
        f"GNN은 {gnn['평균확률']:.0%}라고 한 분자의 실제 양성률이 {gnn['실제비율']:.0%},\n"
        f"로지스틱 회귀는 {lr['평균확률']:.0%}에 대해 {lr['실제비율']:.0%}에 그친다.\n"
        "두 모델의 확률 숫자는 그대로 믿을 수 없다.",
        fontsize=8.5, color=INK, va="top", linespacing=1.5,
    )

    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("실제 양성 비율", fontsize=9)
    ax.grid(linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=9.5)
    tidy(ax, "모델이 말한 확률",
         "확률 보정 상태",
         "점선 = 확률이 정확할 때의 위치 · 아래로 처질수록 위험을 과장한 것")
    fig.savefig(IMAGE_DIR / "calibration.png")
    plt.close(fig)


def fig_enrichment() -> None:
    """실험 예산별 농축 계수. 제약사가 가장 궁금해하는 숫자."""
    files = {
        "랜덤포레스트 + 지문": "metrics_rf_morgan.csv",
        "GNN 멀티태스크": "metrics_gnn_multitask.csv",
        "로지스틱 회귀 + 지문": "metrics_logreg_morgan.csv",
    }
    budgets = [1, 5, 10]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    width = 0.26
    for i, name in enumerate(ORDER):
        df = pd.read_csv(RESULT_DIR / files[name])
        means = [df[f"ef_{b}"].mean() for b in budgets]
        xs = np.arange(len(budgets)) + (i - 1) * width
        ax.bar(xs, means, width=width - 0.02, color=COLORS[name], label=SHORT[name], zorder=2)
        for x, v in zip(xs, means):
            ax.text(x, v + 0.18, f"{v:.1f}", ha="center", fontsize=9, color=INK)

    # 막대 사이에 글자를 넣으면 어디에 두든 막대와 겹친다. 설명은 부제목으로.
    ax.axhline(1.0, color=AXIS, linewidth=1.2, linestyle=":")
    ax.set_xticks(range(len(budgets)))
    ax.set_xticklabels([f"상위 {b}%" for b in budgets], fontsize=10)
    ax.set_ylabel("농축 계수 (배)", fontsize=9)
    ax.grid(axis="y", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9.5)
    tidy(ax, "실험 예산 (점수 상위 몇 %를 실험하는가)",
         "같은 실험 예산으로 독성 후보를 몇 배 더 찾는가",
         "점선(1.0) = 무작위 선별과 같은 수준 · 상위 1%는 테스트 분자가 5~7개뿐이라 변동이 크다")
    fig.savefig(IMAGE_DIR / "enrichment.png")
    plt.close(fig)


def main() -> None:
    setup()
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    runs = A.load_predictions("test")
    missing = [n for n in ORDER if n not in runs]
    if missing:
        print(f"예측값이 없는 모델: {missing}. 학습을 먼저 실행하세요.")
        return

    print("신뢰구간 계산 중...")
    ci_table = A.per_task_ci(runs, n_boot=1000, seed=0)

    fig_model_comparison(runs, n_boot=1000, seed=0)
    print("  model_comparison.png")
    fig_per_task(runs, ci_table)
    print("  per_task_auc.png")
    fig_calibration(runs)
    print("  calibration.png")
    fig_enrichment()
    print("  enrichment.png")
    print(f"\n저장 위치: {IMAGE_DIR.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
