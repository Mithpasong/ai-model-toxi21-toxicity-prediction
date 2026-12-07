"""results/ 안의 실험 결과들을 모아 비교표로 보여준다.

실행: .venv\\Scripts\\python -m tox21.compare

포트폴리오의 결론은 '어느 방법이 가장 좋았나'가 아니라
'비용을 감안하면 어느 방법이 합리적인가'다. 그래서 성능과 함께
과제별 승패도 센다.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULT_DIR = PROJECT_DIR / "results"

LABELS = {
    "metrics_rf_morgan": "랜덤포레스트 + 지문",
    "metrics_rf_morgan-desc": "랜덤포레스트 + 지문·물성",
    "metrics_logreg_morgan": "로지스틱 회귀 + 지문",
    "metrics_logreg_morgan-desc": "로지스틱 회귀 + 지문·물성",
    "metrics_gnn_multitask": "GNN 멀티태스크",
}


def load_all() -> dict[str, pd.DataFrame]:
    found = {}
    for path in sorted(RESULT_DIR.glob("metrics_*.csv")):
        found[LABELS.get(path.stem, path.stem)] = pd.read_csv(path)
    return found


def main() -> None:
    runs = load_all()
    if not runs:
        print(f"결과 파일이 없습니다: {RESULT_DIR.relative_to(PROJECT_DIR)}")
        return

    print(f"{'방법':26}{'과제':>5}{'ROC-AUC':>9}{'PR-AUC':>8}{'EF10':>7}{'회수율':>8}")
    print("-" * 64)
    summary = {}
    for name, df in runs.items():
        summary[name] = df.set_index("task")["roc_auc"]
        print(
            f"{name:26}{len(df):>5}{df['roc_auc'].mean():>9.3f}{df['pr_auc'].mean():>8.3f}"
            f"{df['ef_10'].mean():>7.2f}{df['capture_10'].mean():>8.1%}"
        )

    if len(runs) < 2:
        print("\n비교하려면 다른 설정으로도 학습해야 합니다. 예:")
        print("  .venv\\Scripts\\python -m tox21.train --model logreg")
        print("  .venv\\Scripts\\python -m tox21.gnn")
        return

    table = pd.DataFrame(summary)
    print("\n과제별 ROC-AUC")
    print(table.round(3).to_string())

    best = table.idxmax(axis=1)
    print("\n과제별 최고 성능 횟수")
    for name, count in best.value_counts().items():
        print(f"  {name:26}{count:>3}승 / {len(table)}과제")

    print("\n가장 성능이 높은 방법 기준 과제 목록")
    for name in table.columns:
        wins = sorted(best[best == name].index)
        if wins:
            print(f"  {name}: {', '.join(wins)}")


if __name__ == "__main__":
    main()
