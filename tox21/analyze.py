"""예측값으로 신뢰구간과 보정을 계산한다.

실행: .venv\\Scripts\\python -m tox21.analyze

왜 필요한가
  테스트 양성이 과제당 18~110개뿐이다. 이 표본에서 ROC-AUC 0.782와 0.775의
  차이가 실력 차이인지 우연인지 숫자로 구분해야 한다.

방법: 부트스트랩
  테스트 분자들을 중복 허용해 다시 뽑는 일을 1,000번 반복하고
  그때마다 ROC-AUC를 계산한다. 그 분포의 2.5%~97.5% 구간이 신뢰구간이다.

두 모델을 비교할 때는 같은 재추출 결과를 양쪽에 똑같이 적용한다(쌍체 부트스트랩).
같은 분자로 비교해야 '분자를 어떻게 뽑았는가'에서 오는 흔들림이 상쇄된다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .compare import LABELS

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULT_DIR = PROJECT_DIR / "results"
N_BOOT = 1000


def load_predictions(split: str = "test") -> dict[str, pd.DataFrame]:
    """results/predictions_*.csv 를 모두 읽는다."""
    runs = {}
    for path in sorted(RESULT_DIR.glob("predictions_*.csv")):
        key = path.stem.replace("predictions_", "metrics_")
        df = pd.read_csv(path)
        runs[LABELS.get(key, path.stem)] = df[df["split"] == split]
    return runs


def boot_indices(n: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(n_boot, n) 크기의 재추출 인덱스. 모델 간 비교에 같은 값을 재사용한다."""
    return rng.integers(0, n, size=(n_boot, n))


def auc_distribution(y: np.ndarray, score: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """재추출마다 ROC-AUC를 계산한다. 한쪽 클래스만 뽑힌 표본은 건너뛴다."""
    out = []
    for take in idx:
        yb = y[take]
        if 0 < yb.sum() < len(yb):
            out.append(roc_auc_score(yb, score[take]))
    return np.asarray(out)


def ci(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return float(np.percentile(values, lo)), float(np.percentile(values, hi))


def per_task_ci(runs: dict[str, pd.DataFrame], n_boot: int, seed: int) -> pd.DataFrame:
    rows = []
    for name, df in runs.items():
        for task, group in df.groupby("task", sort=False):
            y = group["y_true"].to_numpy()
            rng = np.random.default_rng(seed)  # 과제마다 같은 재추출을 쓰도록 고정
            dist = auc_distribution(y, group["score"].to_numpy(), boot_indices(len(y), n_boot, rng))
            lo, hi = ci(dist)
            rows.append(
                {
                    "model": name,
                    "task": task,
                    "n_test": len(y),
                    "test_pos": int(y.sum()),
                    "roc_auc": round(roc_auc_score(y, group["score"].to_numpy()), 3),
                    "ci_low": round(lo, 3),
                    "ci_high": round(hi, 3),
                    "ci_width": round(hi - lo, 3),
                }
            )
    return pd.DataFrame(rows)


def mean_auc_distribution(df: pd.DataFrame, n_boot: int, seed: int) -> np.ndarray:
    """재추출마다 '12개 과제 평균 ROC-AUC'를 계산한 분포."""
    per_task = []
    for _, group in df.groupby("task", sort=False):
        y = group["y_true"].to_numpy()
        rng = np.random.default_rng(seed)
        per_task.append(
            auc_distribution(y, group["score"].to_numpy(), boot_indices(len(y), n_boot, rng))
        )
    length = min(len(d) for d in per_task)
    return np.mean([d[:length] for d in per_task], axis=0)


def paired_difference(
    a: pd.DataFrame, b: pd.DataFrame, n_boot: int, seed: int
) -> tuple[float, float, float, float]:
    """두 모델의 평균 ROC-AUC 차이와 신뢰구간, 그리고 a가 이길 확률.

    같은 재추출 인덱스를 두 모델에 함께 적용한다.
    """
    diffs = []
    tasks = sorted(set(a["task"]) & set(b["task"]))
    per_task = {}
    for task in tasks:
        ga = a[a["task"] == task].set_index("smiles")
        gb = b[b["task"] == task].set_index("smiles")
        shared = ga.index.intersection(gb.index)  # 같은 분자만 비교한다
        ga, gb = ga.loc[shared], gb.loc[shared]
        y = ga["y_true"].to_numpy()
        rng = np.random.default_rng(seed)
        idx = boot_indices(len(y), n_boot, rng)
        keep = [i for i, take in enumerate(idx) if 0 < y[take].sum() < len(take)]
        idx = idx[keep]
        da = auc_distribution(y, ga["score"].to_numpy(), idx)
        db = auc_distribution(y, gb["score"].to_numpy(), idx)
        per_task[task] = da - db
        diffs.append(da - db)

    # 과제별 차이를 평균해 '전체 평균 ROC-AUC 차이'의 분포를 만든다
    length = min(len(d) for d in diffs)
    stacked = np.mean([d[:length] for d in diffs], axis=0)
    lo, hi = ci(stacked)
    return float(stacked.mean()), lo, hi, float((stacked > 0).mean())


def calibration(runs: dict[str, pd.DataFrame], bins: int = 5) -> pd.DataFrame:
    """모델이 말한 확률과 실제 비율이 맞는지 본다.

    '70%'라고 한 분자들 중 실제로 70%가 양성이어야 보정이 맞는 것이다.
    """
    rows = []
    edges = np.linspace(0, 1, bins + 1)
    for name, df in runs.items():
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = df[(df["score"] >= lo) & (df["score"] < hi + (1e-9 if hi == 1 else 0))]
            if len(sel) == 0:
                continue
            rows.append(
                {
                    "model": name,
                    "구간": f"{lo:.0%}~{hi:.0%}",
                    "분자수": len(sel),
                    "평균확률": round(float(sel["score"].mean()), 3),
                    "실제비율": round(float(sel["y_true"].mean()), 3),
                    "차이": round(float(sel["score"].mean() - sel["y_true"].mean()), 3),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="신뢰구간과 보정 분석")
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bins", type=int, default=5)
    args = p.parse_args()

    runs = load_predictions("test")
    if not runs:
        print("예측값 파일이 없습니다. 학습을 다시 실행하면 생성됩니다:")
        print("  .venv\\Scripts\\python -m tox21.train --model rf")
        return
    print(f"불러온 실험: {', '.join(runs)}\n")

    table = per_task_ci(runs, args.n_boot, args.seed)
    print(f"=== 과제별 ROC-AUC와 95% 신뢰구간 (부트스트랩 {args.n_boot}회) ===")
    for name, group in table.groupby("model", sort=False):
        print(f"\n[{name}]")
        print(f"  {'과제':15}{'양성':>5}{'ROC-AUC':>9}  {'95% 신뢰구간':>18}{'폭':>7}")
        for _, r in group.iterrows():
            print(
                f"  {r['task']:15}{r['test_pos']:>5}{r['roc_auc']:>9.3f}  "
                f"[{r['ci_low']:.3f} ~ {r['ci_high']:.3f}]{r['ci_width']:>7.3f}"
            )
        print(f"  {'평균 구간 폭':15}{'':>5}{'':>9}  {group['ci_width'].mean():>18.3f}")

    names = list(runs)
    if len(names) >= 2:
        print(f"\n=== 모델 간 비교 (쌍체 부트스트랩, 평균 ROC-AUC 차이) ===")
        print(f"{'비교':46}{'차이':>8}{'95% 신뢰구간':>20}{'판정':>12}")
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                mean, lo, hi, win = paired_difference(runs[a], runs[b], args.n_boot, args.seed)
                verdict = "차이 있음" if lo > 0 or hi < 0 else "구별 불가"
                print(
                    f"{a} - {b:<20}{mean:>+8.3f}{f'[{lo:+.3f} ~ {hi:+.3f}]':>20}{verdict:>12}"
                )
        print("  신뢰구간이 0을 포함하면 우연으로 설명할 수 있다는 뜻입니다.")

    cal = calibration(runs, args.bins)
    print(f"\n=== 확률 보정 상태 (모델이 말한 확률 vs 실제 양성 비율) ===")
    for name, group in cal.groupby("model", sort=False):
        print(f"\n[{name}]")
        print(f"  {'구간':12}{'분자수':>7}{'평균확률':>9}{'실제비율':>9}{'차이':>8}")
        for _, r in group.iterrows():
            print(
                f"  {r['구간']:12}{r['분자수']:>7}{r['평균확률']:>9.3f}"
                f"{r['실제비율']:>9.3f}{r['차이']:>+8.3f}"
            )
    print("\n  '차이'가 +면 모델이 실제보다 위험하다고 과장한 것입니다.")

    RESULT_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULT_DIR / "bootstrap_ci.csv", index=False, encoding="utf-8")
    cal.to_csv(RESULT_DIR / "calibration.csv", index=False, encoding="utf-8")
    print(f"\n저장: results/bootstrap_ci.csv, results/calibration.csv")


if __name__ == "__main__":
    main()
