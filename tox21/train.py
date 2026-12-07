"""12개 독성 경로별로 모델을 학습하고 평가한다.

실행: .venv/Scripts/python -m tox21.train
옵션: python -m tox21.train --help

평가 지표를 정확도(accuracy)로 쓰지 않는 이유
  독성 비율이 3~16%뿐이라, 전부 '반응 없음'이라고만 답해도 정확도가 90%를 넘는다.

주요 지표: 농축 계수(Enrichment Factor)
  실험 예산은 한정되어 있다. 모델이 점수를 매긴 상위 k%만 실험한다고 할 때,
  무작위로 고르는 것보다 독성 후보를 몇 배 더 많이 찾는지 재는 값이다.
  EF가 4라면 '실험 10분의 1로 4배 효율'을 뜻하므로 비용 절감으로 바로 환산된다.

참고로 남긴 지표: 재현율 90% 기준 검출 대상 비율(rec90_flagged)
  '놓치면 안 된다'며 재현율을 90%로 밀어붙이면 전체의 몇 %를 실험해야 하는지 보여준다.
  이 데이터에서는 70~90%가 나와 현실성이 없다는 점을 기록해 두기 위한 열이다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import data as D
from . import features as F
from . import metrics as M

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"
RESULT_DIR = PROJECT_DIR / "results"


def build_model(name: str, seed: int, n_jobs: int):
    """class_weight='balanced': 수가 적은 '반응 있음'을 모델이 무시하지 않게 한다."""
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            n_jobs=n_jobs,
            random_state=seed,
        )
    if name == "logreg":
        return make_pipeline(
            StandardScaler(with_mean=False),
            LogisticRegression(
                C=1.0, max_iter=2000, class_weight="balanced", random_state=seed
            ),
        )
    raise ValueError(f"알 수 없는 모델: {name!r}")


def evaluate_task(
    task: str, df: pd.DataFrame, X: np.ndarray, model_name: str, seed: int, n_jobs: int
) -> tuple[dict, object, pd.DataFrame] | tuple[None, None, None]:
    """한 과제를 학습하고 성능과 분자별 예측값을 돌려준다.

    예측값을 남기는 이유: 요약 지표만 저장하면 나중에 신뢰구간이나
    보정 곡선을 계산할 수 없다. 다시 학습해야 한다.
    """
    labeled = df[task].notna().to_numpy()  # 실험하지 않은 분자(빈칸)는 제외한다
    y_all = df[task].to_numpy()
    sets, masks = {}, {}
    for name in ("train", "valid", "test"):
        mask = labeled & (df["split"] == name).to_numpy()
        masks[name] = mask
        sets[name] = (X[mask], y_all[mask].astype(int))

    # 어느 한쪽 분할에 양성 또는 음성이 아예 없으면 평가 지표를 계산할 수 없다
    if not all(M.evaluable(y) for _, y in sets.values()):
        return None, None, None

    model = build_model(model_name, seed, n_jobs)
    model.fit(*sets["train"])

    scores = {k: model.predict_proba(Xs)[:, 1] for k, (Xs, _) in sets.items()}
    row = M.task_metrics(
        task=task,
        n_train=len(sets["train"][1]),
        y_valid=sets["valid"][1],
        score_valid=scores["valid"],
        y_test=sets["test"][1],
        score_test=scores["test"],
    )
    preds = pd.concat(
        pd.DataFrame(
            {
                "task": task,
                "split": name,
                "smiles": df.loc[masks[name], "smiles"].to_numpy(),
                "y_true": sets[name][1],
                "score": scores[name],
            }
        )
        for name in ("valid", "test")
    )
    return row, model, preds


def main() -> None:
    p = argparse.ArgumentParser(description="Tox21 독성 경로 예측 모델 학습")
    p.add_argument("--model", choices=["rf", "logreg"], default="rf")
    p.add_argument("--features", choices=["morgan", "morgan+desc"], default="morgan")
    p.add_argument("--tasks", nargs="*", default=D.TASKS, help="기본값: 12개 전부")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-jobs", type=int, default=-1, help="-1이면 CPU 전체 사용")
    p.add_argument("--save-models", action="store_true", help="models/에 모델 파일 저장")
    args = p.parse_args()

    df = D.load_processed()
    print(f"분자 {len(df):,}개 | 분할: {df['split'].value_counts().to_dict()}")
    print(f"특징 변환 중: {args.features} ...")
    X = F.featurize(df["smiles"].tolist(), kind=args.features)
    print(f"특징 행렬 {X.shape}\n")

    rows, predictions = [], []
    for task in args.tasks:
        metrics, model, preds = evaluate_task(task, df, X, args.model, args.seed, args.n_jobs)
        if metrics is None:
            print(f"{task:15} 건너뜀 (데이터 부족)")
            continue
        rows.append(metrics)
        predictions.append(preds)
        print(M.format_task_line(metrics))
        if args.save_models:
            MODEL_DIR.mkdir(exist_ok=True)
            joblib.dump(
                {
                    "task": task,
                    "model": model,
                    "features": args.features,
                    "alert_cutoff": metrics["alert_cutoff"],
                    "roc_auc": metrics["roc_auc"],
                    "test_pos_rate": metrics["test_pos_rate"],
                },
                MODEL_DIR / f"{task}.joblib",
            )

    if not rows:
        print("학습한 과제가 없습니다.")
        return

    result = pd.DataFrame(rows)
    RESULT_DIR.mkdir(exist_ok=True)
    tag = f"{args.model}_{args.features.replace('+', '-')}"
    out = RESULT_DIR / f"metrics_{tag}.csv"
    result.to_csv(out, index=False, encoding="utf-8")
    pred_out = RESULT_DIR / f"predictions_{tag}.csv"
    pd.concat(predictions).to_csv(pred_out, index=False, encoding="utf-8")
    print("\n" + M.summarize(result))
    print(f"결과 저장: {out.relative_to(PROJECT_DIR)}")
    print(f"예측값 저장: {pred_out.relative_to(PROJECT_DIR)} (신뢰구간·보정 분석용)")


if __name__ == "__main__":
    main()
