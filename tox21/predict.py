"""분자 하나를 받아 12개 독성 경로의 반응 확률을 예측한다.

실행: .venv\\Scripts\\python -m tox21.predict "CCOc1ccc2nc(S(N)(=O)=O)sc2c1"

예측값과 함께 '이 예측을 믿을 수 있는지'를 반드시 같이 보여준다.
학습 분자들과 전혀 다른 구조가 들어와도 모델은 '모르겠다'고 하지 않고
아무 숫자나 내놓기 때문이다. 그래서 가장 비슷한 학습 분자와의
Tanimoto 유사도를 함께 계산한다(applicability domain).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from . import data as D
from . import features as F

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"
FP_CACHE = MODEL_DIR / "train_fingerprints.npz"

# 유사도 구간은 절대 기준이 아니라 해석을 돕는 눈금이다.
# 분자 지문 기반 Tanimoto에서 0.6 이상은 매우 닮은 분자, 0.4 안팎은 같은 계열 정도,
# 0.25 미만은 학습에서 본 적 없는 종류로 보는 것이 일반적이다.
CONFIDENCE_BANDS = ((0.60, "높음"), (0.40, "보통"), (0.25, "낮음"), (0.0, "범위 밖"))


@dataclass
class TaskPrediction:
    task: str
    probability: float
    alert: bool  # 일반 분자들과 비교해 위험도 상위 10%에 드는가
    roc_auc: float  # 이 과제 모델의 테스트 성능 (예측을 얼마나 믿을지 참고)


@dataclass
class Prediction:
    smiles: str
    canonical: str
    similarity: float  # 가장 비슷한 학습 분자와의 Tanimoto 유사도
    nearest: str  # 그 학습 분자의 SMILES
    tasks: list[TaskPrediction]

    @property
    def confidence(self) -> str:
        return next(name for cut, name in CONFIDENCE_BANDS if self.similarity >= cut)

    @property
    def in_domain(self) -> bool:
        return self.similarity >= CONFIDENCE_BANDS[-2][0]


class DomainChecker:
    """예측을 믿을 수 있는 범위인지 판단한다(applicability domain).

    학습 분자들의 지문만 있으면 되므로 어떤 모델을 쓰든 공통으로 쓸 수 있다.
    """

    def __init__(self, cache: Path = FP_CACHE) -> None:
        if cache.exists():
            cached = np.load(cache, allow_pickle=False)
            self.fps, self.smiles = cached["fps"], cached["smiles"]
            return
        df = D.load_processed()
        smiles = df.loc[df["split"] == "train", "smiles"].tolist()
        self.fps = F.featurize(smiles).astype(np.uint8)
        # dtype=str로 고정해야 한다. object 배열은 pickle 없이 다시 읽을 수 없다.
        self.smiles = np.asarray(smiles, dtype=str)
        cache.parent.mkdir(exist_ok=True)
        np.savez_compressed(cache, fps=self.fps, smiles=self.smiles)

    def nearest(self, query_fp: np.ndarray) -> tuple[float, str]:
        """Tanimoto 유사도가 가장 높은 학습 분자를 찾는다."""
        q = query_fp.astype(np.float32)
        train = self.fps.astype(np.float32)
        common = train @ q
        union = train.sum(axis=1) + q.sum() - common
        with np.errstate(divide="ignore", invalid="ignore"):
            sim = np.where(union > 0, common / union, 0.0)
        best = int(np.argmax(sim))
        return float(sim[best]), str(self.smiles[best])

    def check(self, smiles: str) -> tuple[float, str]:
        return self.nearest(F.featurize([smiles])[0])


class Predictor:
    """저장된 랜덤포레스트 12개를 읽어 예측에 쓴다."""

    name = "랜덤포레스트 + 지문"

    def __init__(self, tasks: list[str] | None = None, model_dir: Path = MODEL_DIR) -> None:
        self.model_dir = model_dir
        wanted = tasks or D.TASKS
        self.bundles: dict[str, dict] = {}
        missing = []
        for task in wanted:
            path = model_dir / f"{task}.joblib"
            if path.exists():
                self.bundles[task] = joblib.load(path)
            else:
                missing.append(task)
        if not self.bundles:
            raise FileNotFoundError(
                "학습된 모델이 없습니다. 먼저 다음을 실행하세요:\n"
                "  .venv\\Scripts\\python -m tox21.train --save-models"
            )
        self.missing = missing
        self.tasks = list(self.bundles)
        self.alert_cutoff = {t: b["alert_cutoff"] for t, b in self.bundles.items()}
        self.roc_auc = {t: b["roc_auc"] for t, b in self.bundles.items()}
        self.domain = DomainChecker()

    def probabilities(self, smiles: str) -> dict[str, float]:
        """과제 이름 -> 반응 확률. GNN 쪽과 같은 형태로 돌려준다."""
        x = self._features(smiles)
        return {t: float(b["model"].predict_proba(x)[0, 1]) for t, b in self.bundles.items()}

    def _features(self, smiles: str) -> np.ndarray:
        canonical = D.canonical_smiles(smiles)
        if canonical is None:
            raise ValueError(f"SMILES를 해석할 수 없습니다: {smiles!r}")
        return F.featurize([canonical])  # (1, 2048)

    def predict(self, smiles: str) -> Prediction:
        canonical = D.canonical_smiles(smiles)
        if canonical is None:
            raise ValueError(f"SMILES를 해석할 수 없습니다: {smiles!r}")

        x = F.featurize([canonical])
        similarity, nearest = self.domain.nearest(x[0])
        rows = []
        for task, bundle in self.bundles.items():
            prob = float(bundle["model"].predict_proba(x)[0, 1])
            rows.append(
                TaskPrediction(
                    task=task,
                    probability=prob,
                    alert=prob >= bundle["alert_cutoff"],
                    roc_auc=bundle["roc_auc"],
                )
            )
        rows.sort(key=lambda r: -r.probability)
        return Prediction(smiles, canonical, similarity, nearest, rows)


def format_report(p: Prediction) -> str:
    lines = [
        f"입력      {p.smiles}",
        f"표준형    {p.canonical}",
        "",
        f"신뢰도    {p.confidence} (학습 분자와 최대 유사도 {p.similarity:.2f})",
        f"          가장 비슷한 학습 분자: {p.nearest}",
    ]
    if not p.in_domain:
        lines.append("          ! 학습 범위 밖입니다. 아래 확률을 신뢰하지 마세요.")
    lines += ["", f"  {'경로':15}{'확률':>7}  {'':10} {'주의':>4}  {'모델 성능':>9}"]
    for row in p.tasks:
        bar = "#" * round(row.probability * 10)
        lines.append(
            f"  {row.task:15}{row.probability:>6.0%}  {bar:10} "
            f"{'[!]' if row.alert else '':>4}  {row.roc_auc:>9.3f}"
        )
    lines += [
        "",
        "확률은 '세포 실험에서 그 경로에 반응할 가능성'이며 사람에 대한 독성이 아닙니다.",
        "[!] 는 일반적인 분자들과 비교해 위험도 상위 10%에 든다는 표시입니다.",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="분자 독성 경로 반응 확률 예측")
    parser.add_argument("smiles", nargs="+", help="예측할 SMILES (여러 개 가능)")
    parser.add_argument("--tasks", nargs="*", default=None, help="기본값: 12개 전부")
    args = parser.parse_args()

    print("모델을 읽는 중...", flush=True)
    predictor = Predictor(args.tasks)
    if predictor.missing:
        print(f"없는 모델은 건너뜁니다: {', '.join(predictor.missing)}")

    failed = False
    for smiles in args.smiles:
        print("\n" + "=" * 62)
        try:
            print(format_report(predictor.predict(smiles)))
        except ValueError as exc:
            # stderr로 보내면 출력 순서가 섞이므로 보고서와 같은 흐름에 적는다
            print(f"입력      {smiles}\n오류      {exc}")
            failed = True
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
