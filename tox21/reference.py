"""모델 점수를 '위험도 순위'로 바꾼다.

왜 필요한가
  보정 분석에서 모든 모델이 확률을 과장한다는 것이 확인됐다.
  특히 GNN은 80~100%라고 말한 분자의 실제 양성률이 33.8%였다.
  확률 숫자를 그대로 보여주면 사용자가 오해한다.

순위는 보정과 무관하게 유효하다
  '검증 분자 782개 중 상위 3%'는 모델이 확률을 과장하든 말든
  '이 분자가 다른 분자들보다 위험해 보인다'는 사실을 그대로 전한다.
  모델의 실제 쓸모(순서 매기기)와도 일치한다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULT_DIR = PROJECT_DIR / "results"

# GUI에서 쓰는 모델 이름 -> 예측값 파일 꼬리표
FILE_TAGS = {"rf": "rf_morgan", "gnn": "gnn_multitask"}


class ReferenceScores:
    """검증 분자들의 점수 분포. 새 분자의 점수가 몇 등인지 알려준다."""

    def __init__(self, kind: str, result_dir: Path = RESULT_DIR) -> None:
        tag = FILE_TAGS.get(kind, kind)
        path = result_dir / f"predictions_{tag}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"예측값 파일이 없습니다: {path.name}\n"
                "학습을 다시 실행하면 생성됩니다."
            )
        df = pd.read_csv(path)
        df = df[df["split"] == "valid"]  # 테스트는 최종 평가용이라 쓰지 않는다
        self.scores: dict[str, np.ndarray] = {
            task: np.sort(group["score"].to_numpy())
            for task, group in df.groupby("task", sort=False)
        }

    def top_percent(self, task: str, score: float) -> float | None:
        """이 점수가 상위 몇 %인가. 100이면 가장 낮고, 0에 가까우면 가장 위험하다."""
        ref = self.scores.get(task)
        if ref is None or len(ref) == 0:
            return None
        below = int(np.searchsorted(ref, score, side="left"))
        return 100.0 * (1 - below / len(ref))

    def label(self, task: str, score: float) -> str:
        pct = self.top_percent(task, score)
        if pct is None:
            return "-"
        if pct < 1:
            return "상위 1% 미만"
        return f"상위 {pct:.0f}%"

    @property
    def n_reference(self) -> int:
        return max((len(v) for v in self.scores.values()), default=0)
