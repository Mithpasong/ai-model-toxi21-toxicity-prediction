"""평가 지표. 랜덤포레스트와 GNN이 같은 기준으로 비교되도록 한 곳에 모아둔다.

지표를 모델별로 따로 구현하면 미묘한 차이 때문에 비교가 불공정해진다.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

TARGET_RECALL = 0.90  # 참고용: 재현율을 이만큼 확보하려면 몇 %를 실험해야 하는지 보기 위함
TOP_FRACTIONS = (0.01, 0.05, 0.10)  # 실험 예산 상위 1% / 5% / 10%


def enrichment(y_true: np.ndarray, score: np.ndarray, k: float) -> tuple[float, float, int]:
    """점수 상위 k%만 실험한다고 할 때의 (농축 계수, 양성 회수율, 실험 개수).

    농축 계수 = (상위 k% 안의 양성 비율) / (전체 양성 비율)
      1.0이면 무작위 선별과 같고, 4.0이면 같은 예산으로 4배 더 찾는다는 뜻이다.
    양성 회수율 = 상위 k% 안에서 찾은 양성 / 전체 양성
    """
    n = len(y_true)
    top_n = max(1, round(n * k))
    order = np.argsort(-score, kind="stable")[:top_n]  # 점수 내림차순
    hits = int(y_true[order].sum())
    base_rate = float(y_true.mean())
    ef = (hits / top_n) / base_rate if base_rate > 0 else float("nan")
    return ef, hits / max(int(y_true.sum()), 1), top_n


def threshold_for_recall(y_true: np.ndarray, score: np.ndarray, target: float) -> float:
    """목표 재현율을 달성하는 임계값 중 가장 높은 값(= 정밀도가 가장 좋은 값)."""
    _, recall, thresholds = precision_recall_curve(y_true, score)
    ok = recall[:-1] >= target  # 마지막 점은 임계값이 없는 끝점이라 제외
    return float(thresholds[ok].max()) if ok.any() else 0.0


def evaluable(y: np.ndarray) -> bool:
    """양성과 음성이 모두 있어야 ROC-AUC 등을 계산할 수 있다."""
    return len(y) > 0 and 0 < y.sum() < len(y)


def task_metrics(
    task: str,
    n_train: int,
    y_valid: np.ndarray,
    score_valid: np.ndarray,
    y_test: np.ndarray,
    score_test: np.ndarray,
) -> dict:
    """한 과제의 평가 결과 한 줄을 만든다."""
    row = {
        "task": task,
        "n_train": n_train,
        "n_test": len(y_test),
        "test_pos": int(y_test.sum()),
        "test_pos_rate": round(float(y_test.mean()), 3),
        "roc_auc": round(roc_auc_score(y_test, score_test), 3),
        "pr_auc": round(average_precision_score(y_test, score_test), 3),
        "valid_roc_auc": round(roc_auc_score(y_valid, score_valid), 3),
    }

    # 실험 예산별 농축 계수
    for k in TOP_FRACTIONS:
        pct = int(k * 100)
        ef, capture, top_n = enrichment(y_test, score_test, k)
        row[f"ef_{pct}"] = round(ef, 2)
        row[f"capture_{pct}"] = round(capture, 3)
        row[f"n_tested_{pct}"] = top_n

    # 참고: 재현율 90%를 맞추려면 몇 %를 실험해야 하는가
    cut = threshold_for_recall(y_valid, score_valid, TARGET_RECALL)
    row["rec90_flagged"] = round(float((score_test >= cut).mean()), 3)

    # 예측 화면에서 '주의' 표시 기준으로 쓸 값.
    # 검증 분자들의 점수 상위 10%에 해당하는 점수이므로
    # "일반적인 분자들과 비교해 위험도 상위 10%에 든다"는 뜻이 된다.
    row["alert_cutoff"] = round(float(np.quantile(score_valid, 0.90)), 4)
    return row


def summarize(result) -> str:
    """결과 표를 사람이 읽을 요약문으로 바꾼다."""
    return (
        f"{len(result)}개 과제 평균\n"
        f"  ROC-AUC {result['roc_auc'].mean():.3f} | PR-AUC {result['pr_auc'].mean():.3f}\n"
        f"  농축 계수  상위1% {result['ef_1'].mean():.2f}배 | "
        f"상위5% {result['ef_5'].mean():.2f}배 | 상위10% {result['ef_10'].mean():.2f}배\n"
        f"  상위10%만 실험해도 독성 후보의 {result['capture_10'].mean():.0%}를 찾아낸다\n"
        f"  (참고) 재현율 90%를 맞추려면 평균 {result['rec90_flagged'].mean():.0%}를 실험해야 한다"
    )


def format_task_line(m: dict) -> str:
    return (
        f"{m['task']:15} ROC-AUC {m['roc_auc']:.3f} | PR-AUC {m['pr_auc']:.3f} "
        f"| EF 상위1% {m['ef_1']:>5.2f}배  상위10% {m['ef_10']:>5.2f}배 "
        f"(상위10%에서 양성 {m['capture_10']:.0%} 회수)"
    )
