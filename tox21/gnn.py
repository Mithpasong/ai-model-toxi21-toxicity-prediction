"""그래프 신경망(GNN)으로 12개 독성 경로를 한 번에 학습한다.

실행: .venv\\Scripts\\python -m tox21.gnn

랜덤포레스트와의 차이
  랜덤포레스트: 분자 -> 지문 2048칸(고정) -> 과제별 모델 12개
  GNN:          분자 -> 그래프 -> 학습으로 요약 -> 한 모델이 12개 확률을 동시에 출력

멀티태스크로 만든 이유
  과제별 양성이 189~961개뿐이라 따로 학습하면 데이터가 부족하다.
  '분자를 읽는 부분'은 7,800개 전부로 함께 학습하고
  '판정하는 부분'만 과제별로 갈라 놓으면 적은 라벨을 서로 보완할 수 있다.
  실험하지 않은 빈칸은 손실 계산에서 제외한다(마스킹).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from . import data as D
from . import graph as G
from . import metrics as M

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"
RESULT_DIR = PROJECT_DIR / "results"

POS_WEIGHT_CAP = 25.0  # 양성이 극히 적은 과제에서 가중치가 폭주하지 않게 제한


class MolDataset(Dataset):
    def __init__(self, smiles: list[str], labels: np.ndarray) -> None:
        self.graphs = [G.to_graph(s) for s in smiles]
        self.labels = np.nan_to_num(labels, nan=0.0).astype(np.float32)
        self.mask = (~np.isnan(labels)).astype(np.float32)  # 1이면 실험한 값, 0이면 빈칸

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, i: int):
        return self.graphs[i], self.labels[i], self.mask[i]


def collate(batch):
    """여러 분자를 하나의 큰 그래프로 이어 붙인다.

    분자마다 원자 수가 달라 길이를 맞출 수 없으므로, 전부 연결하고
    'batch' 벡터로 어느 원자가 어느 분자인지 표시하는 방식을 쓴다.
    """
    graphs, labels, masks = zip(*batch)
    atoms, edges, bonds, index = [], [], [], []
    offset = 0
    for i, g in enumerate(graphs):
        atoms.append(torch.from_numpy(g.atoms))
        edges.append(torch.from_numpy(g.edges) + offset)  # 원자 번호를 이어붙인 만큼 밀어준다
        bonds.append(torch.from_numpy(g.bonds))
        index.append(torch.full((g.n_atoms,), i, dtype=torch.long))
        offset += g.n_atoms
    return {
        "atoms": torch.cat(atoms),
        "edges": torch.cat(edges, dim=1),
        "bonds": torch.cat(bonds),
        "batch": torch.cat(index),
        "n_graphs": len(graphs),
        "labels": torch.from_numpy(np.stack(labels)),
        "mask": torch.from_numpy(np.stack(masks)),
    }


class MessagePassing(nn.Module):
    """이웃 원자의 정보를 모아 자기 숫자를 갱신하는 한 층.

    지문에서 '해시로 이웃을 섞던' 자리를, 학습되는 가중치로 바꾼 것이다.
    """

    def __init__(self, hidden: int, bond_dim: int) -> None:
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(hidden + bond_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden)
        )
        self.update = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU())
        self.norm = nn.BatchNorm1d(hidden)

    def forward(self, h: torch.Tensor, edges: torch.Tensor, bonds: torch.Tensor) -> torch.Tensor:
        if edges.shape[1] == 0:  # 결합이 없는 분자만 담긴 배치
            agg = torch.zeros_like(h)
        else:
            src, dst = edges[0], edges[1]
            msg = self.message(torch.cat([h[src], bonds], dim=1))
            agg = torch.zeros_like(h).index_add_(0, dst, msg)  # 도착 원자별로 합산
        out = self.update(torch.cat([h, agg], dim=1))
        return self.norm(h + out)  # 잔차 연결: 원래 정보를 잃지 않게 더해준다


class ToxGNN(nn.Module):
    def __init__(
        self,
        n_tasks: int,
        hidden: int = 128,
        layers: int = 3,
        dropout: float = 0.2,
        atom_dim: int = G.ATOM_DIM,
        bond_dim: int = G.BOND_DIM,
    ) -> None:
        super().__init__()
        self.embed = nn.Linear(atom_dim, hidden)
        self.layers = nn.ModuleList(MessagePassing(hidden, bond_dim) for _ in range(layers))
        # 분자를 읽는 부분(위)은 12개 과제가 공유하고, 아래 head만 과제별로 갈라진다
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_tasks),
        )

    def forward(self, b: dict) -> torch.Tensor:
        h = self.embed(b["atoms"])
        for layer in self.layers:
            h = layer(h, b["edges"], b["bonds"])

        # 원자별 숫자를 분자 하나의 숫자로 합친다(평균과 최대를 같이 쓴다)
        n, idx = b["n_graphs"], b["batch"]
        expand = idx.unsqueeze(-1).expand_as(h)
        total = torch.zeros(n, h.shape[1], device=h.device).index_add_(0, idx, h)
        count = torch.zeros(n, device=h.device).index_add_(0, idx, torch.ones_like(idx, dtype=h.dtype))
        mean = total / count.clamp(min=1).unsqueeze(-1)
        peak = h.new_full((n, h.shape[1]), float("-inf")).scatter_reduce_(
            0, expand, h, reduce="amax", include_self=False
        )
        return self.head(torch.cat([mean, torch.nan_to_num(peak, neginf=0.0)], dim=1))


def pos_weights(labels: np.ndarray) -> torch.Tensor:
    """과제별로 (음성 수 / 양성 수). 적은 쪽 클래스를 무시하지 않게 하는 가중치.

    랜덤포레스트의 class_weight='balanced'와 같은 역할이다.
    """
    weights = []
    for col in labels.T:
        pos = np.nansum(col == 1)
        neg = np.nansum(col == 0)
        weights.append(min(neg / pos, POS_WEIGHT_CAP) if pos else 1.0)
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: str) -> np.ndarray:
    model.eval()
    out = []
    for batch in loader:
        batch = move(batch, device)
        out.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.concatenate(out)


def move(batch: dict, device: str) -> dict:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def mean_roc(y: np.ndarray, score: np.ndarray) -> float:
    """빈칸을 제외하고 과제별 ROC-AUC를 구해 평균한다. 조기 종료 기준으로 쓴다."""
    from sklearn.metrics import roc_auc_score

    scores = []
    for t in range(y.shape[1]):
        keep = ~np.isnan(y[:, t])
        yt = y[keep, t]
        if M.evaluable(yt):
            scores.append(roc_auc_score(yt, score[keep, t]))
    return float(np.mean(scores)) if scores else float("nan")


class GnnPredictor:
    """학습해 둔 GNN으로 분자 하나를 예측한다. GUI와 CLI가 함께 쓴다."""

    name = "GNN 멀티태스크"

    def __init__(self, path: Path | None = None, device: str | None = None) -> None:
        path = path or MODEL_DIR / "gnn_multitask.pt"
        if not path.exists():
            raise FileNotFoundError(
                "학습된 GNN이 없습니다. 먼저 다음을 실행하세요:\n"
                "  .venv\\Scripts\\python -m tox21.gnn --save-model"
            )
        bundle = torch.load(path, map_location="cpu", weights_only=False)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tasks: list[str] = bundle["tasks"]
        self.alert_cutoff: dict[str, float] = bundle["alert_cutoff"]
        self.roc_auc: dict[str, float] = bundle["roc_auc"]
        self.model = ToxGNN(len(self.tasks), **bundle["config"]).to(self.device)
        self.model.load_state_dict(bundle["state_dict"])
        self.model.eval()

    @torch.no_grad()
    def probabilities(self, smiles: str) -> dict[str, float]:
        """과제 이름 -> 반응 확률. 랜덤포레스트 쪽 Predictor와 같은 이름·형태를 쓴다."""
        graph = G.to_graph(smiles)  # 해석 실패 시 여기서 ValueError
        zeros = np.zeros((1, len(self.tasks)), dtype=np.float32)
        batch = move(collate([(graph, zeros[0], zeros[0])]), self.device)
        probs = torch.sigmoid(self.model(batch))[0].cpu().numpy()
        return {task: float(p) for task, p in zip(self.tasks, probs)}


def main() -> None:
    p = argparse.ArgumentParser(description="GNN 멀티태스크 독성 예측 학습")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=25, help="검증 성능이 이만큼 안 오르면 중단")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save-model", action="store_true")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    df = D.load_processed()
    tasks = D.TASKS
    sets = {}
    for name in ("train", "valid", "test"):
        part = df[df["split"] == name]
        sets[name] = MolDataset(part["smiles"].tolist(), part[tasks].to_numpy(dtype=np.float32))
    print(f"분자 {len(df):,}개 | " + " ".join(f"{k} {len(v)}" for k, v in sets.items()))
    print(f"장치 {args.device} | 원자 특징 {G.ATOM_DIM}개, 결합 특징 {G.BOND_DIM}개")

    loaders = {
        name: DataLoader(
            ds, batch_size=args.batch_size, shuffle=(name == "train"), collate_fn=collate
        )
        for name, ds in sets.items()
    }

    model = ToxGNN(len(tasks), args.hidden, args.layers, args.dropout).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"모델 파라미터 {n_params:,}개\n")

    def with_blanks(name: str) -> np.ndarray:
        """빈칸을 0으로 채워 둔 라벨을 다시 NaN으로 되돌린다."""
        y = sets[name].labels.copy()
        y[sets[name].mask == 0] = np.nan
        return y

    # 빈칸을 0으로 센 채 가중치를 구하면 음성 수가 부풀려지므로 NaN 상태에서 계산한다
    loss_fn = nn.BCEWithLogitsLoss(
        reduction="none", pos_weight=pos_weights(with_blanks("train")).to(args.device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    y_valid_raw = with_blanks("valid")

    best = {"roc": -1.0, "epoch": 0, "state": None}
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch in loaders["train"]:
            batch = move(batch, args.device)
            logits = model(batch)
            # 빈칸(mask=0)은 손실에서 제외한다
            loss_all = loss_fn(logits, batch["labels"]) * batch["mask"]
            loss = loss_all.sum() / batch["mask"].sum().clamp(min=1)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * batch["n_graphs"]
        scheduler.step()

        roc = mean_roc(y_valid_raw, predict(model, loaders["valid"], args.device))
        if roc > best["roc"]:
            best = {
                "roc": roc,
                "epoch": epoch,
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            }
            flag = " *"
        else:
            flag = ""
        if epoch % 5 == 0 or flag:
            print(
                f"epoch {epoch:3}/{args.epochs}  손실 {total / len(sets['train']):.4f}  "
                f"검증 평균 ROC-AUC {roc:.4f}{flag}"
            )
        if epoch - best["epoch"] >= args.patience:
            print(f"\n{args.patience}에폭 동안 개선이 없어 중단합니다.")
            break

    print(f"\n최고 검증 ROC-AUC {best['roc']:.4f} (epoch {best['epoch']}) | "
          f"학습 시간 {time.time() - started:.0f}초")
    model.load_state_dict(best["state"])

    # 평가는 랜덤포레스트와 완전히 같은 함수를 쓴다
    score_valid = predict(model, loaders["valid"], args.device)
    score_test = predict(model, loaders["test"], args.device)
    y_test_raw = with_blanks("test")
    y_train_mask = sets["train"].mask

    smiles = {name: df.loc[df["split"] == name, "smiles"].to_numpy() for name in ("valid", "test")}
    rows, predictions = [], []
    for t, task in enumerate(tasks):
        kv, kt = ~np.isnan(y_valid_raw[:, t]), ~np.isnan(y_test_raw[:, t])
        yv, yt = y_valid_raw[kv, t].astype(int), y_test_raw[kt, t].astype(int)
        if not (M.evaluable(yv) and M.evaluable(yt)):
            print(f"{task:15} 건너뜀 (데이터 부족)")
            continue
        row = M.task_metrics(
            task=task,
            n_train=int(y_train_mask[:, t].sum()),
            y_valid=yv,
            score_valid=score_valid[kv, t],
            y_test=yt,
            score_test=score_test[kt, t],
        )
        rows.append(row)
        print(M.format_task_line(row))
        # 분자별 예측값도 남긴다 (신뢰구간·보정 분석용)
        for name, keep, y in (("valid", kv, yv), ("test", kt, yt)):
            predictions.append(
                pd.DataFrame(
                    {
                        "task": task,
                        "split": name,
                        "smiles": smiles[name][keep],
                        "y_true": y,
                        "score": (score_valid if name == "valid" else score_test)[keep, t],
                    }
                )
            )

    result = pd.DataFrame(rows)
    RESULT_DIR.mkdir(exist_ok=True)
    out = RESULT_DIR / "metrics_gnn_multitask.csv"
    result.to_csv(out, index=False, encoding="utf-8")
    pred_out = RESULT_DIR / "predictions_gnn_multitask.csv"
    pd.concat(predictions).to_csv(pred_out, index=False, encoding="utf-8")
    print("\n" + M.summarize(result))
    print(f"결과 저장: {out.relative_to(PROJECT_DIR)}")
    print(f"예측값 저장: {pred_out.relative_to(PROJECT_DIR)} (신뢰구간·보정 분석용)")

    if args.save_model:
        MODEL_DIR.mkdir(exist_ok=True)
        path = MODEL_DIR / "gnn_multitask.pt"
        torch.save(
            {
                "state_dict": best["state"],
                "config": {
                    "hidden": args.hidden,
                    "layers": args.layers,
                    "dropout": args.dropout,
                    "atom_dim": G.ATOM_DIM,
                    "bond_dim": G.BOND_DIM,
                },
                "tasks": tasks,
                "alert_cutoff": {r["task"]: r["alert_cutoff"] for r in rows},
                "roc_auc": {r["task"]: r["roc_auc"] for r in rows},
            },
            path,
        )
        print(f"모델 저장: {path.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
