"""분자 독성 예측 데모 (tkinter GUI)

SMILES를 입력하고 [예측]을 누르면 선택한 AI 모델이 12개 독성 경로의
반응 가능성을 계산한다. 구조 그림과 물성은 입력 즉시 보여주고,
예측은 버튼을 눌렀을 때만 실행한다.

실행: .venv\\Scripts\\python app/smiles_viewer.py

모델 선택
  랜덤포레스트 : 지문 2048칸 -> 과제별 모델 12개 (파일 263MB, 처음 한 번 10~20초)
  GNN          : 그래프 -> 한 모델이 12개 동시 출력 (파일 1MB, 바로 읽힘)
  둘 다        : 같은 분자에 대한 두 모델의 답을 나란히 비교

확률 대신 순위를 앞세우는 이유
  보정 분석(results/calibration.csv) 결과 모든 모델이 확률을 과장했다.
  GNN은 '80~100%'라고 한 분자의 실제 양성률이 33.8%였고,
  랜덤포레스트만 81.2%로 비교적 맞았다.
  순위('검증 분자 중 상위 3%')는 보정 상태와 무관하게 유효하므로 이쪽을 크게 쓴다.
"""

from __future__ import annotations

import csv
import io
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from PIL import Image, ImageTk
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Draw, Lipinski, rdMolDescriptors

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))  # tox21 패키지를 불러오기 위해

RDLogger.DisableLog("rdApp.*")  # 잘못된 SMILES 경고는 GUI에서 직접 처리한다

TOX21_CSV = PROJECT_DIR / "data" / "raw" / "tox21.csv"
IMG_SIZE = (420, 340)

EXAMPLES = [
    ("아스피린", "CC(=O)OC1=CC=CC=C1C(=O)O"),
    ("카페인", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"),
    ("에톡졸아마이드", "CCOc1ccc2nc(S(N)(=O)=O)sc2c1"),
    ("신규 분자 (데이터 외)", "CC(C)Cc1ccc(cc1)C(C)C(=O)NC1CCCCC1"),
]

TOX21_TASKS = [
    ("NR-AR", "남성호르몬 수용체"),
    ("NR-AR-LBD", "남성호르몬 수용체(결합부위)"),
    ("NR-AhR", "외부 독성물질 감지 수용체"),
    ("NR-Aromatase", "호르몬 전환 효소"),
    ("NR-ER", "여성호르몬 수용체"),
    ("NR-ER-LBD", "여성호르몬 수용체(결합부위)"),
    ("NR-PPAR-gamma", "지방·당 대사 수용체"),
    ("SR-ARE", "산화 스트레스 방어"),
    ("SR-ATAD5", "DNA 복제 이상"),
    ("SR-HSE", "열 충격 반응"),
    ("SR-MMP", "미토콘드리아 손상"),
    ("SR-p53", "DNA 손상·암 억제"),
]

MODEL_CHOICES = [("랜덤포레스트", "rf"), ("GNN", "gnn"), ("둘 다", "both")]
MODEL_LABEL = {"rf": "랜덤포레스트", "gnn": "GNN"}
ACTUAL_TEXT = {"1": "반응 있음", "0": "반응 없음", "": "미실시"}

# 보정 분석에서 확인된 각 모델의 확률 신뢰도 (results/calibration.csv)
CALIBRATION_NOTE = {
    "rf": "랜덤포레스트의 확률은 비교적 정확합니다 (88%라고 한 분자의 실제 양성률 81%).",
    "gnn": "GNN의 확률은 크게 부풀려져 있습니다 (89%라고 한 분자의 실제 양성률 34%). 순위를 보세요.",
}


def load_tox21() -> dict[str, dict[str, str]]:
    """Tox21 CSV를 표준형 SMILES로 색인한다. 파일이 없으면 빈 사전."""
    if not TOX21_CSV.exists():
        return {}
    table: dict[str, dict[str, str]] = {}
    with TOX21_CSV.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            mol = Chem.MolFromSmiles(row["smiles"])
            if mol is not None:
                table.setdefault(Chem.MolToSmiles(mol), row)
    return table


def render(mol: Chem.Mol) -> Image.Image:
    """분자를 PNG로 그린다. Cairo를 쓸 수 없으면 기본 렌더러로 대체."""
    try:
        drawer = Draw.rdMolDraw2D.MolDraw2DCairo(*IMG_SIZE)
        drawer.drawOptions().clearBackground = True
        Draw.rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
        drawer.FinishDrawing()
        return Image.open(io.BytesIO(drawer.GetDrawingText()))
    except Exception:
        return Draw.MolToImage(mol, size=IMG_SIZE)


def describe(mol: Chem.Mol) -> list[tuple[str, str]]:
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    # Lipinski's rule of five: 경구 투여 약물이 되기 쉬운 조건
    violations = sum([mw > 500, logp > 5, hbd > 5, hba > 10])
    return [
        ("분자식", rdMolDescriptors.CalcMolFormula(mol)),
        ("분자량", f"{mw:.1f} g/mol"),
        ("원자 수", str(mol.GetNumHeavyAtoms())),
        ("고리 수", str(rdMolDescriptors.CalcNumRings(mol))),
        ("logP", f"{logp:.2f}"),
        ("TPSA", f"{Descriptors.TPSA(mol):.1f}"),
        ("Lipinski 위반", f"{violations} / 4"),
    ]


class ModelHub:
    """모델을 필요할 때 한 번만 읽어 두는 보관소.

    랜덤포레스트는 263MB라 읽는 데 시간이 걸리므로 작업 스레드에서 처리한다.
    """

    def __init__(self) -> None:
        self.models: dict[str, object] = {}
        self.ranks: dict[str, object] = {}  # 점수를 순위로 바꾸는 기준 분포
        self.errors: dict[str, str] = {}
        self.domain = None
        self.lock = threading.Lock()

    def load(self, kind: str) -> object:
        """kind: 'rf' 또는 'gnn'. 실패하면 RuntimeError."""
        with self.lock:
            if kind in self.models:
                return self.models[kind]
            if kind in self.errors:
                raise RuntimeError(self.errors[kind])
            try:
                if kind == "rf":
                    from tox21.predict import Predictor

                    model = Predictor()
                    self.domain = model.domain
                else:
                    from tox21.gnn import GnnPredictor

                    model = GnnPredictor()
                    if self.domain is None:
                        from tox21.predict import DomainChecker

                        self.domain = DomainChecker()
            except Exception as exc:  # 모델 미학습, torch 미설치 등
                self.errors[kind] = str(exc)
                raise RuntimeError(str(exc)) from exc
            self.models[kind] = model
            try:
                from tox21.reference import ReferenceScores

                self.ranks[kind] = ReferenceScores(kind)
            except Exception:
                self.ranks[kind] = None  # 순위 없이 확률만 표시한다
            return model

    def is_loaded(self, kind: str) -> bool:
        return kind in self.models


class Viewer(ttk.Frame):
    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master, padding=10)
        self.tox21 = load_tox21()
        self.hub = ModelHub()
        self.queue: queue.Queue = queue.Queue()
        self.photo: ImageTk.PhotoImage | None = None  # 가비지 컬렉션 방지
        self.job = 0  # 예측 요청 번호. 뒤늦게 도착한 결과를 버리는 데 쓴다
        self.busy = False
        # 기본값은 랜덤포레스트. GNN보다 성능이 나아서가 아니라(둘은 구별 불가)
        # 확률 보정이 훨씬 양호하고 실행할 때마다 같은 답을 주기 때문이다.
        self.model_kind = tk.StringVar(value="rf")

        self._build()
        self.after(100, self._drain)
        self.draw(EXAMPLES[0][1])

    # ----- 화면 구성 -----

    def _build(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)

        top = ttk.Frame(self)
        top.grid(row=0, column=0, sticky="ew")
        top.columnconfigure(1, weight=1)
        ttk.Label(top, text="SMILES").grid(row=0, column=0, padx=(0, 8))
        self.entry = ttk.Entry(top, font=("Consolas", 11))
        self.entry.grid(row=0, column=1, sticky="ew")
        self.entry.bind("<Return>", lambda _e: self.predict())
        self.entry.bind("<KeyRelease>", self._on_typed)

        pick = ttk.Frame(top)
        pick.grid(row=0, column=2, padx=(12, 8))
        ttk.Label(pick, text="모델").pack(side="left", padx=(0, 6))
        for label, kind in MODEL_CHOICES:
            ttk.Radiobutton(
                pick, text=label, value=kind, variable=self.model_kind, command=self._on_model_change
            ).pack(side="left", padx=2)

        self.predict_button = ttk.Button(top, text="예측", command=self.predict, width=10)
        self.predict_button.grid(row=0, column=3)

        self.progress = ttk.Progressbar(self, mode="indeterminate")
        self.progress.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        self.progress.grid_remove()  # 예측 중에만 보인다

        ex = ttk.Frame(self)
        ex.grid(row=2, column=0, sticky="w", pady=(8, 10))
        ttk.Label(ex, text="예시:").pack(side="left", padx=(0, 6))
        for name, smi in EXAMPLES:
            ttk.Button(ex, text=name, command=lambda s=smi: self.draw(s)).pack(side="left", padx=2)
        ttk.Label(ex, text="(예시를 고른 뒤 [예측]을 누르세요)", foreground="#888").pack(
            side="left", padx=(10, 0)
        )

        body = ttk.Frame(self)
        body.grid(row=3, column=0, sticky="nsew")
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        left = ttk.Frame(body)
        left.grid(row=0, column=0, sticky="nw")
        pic = ttk.LabelFrame(left, text="분자 구조", padding=6)
        pic.pack()
        self.canvas = tk.Label(pic, background="white", width=IMG_SIZE[0], height=IMG_SIZE[1])
        self.canvas.pack()

        prop = ttk.LabelFrame(left, text="물성", padding=6)
        prop.pack(fill="x", pady=(8, 0))
        prop.columnconfigure(1, weight=1)
        self.prop_rows = []
        for i in range(len(describe(Chem.MolFromSmiles("C")))):
            key = ttk.Label(prop, anchor="w", foreground="#555")
            key.grid(row=i, column=0, sticky="w", padx=(0, 10))
            val = ttk.Label(prop, anchor="w", font=("Consolas", 9))
            val.grid(row=i, column=1, sticky="w")
            self.prop_rows.append((key, val))

        right = ttk.Frame(body)
        right.grid(row=0, column=1, sticky="nsew", padx=(12, 0))
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)

        trust = ttk.LabelFrame(right, text="예측 신뢰도", padding=6)
        trust.grid(row=0, column=0, sticky="ew")
        self.trust_label = ttk.Label(trust, anchor="w", wraplength=620)
        self.trust_label.pack(fill="x")

        box = ttk.LabelFrame(right, text="독성 경로별 결과", padding=6)
        box.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        box.columnconfigure(0, weight=1)
        box.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(
            box, columns=("path", "rf", "gnn", "actual"), show="headings", height=13
        )
        for col, title, width, anchor in (
            ("path", "실험 경로", 230, "w"),
            ("rf", "랜덤포레스트", 150, "center"),
            ("gnn", "GNN", 150, "center"),
            ("actual", "Tox21 실제", 95, "center"),
        ):
            self.tree.heading(col, text=title)
            self.tree.column(col, width=width, anchor=anchor)
        self.tree.grid(row=0, column=0, sticky="nsew")
        self.tree.tag_configure("alert", foreground="#c0392b")
        self.tree.tag_configure("quiet", foreground="#333")
        self.legend = ttk.Label(box, foreground="#666", wraplength=620)
        self.legend.grid(row=1, column=0, sticky="w", pady=(6, 0))

        self.status = ttk.Label(self, anchor="w")
        self.status.grid(row=4, column=0, sticky="ew", pady=(8, 0))

    # ----- 입력 -----

    def _on_typed(self, _event: tk.Event) -> None:
        """입력이 바뀌면 이전 예측 결과는 더 이상 맞지 않으므로 지운다."""
        if self.tree.get_children():
            self._clear_results("입력이 바뀌었습니다. [예측]을 누르세요.")

    def _on_model_change(self) -> None:
        self._clear_results("모델이 바뀌었습니다. [예측]을 누르세요.")

    def draw(self, smiles: str) -> Chem.Mol | None:
        """구조 그림과 물성만 갱신한다. 예측은 하지 않는다."""
        smiles = smiles.strip()
        if self.entry.get().strip() != smiles:
            self.entry.delete(0, "end")
            self.entry.insert(0, smiles)

        if not smiles:
            self._fail("SMILES를 입력하세요.")
            return None
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            self._fail("SMILES를 해석할 수 없습니다. 괄호나 원자 기호를 확인하세요.")
            return None

        self.photo = ImageTk.PhotoImage(render(mol))
        self.canvas.configure(image=self.photo, text="")
        for (key, val), (name, value) in zip(self.prop_rows, describe(mol)):
            key.configure(text=name)
            val.configure(text=value)
        self._clear_results("[예측]을 누르면 결과가 나옵니다.")
        return mol

    # ----- 예측 -----

    def predict(self) -> None:
        if self.busy:
            return
        mol = self.draw(self.entry.get())
        if mol is None:
            return

        canonical = Chem.MolToSmiles(mol)
        kinds = ["rf", "gnn"] if self.model_kind.get() == "both" else [self.model_kind.get()]
        loading = [k for k in kinds if not self.hub.is_loaded(k) and k not in self.hub.errors]

        self.job += 1
        self.busy = True
        self.predict_button.state(["disabled"])
        self.progress.grid()
        self.progress.start(12)
        if "rf" in loading:
            self._set_status("랜덤포레스트 모델을 처음 읽는 중입니다 (263MB, 10~20초)...", "#8a6d00")
        elif loading:
            self._set_status(f"{MODEL_LABEL[loading[0]]} 모델을 읽는 중...", "#8a6d00")
        else:
            self._set_status("예측 중...", "#8a6d00")

        threading.Thread(
            target=self._worker, args=(self.job, kinds, canonical), daemon=True
        ).start()

    def _worker(self, job: int, kinds: list[str], canonical: str) -> None:
        """모델 읽기와 예측을 작업 스레드에서 처리한다. 위젯은 건드리지 않는다."""
        probs: dict[str, dict[str, float]] = {}
        notes: list[str] = []
        for kind in kinds:
            try:
                model = self.hub.load(kind)
            except RuntimeError as exc:
                notes.append(f"{MODEL_LABEL[kind]}: {exc}")
                continue
            try:
                probs[kind] = model.probabilities(canonical)
            except Exception as exc:
                notes.append(f"{MODEL_LABEL[kind]} 예측 실패: {exc}")

        domain = None
        if self.hub.domain is not None:
            try:
                domain = self.hub.domain.check(canonical)
            except Exception as exc:
                notes.append(f"유사도 계산 실패: {exc}")
        self.queue.put((job, canonical, probs, notes, domain))

    def _drain(self) -> None:
        """작업 스레드가 올린 결과를 메인 스레드에서 처리한다."""
        try:
            while True:
                job, canonical, probs, notes, domain = self.queue.get_nowait()
                if job == self.job:  # 더 최근 요청이 있으면 버린다
                    self._finish(canonical, probs, notes, domain)
        except queue.Empty:
            pass
        self.after(100, self._drain)

    def _finish(self, canonical: str, probs: dict, notes: list[str], domain) -> None:
        self.progress.stop()
        self.progress.grid_remove()
        self.predict_button.state(["!disabled"])
        self.busy = False

        self._fill_trust(domain, notes)
        self._fill_table(canonical, probs)
        self._fill_legend(probs)
        if probs:
            used = ", ".join(MODEL_LABEL[k] for k in probs)
            self._set_status(f"{used} 예측 완료", "#196f3d")
        else:
            self._set_status(
                "사용할 수 있는 모델이 없습니다. README의 학습 명령을 먼저 실행하세요.", "#c0392b"
            )

    # ----- 결과 표시 -----

    def _fill_trust(self, domain, notes: list[str]) -> None:
        lines = []
        if domain is not None:
            sim, nearest = domain
            from tox21.predict import CONFIDENCE_BANDS

            band = next(name for cut, name in CONFIDENCE_BANDS if sim >= cut)
            lines.append(f"신뢰도 {band} — 학습 분자와 최대 유사도 {sim:.2f}")
            if sim >= 0.999:
                lines.append("이 분자는 학습에 쓰였습니다. 외운 답이므로 실력 평가에 쓸 수 없습니다.")
            elif sim < 0.25:
                lines.append("학습 범위 밖입니다. 아래 결과를 신뢰하지 마세요.")
            lines.append(f"가장 비슷한 학습 분자: {nearest}")
        self.trust_label.configure(
            text="\n".join(lines + notes), foreground="#c0392b" if notes else "#333"
        )

    def _fill_table(self, canonical: str, probs: dict[str, dict[str, float]]) -> None:
        self.tree.delete(*self.tree.get_children())
        if not probs:
            return
        actual = self.tox21.get(canonical)

        # 선택하지 않은 모델의 열은 숨긴다
        visible = ["path"] + [k for k in ("rf", "gnn") if k in probs]
        self.tree["displaycolumns"] = (*visible, "actual")

        # 표시 순서는 확률이 높은 순. '둘 다'면 두 모델 평균 기준.
        def score(task: str) -> float:
            values = [p[task] for p in probs.values() if task in p]
            return -sum(values) / len(values) if values else 0.0

        alert = 0
        for task, korean in sorted(TOX21_TASKS, key=lambda item: score(item[0])):
            cells, flagged = [], False
            for kind in ("rf", "gnn"):
                if kind not in probs or task not in probs[kind]:
                    cells.append("-")
                    continue
                prob = probs[kind][task]
                cutoff = getattr(self.hub.models[kind], "alert_cutoff", {}).get(task, 1.0)
                hit = prob >= cutoff
                flagged = flagged or hit
                # 순위를 앞세우고 확률은 괄호 안에 둔다 (확률은 과장되는 경향이 있다)
                ranker = self.hub.ranks.get(kind)
                rank = ranker.label(task, prob) if ranker is not None else ""
                text = f"{rank} ({prob:.0%})" if rank else f"{prob:.0%}"
                cells.append(text + (" [!]" if hit else ""))
            alert += int(flagged)
            self.tree.insert(
                "",
                "end",
                values=(
                    f"{task} · {korean}",
                    cells[0],
                    cells[1],
                    ACTUAL_TEXT.get(actual.get(task, ""), "미실시") if actual else "데이터 없음",
                ),
                tags=("alert" if flagged else "quiet",),
            )

        note = f"주의 표시 {alert}개 / 12개 경로"
        if actual:
            note += f"   ·   Tox21 수록 분자 (mol_id {actual['mol_id']})"
        self.tree.heading("path", text=f"실험 경로      [{note}]")

    def _fill_legend(self, probs: dict) -> None:
        """표 아래 설명. 쓰는 모델에 따라 확률을 얼마나 믿을지 알려준다."""
        if not probs:
            self.legend.configure(text="")
            return
        ranker = next((self.hub.ranks.get(k) for k in probs if self.hub.ranks.get(k)), None)
        text = (
            f"'상위 x%'는 검증 분자 {ranker.n_reference}개와 비교한 위험도 순위이고, "
            "괄호 안은 모델이 낸 확률입니다. "
            if ranker
            else "괄호 안은 모델이 낸 확률입니다. "
        )
        text += "[!] 는 위험도 상위 10%에 든다는 표시입니다.\n"
        text += " ".join(CALIBRATION_NOTE[k] for k in probs if k in CALIBRATION_NOTE)
        text += "\n세포 실험에서 해당 경로에 반응할 가능성이며 사람에 대한 독성이 아닙니다."
        self.legend.configure(text=text)

    # ----- 상태 -----

    def _clear_results(self, message: str) -> None:
        self.tree.delete(*self.tree.get_children())
        self.tree.heading("path", text="실험 경로")
        self.trust_label.configure(text="")
        self.legend.configure(text="")
        self._set_status(message, "#666")

    def _set_status(self, text: str, colour: str) -> None:
        self.status.configure(text=text, foreground=colour)

    def _fail(self, message: str) -> None:
        self.photo = None
        self.canvas.configure(image="", text="(구조 없음)", foreground="#999")
        for key, val in self.prop_rows:
            key.configure(text="")
            val.configure(text="")
        self._clear_results(message)
        self._set_status(message, "#c0392b")


def main() -> None:
    root = tk.Tk()
    root.title("분자 독성 예측 데모 — Tox21")
    root.minsize(1180, 780)
    if root.tk.call("tk", "windowingsystem") == "win32":
        root.option_add("*Font", ("Malgun Gothic", 10))
        ttk.Style().configure("Treeview", font=("Malgun Gothic", 9))
    Viewer(root).pack(fill="both", expand=True)
    root.mainloop()


if __name__ == "__main__":
    main()
