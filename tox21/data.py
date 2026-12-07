"""Tox21 데이터 정제와 분할.

핵심 처리 세 가지
1) SMILES를 표준형으로 바꾼다  - 같은 분자를 다르게 적은 경우를 하나로 모으기 위해
2) 중복 분자를 합친다          - 같은 분자가 학습/평가 양쪽에 들어가면 성능이 부풀려진다
3) 골격(scaffold) 기준으로 나눈다 - 무작위 분할은 실제 신약 개발 상황보다 쉬워서 성능을 과대평가한다
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_CSV = PROJECT_DIR / "data" / "raw" / "tox21.csv"
CLEAN_CSV = PROJECT_DIR / "data" / "processed" / "tox21_clean.csv"

TASKS = [
    "NR-AR",
    "NR-AR-LBD",
    "NR-AhR",
    "NR-Aromatase",
    "NR-ER",
    "NR-ER-LBD",
    "NR-PPAR-gamma",
    "SR-ARE",
    "SR-ATAD5",
    "SR-HSE",
    "SR-MMP",
    "SR-p53",
]


def canonical_smiles(smiles: str) -> str | None:
    """RDKit 표준형 SMILES. 해석할 수 없으면 None."""
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else Chem.MolToSmiles(mol)


def murcko_scaffold(smiles: str) -> str:
    """Bemis-Murcko 골격: 곁가지를 떼어낸 분자의 '뼈대'.

    고리가 없는 분자는 빈 문자열이 되며, 하나의 그룹으로 묶인다.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def load_clean(raw_csv: Path = RAW_CSV) -> pd.DataFrame:
    """원본 CSV를 읽어 표준형 SMILES 기준으로 중복을 합친 표를 돌려준다.

    같은 분자의 라벨이 서로 어긋나면(한쪽은 1, 다른 쪽은 0) 신뢰할 수 없으므로
    결측으로 처리한다. 한쪽만 값이 있으면 그 값을 쓴다.
    """
    df = pd.read_csv(raw_csv)
    df["smiles"] = df["smiles"].map(canonical_smiles)
    n_bad = df["smiles"].isna().sum()
    df = df.dropna(subset=["smiles"])

    # 라벨 평균을 내서 0 또는 1이 아닌 값(= 서로 어긋남)은 결측으로 만든다
    merged = df.groupby("smiles", as_index=False)[TASKS].mean()
    conflicts = 0
    for task in TASKS:
        col = merged[task]
        bad = col.notna() & ~col.isin([0.0, 1.0])
        conflicts += int(bad.sum())
        merged[task] = col.mask(bad)

    merged.attrs["n_unparsed"] = int(n_bad)
    merged.attrs["n_rows_raw"] = len(df)
    merged.attrs["n_conflicts"] = conflicts
    return merged


def scaffold_split(
    smiles: pd.Series,
    frac: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 0,
) -> pd.Series:
    """골격이 같은 분자는 같은 쪽에만 들어가도록 train/valid/test로 나눈다.

    큰 골격 그룹을 먼저 train에 넣는 DeepChem 방식을 따른다.
    이렇게 하면 평가 데이터에는 학습에서 본 적 없는 골격만 남아,
    '새로운 계열의 후보물질'에 대한 성능을 가늠할 수 있다.
    """
    scaffolds: dict[str, list[int]] = {}
    for idx, smi in smiles.items():
        scaffolds.setdefault(murcko_scaffold(smi), []).append(idx)

    rng = np.random.default_rng(seed)
    groups = list(scaffolds.values())
    # 크기 내림차순, 같은 크기끼리는 난수로 섞어 특정 순서에 치우치지 않게 한다
    groups.sort(key=lambda g: (-len(g), rng.random()))

    n = len(smiles)
    limits = (frac[0] * n, (frac[0] + frac[1]) * n)
    split = pd.Series("train", index=smiles.index, dtype=object)
    n_train = n_valid = 0
    for group in groups:
        if n_train + len(group) <= limits[0]:
            name, n_train = "train", n_train + len(group)
        elif n_train + n_valid + len(group) <= limits[1]:
            name, n_valid = "valid", n_valid + len(group)
        else:
            name = "test"
        split.loc[group] = name
    return split


def build(raw_csv: Path = RAW_CSV, out_csv: Path = CLEAN_CSV) -> pd.DataFrame:
    """정제와 분할을 수행하고 결과를 CSV로 저장한다."""
    df = load_clean(raw_csv)
    df["scaffold"] = df["smiles"].map(murcko_scaffold)
    df["split"] = scaffold_split(df["smiles"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8")
    return df


def load_processed(csv: Path = CLEAN_CSV) -> pd.DataFrame:
    if not csv.exists():
        raise FileNotFoundError(f"먼저 'python -m tox21.prepare'를 실행하세요: {csv}")
    return pd.read_csv(csv)
