"""SMILES를 모델이 쓸 숫자 벡터로 바꾼다.

morgan      : 부분 구조 지문 2048칸 (0/1). 어느 자리에 불이 켜졌는지만 표시한다.
morgan+desc : 위 지문에 분자량·logP 등 물성 9개를 덧붙인다.
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem import rdFingerprintGenerator as fpgen

RDLogger.DisableLog("rdApp.*")

FP_RADIUS = 2  # 반경 2 = 원자 주변 2단계 이웃까지 본다 (흔히 ECFP4라고 부른다)
FP_BITS = 2048

DESCRIPTORS = {
    "MolWt": Descriptors.MolWt,
    "MolLogP": Descriptors.MolLogP,
    "TPSA": Descriptors.TPSA,
    "NumHDonors": Lipinski.NumHDonors,
    "NumHAcceptors": Lipinski.NumHAcceptors,
    "NumRotatableBonds": Lipinski.NumRotatableBonds,
    "NumRings": rdMolDescriptors.CalcNumRings,
    "FractionCSP3": rdMolDescriptors.CalcFractionCSP3,
    "HeavyAtomCount": lambda m: m.GetNumHeavyAtoms(),
}


def _generator(radius: int = FP_RADIUS, n_bits: int = FP_BITS):
    return fpgen.GetMorganGenerator(radius=radius, fpSize=n_bits)


def morgan_bits(smiles: str, radius: int = FP_RADIUS, n_bits: int = FP_BITS) -> np.ndarray:
    """분자 하나의 지문. 해석 실패 시 ValueError."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"SMILES를 해석할 수 없습니다: {smiles!r}")
    return np.asarray(_generator(radius, n_bits).GetFingerprintAsNumPy(mol), dtype=np.uint8)


def descriptor_values(smiles: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"SMILES를 해석할 수 없습니다: {smiles!r}")
    return np.asarray([f(mol) for f in DESCRIPTORS.values()], dtype=np.float64)


def featurize(
    smiles: list[str] | np.ndarray,
    kind: str = "morgan",
    radius: int = FP_RADIUS,
    n_bits: int = FP_BITS,
) -> np.ndarray:
    """여러 분자를 한 번에 변환해 (분자 수 x 특징 수) 행렬로 돌려준다."""
    if kind not in {"morgan", "morgan+desc"}:
        raise ValueError(f"알 수 없는 특징 종류: {kind!r}")
    gen = _generator(radius, n_bits)
    rows = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"SMILES를 해석할 수 없습니다: {smi!r}")
        bits = np.asarray(gen.GetFingerprintAsNumPy(mol), dtype=np.float32)
        if kind == "morgan+desc":
            desc = np.asarray([f(mol) for f in DESCRIPTORS.values()], dtype=np.float32)
            bits = np.concatenate([bits, desc])
        rows.append(bits)
    return np.vstack(rows)


def feature_names(kind: str = "morgan", n_bits: int = FP_BITS) -> list[str]:
    names = [f"bit_{i}" for i in range(n_bits)]
    if kind == "morgan+desc":
        names += list(DESCRIPTORS)
    return names


def tanimoto_to_train(
    query_smiles: str, train_fps: np.ndarray, radius: int = FP_RADIUS, n_bits: int = FP_BITS
) -> float:
    """학습 분자들 중 가장 비슷한 분자와의 Tanimoto 유사도.

    예측을 믿을 수 있는 범위(applicability domain) 안인지 판단하는 데 쓴다.
    값이 낮으면 학습에서 본 적 없는 종류의 분자라는 뜻이다.
    """
    q = morgan_bits(query_smiles, radius, n_bits).astype(np.float32)
    train = train_fps.astype(np.float32)
    common = train @ q
    union = train.sum(axis=1) + q.sum() - common
    with np.errstate(divide="ignore", invalid="ignore"):
        sim = np.where(union > 0, common / union, 0.0)
    return float(sim.max()) if len(sim) else 0.0
