"""SMILES를 그래프(원자 목록 + 결합 목록)로 바꾼다.

지문 방식과의 차이
  지문: 분자 -> 2048칸 0/1  (RDKit이 해시로 고정 변환, 학습 안 함)
  그래프: 분자 -> 원자별 숫자 + 어느 원자끼리 붙었는지 (원본 구조 그대로)
          어떻게 요약할지는 GNN이 학습으로 알아낸다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

# Tox21에 자주 나오는 원소. 목록에 없으면 '기타'로 묶는다.
ELEMENTS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "Si", "Na", "Sn", "Hg", "As"]
HYBRIDIZATIONS = [
    Chem.HybridizationType.SP,
    Chem.HybridizationType.SP2,
    Chem.HybridizationType.SP3,
    Chem.HybridizationType.SP3D,
    Chem.HybridizationType.SP3D2,
]
BOND_TYPES = [
    Chem.BondType.SINGLE,
    Chem.BondType.DOUBLE,
    Chem.BondType.TRIPLE,
    Chem.BondType.AROMATIC,
]


def _one_hot(value, choices: list) -> list[float]:
    """해당 항목에 1, 나머지는 0. 목록에 없으면 마지막 '기타' 자리에 1."""
    vec = [0.0] * (len(choices) + 1)
    vec[choices.index(value) if value in choices else len(choices)] = 1.0
    return vec


def atom_features(atom: Chem.Atom) -> list[float]:
    """원자 하나의 출발 숫자. 이 값들은 RDKit이 구조에서 바로 읽는 사실들이다."""
    return (
        _one_hot(atom.GetSymbol(), ELEMENTS)  # 원소 종류
        + _one_hot(atom.GetTotalDegree(), [0, 1, 2, 3, 4, 5])  # 연결된 결합 수
        + _one_hot(atom.GetFormalCharge(), [-2, -1, 0, 1, 2])  # 전하
        + _one_hot(atom.GetTotalNumHs(), [0, 1, 2, 3, 4])  # 붙은 수소 수
        + _one_hot(atom.GetHybridization(), HYBRIDIZATIONS)  # 결합 모양
        + [
            float(atom.GetIsAromatic()),  # 방향족인가 (벤젠 고리 등)
            float(atom.IsInRing()),  # 고리 안에 있는가
            atom.GetMass() * 0.01,  # 원자량 (크기 정보)
        ]
    )


ATOM_DIM = len(atom_features(Chem.MolFromSmiles("C").GetAtomWithIdx(0)))
BOND_DIM = len(BOND_TYPES) + 1 + 2  # 결합 종류 + 기타 + (고리 안, 켤레)


def bond_features(bond: Chem.Bond) -> list[float]:
    return _one_hot(bond.GetBondType(), BOND_TYPES) + [
        float(bond.IsInRing()),
        float(bond.GetIsConjugated()),
    ]


@dataclass
class MolGraph:
    """분자 하나의 그래프.

    atoms : (원자 수, ATOM_DIM)       원자별 숫자
    edges : (2, 결합 수 x 2)          [출발 원자, 도착 원자]. 양방향이라 2배
    bonds : (결합 수 x 2, BOND_DIM)   결합별 숫자
    """

    atoms: np.ndarray
    edges: np.ndarray
    bonds: np.ndarray

    @property
    def n_atoms(self) -> int:
        return len(self.atoms)


def to_graph(smiles: str) -> MolGraph:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"SMILES를 해석할 수 없습니다: {smiles!r}")

    atoms = np.array([atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)

    src, dst, feats = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feat = bond_features(bond)
        # 결합은 양방향으로 넣는다. 정보가 양쪽으로 흘러야 한다.
        src += [i, j]
        dst += [j, i]
        feats += [feat, feat]

    if src:
        edges = np.array([src, dst], dtype=np.int64)
        bonds = np.array(feats, dtype=np.float32)
    else:
        # 결합이 없는 분자(단일 원자, 이온 등)도 있다
        edges = np.zeros((2, 0), dtype=np.int64)
        bonds = np.zeros((0, BOND_DIM), dtype=np.float32)

    return MolGraph(atoms=atoms, edges=edges, bonds=bonds)
