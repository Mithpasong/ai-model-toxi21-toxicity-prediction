"""원본 CSV를 정제하고 골격 기준으로 분할한다.

실행: .venv/Scripts/python -m tox21.prepare
결과: data/processed/tox21_clean.csv
"""

from __future__ import annotations

from . import data as D


def main() -> None:
    print(f"읽는 중: {D.RAW_CSV.relative_to(D.PROJECT_DIR)}")
    df = D.build()

    raw_rows = df.attrs.get("n_rows_raw", len(df))
    print(
        f"\n정제 결과\n"
        f"  해석 실패한 SMILES  {df.attrs.get('n_unparsed', 0):>6,}개 (제외)\n"
        f"  중복 합친 후 분자   {len(df):>6,}개 (원본 {raw_rows:,}개)\n"
        f"  라벨 충돌           {df.attrs.get('n_conflicts', 0):>6,}건 (결측 처리)\n"
        f"  서로 다른 골격      {df['scaffold'].nunique():>6,}종"
    )

    print("\n분할 (골격 기준)")
    for name, group in df.groupby("split", sort=False):
        print(f"  {name:6} {len(group):>6,}개 ({len(group) / len(df):>5.1%})")

    overlap = df.groupby("scaffold")["split"].nunique().gt(1).sum()
    print(f"  두 분할에 걸친 골격 {overlap}종 (0이어야 정상)")

    print("\n과제별 라벨 수 (train / test)")
    print(f"  {'task':15}{'train 1':>9}{'train 0':>9}{'test 1':>8}{'test 0':>8}")
    for task in D.TASKS:
        counts = {}
        for split in ("train", "test"):
            col = df.loc[df["split"] == split, task]
            counts[split] = (int((col == 1).sum()), int((col == 0).sum()))
        print(
            f"  {task:15}{counts['train'][0]:>9}{counts['train'][1]:>9}"
            f"{counts['test'][0]:>8}{counts['test'][1]:>8}"
        )

    print(f"\n저장: {D.CLEAN_CSV.relative_to(D.PROJECT_DIR)}")


if __name__ == "__main__":
    main()
