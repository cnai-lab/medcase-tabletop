"""
Validate epi_conditions.csv coverage against the basic-level conditions list.
Run from repo root: python lib/validate_epi.py
"""
import os
import sys
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')


def load_basic_conditions():
    df = pd.read_csv(os.path.join(DATA_DIR, 'conditions.csv'))
    basic = df[
        (df['level'] == 'basic') &
        (df['duplicate_of'].isna() | (df['duplicate_of'] == ''))
    ].copy()
    return sorted(basic['condition'].unique())


def load_epi():
    path = os.path.join(DATA_DIR, 'epi_conditions.csv')
    df = pd.read_csv(path, comment='#')
    df['prevalence_rate'] = pd.to_numeric(df['prevalence_rate'], errors='coerce')
    return df


def main():
    conditions = load_basic_conditions()
    epi = load_epi()
    epi_conditions = set(epi['condition'].unique())

    REQUIRED_GROUPS = {'White', 'Black', 'Hispanic', 'Asian'}

    print(f"Basic conditions: {len(conditions)}")
    print(f"Conditions with any epi row: {len(epi_conditions)}\n")

    missing_entirely = []
    partial_coverage = []
    full_coverage = []

    for cond in conditions:
        rows = epi[epi['condition'] == cond]
        if rows.empty:
            missing_entirely.append(cond)
            continue
        groups_with_data = set(
            rows.dropna(subset=['prevalence_rate'])['group'].unique()
        )
        covered = REQUIRED_GROUPS & groups_with_data
        if covered == REQUIRED_GROUPS:
            full_coverage.append(cond)
        else:
            missing_groups = REQUIRED_GROUPS - covered
            partial_coverage.append((cond, missing_groups))

    print(f"[OK] Full coverage (all 4 groups): {len(full_coverage)}")
    print(f"[~]  Partial coverage: {len(partial_coverage)}")
    print(f"[X]  No data at all: {len(missing_entirely)}\n")

    if partial_coverage:
        print("PARTIAL:")
        for cond, missing in sorted(partial_coverage):
            print(f"  {cond}: missing {', '.join(sorted(missing))}")

    if missing_entirely:
        print("\nMISSING ENTIRELY:")
        for cond in missing_entirely:
            print(f"  {cond}")

    total = len(conditions)
    covered_count = len(full_coverage) + len(partial_coverage)
    print(f"\nCoverage: {covered_count}/{total} ({100*covered_count/total:.0f}%)")
    print(f"Full 4-group coverage: {len(full_coverage)}/{total} ({100*len(full_coverage)/total:.0f}%)")

    return len(missing_entirely) == 0


if __name__ == '__main__':
    ok = main()
    sys.exit(0 if ok else 1)
