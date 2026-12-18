from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "WWTP-PFAS-CA.csv"


def main():
    if not DATA_PATH.exists():
        print(f"Dataset not found: {DATA_PATH}")
        print("Download the WWTP-PFAS-CA supplementary CSV and save it at that path.")
        return

    df = pd.read_csv(DATA_PATH, low_memory=False)
    print("\n=== DATASET OVERVIEW ===")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\n=== FIRST 10 ROWS ===")
    print(df.head(10).to_string())
    print("\n=== COLUMN NAMES (copy this output for column mapping) ===")
    for i, col in enumerate(df.columns, start=1):
        print(f"{i:03d}. {col}")
    print("\n=== DATA TYPES ===")
    print(df.dtypes.astype(str).value_counts().to_string())
    print("\n=== MISSINGNESS: MOST-MISSING 30 COLUMNS ===")
    missing = (df.isna().mean() * 100).sort_values(ascending=False).head(30)
    print(missing.round(2).to_string())
    print("\n=== COLUMNS CONTAINING PFAS / PHASE / TOTAL / DATE / FACILITY ===")
    terms = ("pfas", "pfoa", "pfos", "pfba", "pfpe", "pfhx", "pfna", "pfda", "pfbs", "genx",
             "influent", "effluent", "biosolid", "total", "date", "facility", "wwtp", "sample")
    for col in df.columns:
        if any(term in str(col).lower() for term in terms):
            print(col)

    out = ROOT / "outputs" / "dataset_columns.txt"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(map(str, df.columns)), encoding="utf-8")
    print(f"\nColumn list saved to: {out}")


if __name__ == "__main__":
    main()
