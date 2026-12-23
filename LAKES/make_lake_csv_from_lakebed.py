from pathlib import Path
import pandas as pd

root = Path("data/lakes/LakeBeD-US-CSE")
out = Path("data/lakes/lake_temperatures.csv")

rows = []
parquets = list(root.rglob("*.parquet"))
print(f"Found {len(parquets)} parquet files")

for p in parquets:
    try:
        df = pd.read_parquet(p)
    except Exception as e:
        print(f"skip {p}: {e}")
        continue

    print(p.relative_to(root), list(df.columns)[:12])

    date_col = None
    for c in ["datetime", "date", "time", "timestamp"]:
        if c in df.columns:
            date_col = c
            break

    temp_col = None
    for c in ["temp", "temperature", "temp_c", "water_temperature"]:
        if c in df.columns:
            temp_col = c
            break

    if date_col is None or temp_col is None:
        continue

    lake_id = p.parent.name
    parts = p.relative_to(root).parts
    for part in parts:
        if part.isupper() and 2 <= len(part) <= 8:
            lake_id = part
            break

    keep = df[[date_col, temp_col]].copy()
    keep = keep.rename(columns={date_col: "date", temp_col: "temp_c"})
    keep["lake_id"] = lake_id

    if "depth" in df.columns:
        keep["depth"] = pd.to_numeric(df["depth"], errors="coerce")
        keep = keep[keep["depth"].fillna(999) <= 2.0]

    keep["temp_c"] = pd.to_numeric(keep["temp_c"], errors="coerce")
    keep["date"] = pd.to_datetime(keep["date"], errors="coerce")
    keep = keep.dropna(subset=["lake_id", "date", "temp_c"])

    if len(keep):
        rows.append(keep[["lake_id", "date", "temp_c"]])

if not rows:
    raise SystemExit("No usable temperature records found. Check printed parquet columns above.")

all_df = pd.concat(rows, ignore_index=True)
all_df = all_df.sort_values(["lake_id", "date"])
out.parent.mkdir(parents=True, exist_ok=True)
all_df.to_csv(out, index=False)

print()
print(all_df.head())
print(f"Wrote {len(all_df):,} rows to {out}")
print(f"Number of lakes: {all_df['lake_id'].nunique()}")
print("Lakes:", sorted(all_df["lake_id"].unique()))