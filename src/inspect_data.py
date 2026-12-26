import pandas as pd

df = pd.read_csv("data/raw/query.csv")
time = pd.to_datetime(df["time"], utc=True)

print("Rows, columns:", df.shape)
print("Columns:", list(df.columns))
print("Date range:", time.min(), "to", time.max())
print("Duplicate rows:", df.duplicated().sum())

print("\nMissing values:")
print(df[["time", "latitude", "longitude", "depth", "mag", "place"]].isna().sum())

print("\nMagnitude distribution:")
bins = [0, 5.5, 6, 6.5, 7, 8, 10]
print(pd.cut(df["mag"], bins, right=False).value_counts().sort_index())

print("\nRecords per year:")
print(time.dt.year.value_counts().sort_index().to_string())