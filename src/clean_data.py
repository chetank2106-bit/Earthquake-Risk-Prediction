import pandas as pd

df = pd.read_csv("data/raw/query.csv")
df["time"] = pd.to_datetime(df["time"], utc=True)
df["year"] = df["time"].dt.year

# Sirf asli earthquakes, 1990 se 2025 tak
df = df[(df["type"] == "earthquake") & df["year"].between(1990, 2025)]

# Sirf zaroori columns, date ke order mein
df = df[["time", "year", "latitude", "longitude", "depth", "mag", "place"]]
df = df.sort_values("time")

df.to_csv("data/processed/earthquakes_clean.csv", index=False)

print("Clean rows:", len(df))
print("Years:", df["year"].min(), "to", df["year"].max())

print("\n2024 month-wise:")
print(df[df["year"] == 2024]["time"].dt.month.value_counts().sort_index().to_string())