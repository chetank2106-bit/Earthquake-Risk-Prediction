import numpy as np
import pandas as pd

df = pd.read_csv("data/processed/earthquakes_clean.csv")

# Har earthquake kis cell mein hai (90 rows x 180 columns)
df["lat_idx"] = np.floor((df["latitude"] + 90) / 2).astype(int).clip(0, 89)
df["lon_idx"] = np.floor((df["longitude"] + 180) / 2).astype(int) % 180
df["cell_id"] = df["lat_idx"] * 180 + df["lon_idx"]

# Har cell aur har saal ki ginti (jahan kuch nahi hua wahan 0)
counts = df.groupby(["year", "cell_id"]).size()
all_rows = pd.MultiIndex.from_product(
    [range(1990, 2026), range(90 * 180)], names=["year", "cell_id"]
)
grid = counts.reindex(all_rows, fill_value=0).reset_index(name="count")

# Target: us saal us cell mein kam se kam 1 earthquake?
grid["target"] = (grid["count"] > 0).astype(int)

grid.to_csv("data/processed/cell_year.csv", index=False)

print("Total rows:", len(grid))
print("Total earthquakes:", grid["count"].sum())
print("Target = 1 wali rows:", grid["target"].sum())
print("Percentage:", round(grid["target"].mean() * 100, 2), "%")