import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags
from scipy.spatial import cKDTree

grid = pd.read_csv("data/processed/cell_year.csv").sort_values(["year", "cell_id"])
counts = grid.pivot(index="year", columns="cell_id", values="count").to_numpy()
n_years, n_cells = counts.shape

# total[i] = i-ve saal se PEHLE tak ka jod
total = np.vstack([np.zeros(n_cells), np.cumsum(counts, axis=0)])
years_before = np.arange(n_years)

avg = total[:-1] / np.maximum(years_before, 1)[:, None]
prev_1 = np.vstack([np.zeros(n_cells), counts[:-1]])
prev_5 = total[:-1] - total[np.maximum(years_before - 5, 0)]

# Har cell ke centre ki 3D position (km mein)
lat = np.radians(np.repeat(np.arange(-89, 90, 2), 180))
lon = np.radians(np.tile(np.arange(-179, 180, 2), 90))
xyz = 6371 * np.column_stack(
    [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
)
tree = cKDTree(xyz)

def smooth(values, sigma):
    """Paas wale cells ko zyada, door walon ko kam weight."""
    neighbours = tree.query_ball_point(xyz, r=3 * sigma)
    rows = np.repeat(np.arange(n_cells), [len(n) for n in neighbours])
    cols = np.concatenate(neighbours).astype(int)
    dist = np.linalg.norm(xyz[rows] - xyz[cols], axis=1)
    weights = csr_matrix((np.exp(-0.5 * (dist / sigma) ** 2), (rows, cols)))
    weights = diags(1 / np.asarray(weights.sum(axis=1)).ravel()) @ weights
    return (weights @ values.T).T

grid["avg_so_far"] = avg.ravel()
grid["prev_1"] = prev_1.ravel()
grid["prev_5"] = prev_5.ravel()
grid["smooth_250"] = smooth(avg, 250).ravel()
grid["smooth_700"] = smooth(avg, 700).ravel()

grid.to_csv("data/processed/features.csv", index=False)

cols = ["avg_so_far", "prev_1", "prev_5", "smooth_250", "smooth_700"]
print("Rows:", len(grid))
print("1990 ke features ka max (0 hona chahiye):", grid[grid["year"] == 1990][cols].to_numpy().max())
print(grid[grid["year"] == 2025][cols].describe().round(3))