import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("data/processed/earthquakes_clean.csv")

# Graph 1: har saal kitne earthquakes
plt.figure(figsize=(12, 5))
df["year"].value_counts().sort_index().plot(kind="bar")
plt.title("M5.5+ Earthquakes per Year")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("reports/yearly_counts.png")

# Graph 2: magnitude distribution
plt.figure(figsize=(8, 5))
plt.hist(df["mag"], bins=30)
plt.yscale("log")
plt.title("Magnitude Distribution")
plt.xlabel("Magnitude")
plt.ylabel("Count (log scale)")
plt.tight_layout()
plt.savefig("reports/magnitude_distribution.png")

# Graph 3: duniya mein earthquakes kahan aate hain
plt.figure(figsize=(14, 7))
plt.scatter(df["longitude"], df["latitude"], s=2, alpha=0.3)
plt.title("Earthquake Locations (1990-2025)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.tight_layout()
plt.savefig("reports/world_locations.png")

print("3 graphs reports folder mein save ho gaye")