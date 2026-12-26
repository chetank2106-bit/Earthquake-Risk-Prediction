import json

import pandas as pd

test = pd.read_csv("data/processed/test_predictions.csv")
quakes = pd.read_csv("data/processed/earthquakes_clean.csv")

data = {}
for year in range(2018, 2026):
    top = test[test["year"] == year].nlargest(810, "risk")
    cells = []
    for rank, cell in enumerate(top["cell_id"]):
        color = "red" if rank < 162 else "orange" if rank < 486 else "yellow"
        cells.append({
            "lat": int(cell // 180) * 2 - 89,
            "lng": int(cell % 180) * 2 - 179,
            "color": color,
        })
    q = quakes[quakes["year"] == year]
    points = q[["latitude", "longitude"]].rename(
        columns={"latitude": "lat", "longitude": "lng"}
    ).to_dict("records")
    data[year] = {"cells": cells, "quakes": points}

html = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<script src="https://cdn.jsdelivr.net/npm/globe.gl@2.32.0/dist/globe.gl.min.js"></script>
<style>
body { margin: 0; background: black; color: white; font-family: sans-serif; }
#panel { position: absolute; top: 10px; left: 10px; z-index: 10; }
</style>
</head>
<body>
<div id="panel">
  <h3>Earthquake Risk (top 5% cells)</h3>
  Year: <select id="year"></select>
  <p>Red: top 1% | Orange: 1-3% | Yellow: 3-5% | White: actual M5.5+ quakes</p>
</div>
<div id="globe"></div>
<script>
const DATA = __DATA__;
const globe = Globe()(document.getElementById("globe"))
  .globeImageUrl("https://cdn.jsdelivr.net/npm/three-globe@2.31.0/example/img/earth-night.jpg")
  .pointColor("color")
  .pointAltitude(0.01)
  .pointRadius(0.9)
  .labelText(() => "")
  .labelDotRadius(0.3)
  .labelAltitude(0.02)
  .labelColor(() => "white");
globe.controls().autoRotate = true;
globe.controls().autoRotateSpeed = 0.5;

const select = document.getElementById("year");
for (const y in DATA) select.add(new Option(y, y));

function show() {
  globe.pointsData(DATA[select.value].cells);
  globe.labelsData(DATA[select.value].quakes);
}
select.onchange = show;
show();
</script>
</body>
</html>"""

with open("dashboard/globe.html", "w", encoding="utf-8") as f:
    f.write(html.replace("__DATA__", json.dumps(data)))

print("Globe ban gaya: dashboard/globe.html")
