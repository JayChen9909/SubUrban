"""Validate a miniature map and demonstrate original-to-filtered POI indexing."""

import json
from pathlib import Path

from shapely.geometry import Point, Polygon

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


def main():
    lines = (SAMPLE / "poi.txt").read_text(encoding="utf-8").splitlines()
    filtered = (SAMPLE / "poi_BM25_keywords_kmeans_8000.txt").read_text(encoding="utf-8")
    rows = {}
    for row, line in enumerate(filtered.splitlines()):
        text, raw_id = line.rsplit("\t", 1)
        i = int(raw_id)
        assert i not in rows and 0 <= i < len(lines) and lines[i] == text
        rows[i] = row
    places = {}
    for i, line in enumerate(lines):
        _, y, x = line.split("\t")
        places[i] = Point(float(x), float(y))
    records = json.loads((SAMPLE / "regions.json").read_text(encoding="utf-8"))
    for rid, record in records.items():
        polygon = Polygon(record["polygon_xy_m"])
        members = [i for i, point in places.items() if polygon.contains(point)]
        assert members == record["original_pois"]
        initial = [i for i in members if i in rows]
        assert initial == record["initial_pois"]
        nearby = [i for i in rows if i not in members and polygon.distance(places[i]) <= 15]
        print(
            f"Region {rid} | original IDs {members} | initial IDs {initial} | "
            f"feature rows {[rows[i] for i in initial]} | outside within 15 m {nearby}"
        )


if __name__ == "__main__":
    main()
