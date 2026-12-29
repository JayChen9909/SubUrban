import numpy as np
from tqdm import tqdm


def load_poi_txt(poi_path):
    poi_txt = []
    poi_locations = []
    min_x = 1e9
    max_x = -1e9
    min_y = 1e9
    max_y = -1e9
    with open(poi_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
        for line in tqdm(lines, desc="Loading POI data"):
            line = line.strip().split("\t")
            poi_txt.append(line[0])
            poi_utm_lat = float(line[1])
            poi_utm_lon = float(line[2])
            poi_locations.append([poi_utm_lat, poi_utm_lon])
            min_x = min(min_x, poi_utm_lat)
            max_x = max(max_x, poi_utm_lat)
            min_y = min(min_y, poi_utm_lon)
            max_y = max(max_y, poi_utm_lon)

    poi_locations = np.array(poi_locations)
    d_norm = np.sqrt((max_x - min_x) ** 2 + (max_y - min_y) ** 2)
    return poi_txt, poi_locations, d_norm
