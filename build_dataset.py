import json
import math
import glob
import os
from datetime import datetime, timezone
import numpy as np
import osmium
import requests
from scipy.spatial import cKDTree

try:
    import rasterio
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

PBF_URL = "https://download.geofabrik.de/europe/belgium-latest.osm.pbf"
PBF_FILE = "belgium-latest.osm.pbf"
VIIRS_DIR = "viirs"          # Plaats hier je VIIRS GeoTIFF (.tif)
OUTPUT_JSON = "belgium_intersections.json"

CLUSTER_RADIUS_M = 60.0      # Losse palen binnen 60m = 1 kruispunt
SEARCH_RADIUS_M = 150.0      # Straal voor lampen en gebouwen
EARTH_RADIUS_M = 6371000.0


def download_latest_pbf(url: str, dest: str):
    """Downloadt belgium-latest.osm.pbf enkel als de server een nieuwere versie heeft."""
    headers = {}
    if os.path.exists(dest):
        mtime = os.path.getmtime(dest)
        http_date = datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")
        headers["If-Modified-Since"] = http_date

    print(f"Controleren op nieuwste OSM-data ({url})...")
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        if r.status_code == 304:
            print("Lokale OSM-data is al up-to-date.")
            return
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
    print("Nieuwste belgium-latest.osm.pbf gedownload.")


class BelgiumExtractor(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.signals = []
        self.lamps = []
        self.buildings = []

    def node(self, n):
        if not n.location.valid():
            return
        hw = n.tags.get("highway")
        if hw == "traffic_signals":
            self.signals.append((n.location.lat, n.location.lon))
        elif hw == "street_lamp":
            self.lamps.append((n.location.lat, n.location.lon))

    def way(self, w):
        if "building" in w.tags and len(w.nodes) > 0:
            lats, lons = [], []
            for n in w.nodes:
                if n.location.valid():
                    lats.append(n.location.lat)
                    lons.append(n.location.lon)
            if lats:
                self.buildings.append((sum(lats) / len(lats), sum(lons) / len(lons)))


def latlon_to_xyz(coords):
    """Converteert (lat, lon) naar 3D-coördinaten in meters voor snelle cKDTree-afstanden."""
    if not coords:
        return np.empty((0, 3))
    arr = np.radians(np.array(coords))
    lat, lon = arr[:, 0], arr[:, 1]
    x = EARTH_RADIUS_M * np.cos(lat) * np.cos(lon)
    y = EARTH_RADIUS_M * np.cos(lat) * np.sin(lon)
    z = EARTH_RADIUS_M * np.sin(lat)
    return np.column_stack((x, y, z))


def cluster_signals(signals, radius_m):
    """Groepeert verkeerslicht-nodes binnen radius_m tot unieke kruispunten."""
    xyz = latlon_to_xyz(signals)
    tree = cKDTree(xyz)
    visited = set()
    clusters = []

    for i in range(len(signals)):
        if i in visited:
            continue
        # BFS om alle verbonden palen van hetzelfde kruispunt te vinden
        queue = [i]
        visited.add(i)
        group = []
        while queue:
            curr = queue.pop()
            group.append(signals[curr])
            for neighbor in tree.query_ball_point(xyz[curr], radius_m):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        avg_lat = sum(p[0] for p in group) / len(group)
        avg_lon = sum(p[1] for p in group) / len(group)
        clusters.append({"lat": avg_lat, "lon": avg_lon, "s": len(group)})

    return clusters


def get_newest_viirs_tif():
    """Zoekt het meest recente .tif-bestand in de viirs/-map."""
    if not os.path.isdir(VIIRS_DIR):
        return None
    tifs = glob.glob(os.path.join(VIIRS_DIR, "*.tif"))
    if not tifs:
        return None
    return max(tifs, key=os.path.getmtime)


def main():
    download_latest_pbf(PBF_URL, PBF_FILE)

    print("OSM-bestand inlezen (verkeerslichten, straatlampen, gebouwen)...")
    handler = BelgiumExtractor()
    handler.apply_file(PBF_FILE, locations=True)
    print(f"Gevonden: {len(handler.signals)} verkeerslichten, {len(handler.lamps)} lampen, {len(handler.buildings)} gebouwen.")

    print("Kruispunten clusteren...")
    clusters = cluster_signals(handler.signals, CLUSTER_RADIUS_M)
    print(f"Unieke kruispunten: {len(clusters)}")

    cluster_coords = [(c["lat"], c["lon"]) for c in clusters]
    cluster_xyz = latlon_to_xyz(cluster_coords)

    lamp_tree = cKDTree(latlon_to_xyz(handler.lamps)) if handler.lamps else None
    bldg_tree = cKDTree(latlon_to_xyz(handler.buildings)) if handler.buildings else None

    print("Lampen en gebouwen tellen binnen 150m...")
    for idx, c in enumerate(clusters):
        pt = cluster_xyz[idx]
        c["l"] = len(lamp_tree.query_ball_point(pt, SEARCH_RADIUS_M)) if lamp_tree else 0
        c["b"] = len(bldg_tree.query_ball_point(pt, SEARCH_RADIUS_M)) if bldg_tree else 0
        c["v"] = None  # Standaard als er nog geen VIIRS-bestand is

    viirs_file = get_newest_viirs_tif()
    viirs_name = None
    if viirs_file and HAS_RASTERIO:
        viirs_name = os.path.basename(viirs_file)
        print(f"VIIRS-lichtvervuiling uitlezen uit {viirs_name}...")
        with rasterio.open(viirs_file) as src:
            # rasterio.sample verwacht (lon, lat)
            lon_lat = [(c["lon"], c["lat"]) for c in clusters]
            for c, val in zip(clusters, src.sample(lon_lat)):
                v = float(val[0])
                c["v"] = round(max(0.0, v), 2) if not math.isnan(v) else None
    else:
        print("Geen VIIRS .tif gevonden in map 'viirs/' — VIIRS-waarden worden overgeslagen.")

    # Compact afronden voor snelle laadtijd op 4G/5G
    for c in clusters:
        c["lat"] = round(c["lat"], 5)
        c["lon"] = round(c["lon"], 5)

    output = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "viirs_source": viirs_name,
        "count": len(clusters),
        "intersections": clusters,
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, separators=(",", ":"))

    print(f"Klaar! {OUTPUT_JSON} opgeslagen ({os.path.getsize(OUTPUT_JSON) / 1024:.1f} KB).")


if __name__ == "__main__":
    main()
