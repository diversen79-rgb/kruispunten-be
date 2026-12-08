import json
import math
import glob
import os
from datetime import datetime, timezone
import numpy as np
import osmium
import requests
from PIL import Image
from scipy.spatial import cKDTree

try:
    import rasterio
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

PBF_URL = "https://download.geofabrik.de/europe/belgium-latest.osm.pbf"
PBF_FILE = "belgium-latest.osm.pbf"
VIIRS_DIR = "viirs"
OUTPUT_JSON = "belgium_intersections.json"

CLUSTER_RADIUS_M = 60.0
SEARCH_RADIUS_M = 150.0
EARTH_RADIUS_M = 6371000.0

# Vaste bounding box voor de volledige kaartlagen van België
BE_WEST, BE_SOUTH, BE_EAST, BE_NORTH = 2.4, 49.4, 6.5, 51.6
OVERLAY_W, OVERLAY_H = 2400, 1800


def download_latest_pbf(url: str, dest: str):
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
    if not coords:
        return np.empty((0, 3))
    arr = np.radians(np.array(coords))
    lat, lon = arr[:, 0], arr[:, 1]
    x = EARTH_RADIUS_M * np.cos(lat) * np.cos(lon)
    y = EARTH_RADIUS_M * np.cos(lat) * np.sin(lon)
    z = EARTH_RADIUS_M * np.sin(lat)
    return np.column_stack((x, y, z))


def cluster_signals(signals, radius_m):
    xyz = latlon_to_xyz(signals)
    tree = cKDTree(xyz)
    visited = set()
    clusters = []

    for i in range(len(signals)):
        if i in visited:
            continue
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


def save_points_overlay(coords, filename, rgba_color, thicken=False):
    """Rendert een volledige puntverzameling (lampen of gebouwen) naar een transparante PNG."""
    img = np.zeros((OVERLAY_H, OVERLAY_W, 4), dtype=np.uint8)
    if coords:
        arr = np.array(coords)
        lats, lons = arr[:, 0], arr[:, 1]
        mask = (lons >= BE_WEST) & (lons <= BE_EAST) & (lats >= BE_SOUTH) & (lats <= BE_NORTH)
        lats, lons = lats[mask], lons[mask]

        px = ((lons - BE_WEST) / (BE_EAST - BE_WEST) * (OVERLAY_W - 1)).astype(int)
        py = ((BE_NORTH - lats) / (BE_NORTH - BE_SOUTH) * (OVERLAY_H - 1)).astype(int)

        img[py, px] = rgba_color
        if thicken:
            img[np.clip(py + 1, 0, OVERLAY_H - 1), px] = rgba_color
            img[py, np.clip(px + 1, 0, OVERLAY_W - 1)] = rgba_color

    Image.fromarray(img, mode="RGBA").save(filename, optimize=True)
    print(f"Kaartlaag opgeslagen: {filename} ({os.path.getsize(filename) / 1024:.1f} KB)")


def save_viirs_overlay(viirs_file, filename):
    """Converteert het VIIRS GeoTIFF naar een transparante kleuren-overlay voor Leaflet."""
    with rasterio.open(viirs_file) as src:
        band = src.read(1).astype(np.float32)
        b = src.bounds
        bounds = [[b.bottom, b.left], [b.top, b.right]]

    band = np.nan_to_num(band, nan=0.0)
    band = np.clip(band, 0.0, 100.0)
    norm = np.log1p(band) / np.log1p(100.0)  # 0.0 tot 1.0 (logaritmisch voor detail in donkere zones)

    h, w = band.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    # Kleurschaal: donkerblauw/paars (laag) -> oranje (midden) -> felgeel (hoog)
    rgba[..., 0] = np.clip(norm * 2.2 * 255, 0, 255).astype(np.uint8)
    rgba[..., 1] = np.clip((norm - 0.35) * 1.8 * 255, 0, 255).astype(np.uint8)
    rgba[..., 2] = np.clip((1.0 - norm * 1.5) * 180, 0, 255).astype(np.uint8)
    # Transparantie: bijna 0 bij echt donker, zichtbaarder bij lichtvervuiling
    alpha = np.where(band < 0.3, 0, np.clip(40 + norm * 200, 0, 230))
    rgba[..., 3] = alpha.astype(np.uint8)

    Image.fromarray(rgba, mode="RGBA").save(filename, optimize=True)
    print(f"VIIRS-laag opgeslagen: {filename} ({os.path.getsize(filename) / 1024:.1f} KB)")
    return bounds


def get_newest_viirs_tif():
    if not os.path.isdir(VIIRS_DIR):
        return None
    tifs = glob.glob(os.path.join(VIIRS_DIR, "*.tif"))
    return max(tifs, key=os.path.getmtime) if tifs else None


def main():
    download_latest_pbf(PBF_URL, PBF_FILE)

    print("OSM-bestand inlezen (verkeerslichten, straatlampen, gebouwen)...")
    handler = BelgiumExtractor()
    handler.apply_file(PBF_FILE, locations=True)
    print(f"Gevonden: {len(handler.signals)} verkeerslichten, {len(handler.lamps)} lampen, {len(handler.buildings)} gebouwen.")

    # Genereer de volledige kaartlagen voor lampen en gebouwen
    save_points_overlay(handler.lamps, "lamps_overlay.png", [255, 230, 0, 220], thicken=True)
    save_points_overlay(handler.buildings, "buildings_overlay.png", [56, 189, 248, 170], thicken=False)

    print("Kruispunten clusteren...")
    clusters = cluster_signals(handler.signals, CLUSTER_RADIUS_M)
    print(f"Unieke kruispunten: {len(clusters)}")

    cluster_xyz = latlon_to_xyz([(c["lat"], c["lon"]) for c in clusters])
    lamp_tree = cKDTree(latlon_to_xyz(handler.lamps)) if handler.lamps else None
    bldg_tree = cKDTree(latlon_to_xyz(handler.buildings)) if handler.buildings else None

    for idx, c in enumerate(clusters):
        pt = cluster_xyz[idx]
        c["l"] = len(lamp_tree.query_ball_point(pt, SEARCH_RADIUS_M)) if lamp_tree else 0
        c["b"] = len(bldg_tree.query_ball_point(pt, SEARCH_RADIUS_M)) if bldg_tree else 0
        c["v"] = None

    viirs_file = get_newest_viirs_tif()
    viirs_name = None
    viirs_bounds = None
    if viirs_file and HAS_RASTERIO:
        viirs_name = os.path.basename(viirs_file)
        viirs_bounds = save_viirs_overlay(viirs_file, "viirs_overlay.png")
        with rasterio.open(viirs_file) as src:
            lon_lat = [(c["lon"], c["lat"]) for c in clusters]
            for c, val in zip(clusters, src.sample(lon_lat)):
                v = float(val[0])
                c["v"] = round(max(0.0, v), 2) if not math.isnan(v) else None

    for c in clusters:
        c["lat"] = round(c["lat"], 5)
        c["lon"] = round(c["lon"], 5)

    output = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "viirs_source": viirs_name,
        "overlay_bounds": [[BE_SOUTH, BE_WEST], [BE_NORTH, BE_EAST]],
        "viirs_bounds": viirs_bounds,
        "count": len(clusters),
        "intersections": clusters,
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, separators=(",", ":"))

    print(f"Klaar! {OUTPUT_JSON} opgeslagen ({os.path.getsize(OUTPUT_JSON) / 1024:.1f} KB).")


if __name__ == "__main__":
    main()
