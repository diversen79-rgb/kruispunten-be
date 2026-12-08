import json
import math
import glob
import os
import socket
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import numpy as np
import osmium
import requests
import urllib3.util.connection
from PIL import Image
from scipy.spatial import cKDTree

# Forceer IPv4 om verbindingsfouten (Network is unreachable) op GitHub-runners te voorkomen
urllib3.util.connection.allowed_gai_family = lambda: socket.AF_INET

try:
    import rasterio
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

PBF_URL = "https://download.geofabrik.de/europe/belgium-latest.osm.pbf"
PBF_FILE = "belgium-latest.osm.pbf"
VIIRS_DIR = "viirs"
OUTPUT_JSON = "belgium_intersections.json"

MAPILLARY_TOKEN = os.environ.get(
    "MAPILLARY_TOKEN",
    "MLY|29133383529694952|6c18522b1a1d443a9624c23e54a866e4",
).strip()

SPW_MAPSERVER_URL = "https://geoservices.wallonie.be/arcgis/rest/services/MOBILITE/RES_ROUTIER_REGIONAL_PMQ/MapServer"

CLUSTER_RADIUS_M = 60.0
SEARCH_RADIUS_M = 150.0
EARTH_RADIUS_M = 6371000.0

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


def fetch_spw_wallonia_signals():
    """Haalt officiële Waalse verkeerslichten (Carrefours tricolores) op via SPW ArcGIS REST."""
    signals = []
    try:
        print("Officiële Waalse SPW-verkeerslichten ophalen...")
        meta = requests.get(f"{SPW_MAPSERVER_URL}?f=json", timeout=30).json()
        layers = meta.get("layers", [])

        target_ids = [
            l["id"] for l in layers
            if any(k in l.get("name", "").lower() for k in ("croisement", "tricolore", "carrefour"))
        ]
        if not target_ids:
            print("Geen geschikte SPW-laag gevonden in MapServer.")
            return signals

        for layer_id in target_ids:
            offset = 0
            page_size = 1000
            while True:
                params = {
                    "where": "1=1",
                    "outFields": "*",
                    "outSR": "4326",
                    "f": "json",
                    "resultOffset": offset,
                    "resultRecordCount": page_size,
                }
                res = requests.get(f"{SPW_MAPSERVER_URL}/{layer_id}/query", params=params, timeout=45).json()
                features = res.get("features", [])
                if not features:
                    break

                for feat in features:
                    attrs = feat.get("attributes", {})
                    geom = feat.get("geometry", {})
                    attr_text = " ".join(str(v).lower() for v in attrs.values() if v is not None)
                    if "tricolore" in attr_text or "feu" in attr_text:
                        x, y = geom.get("x"), geom.get("y")
                        if x is not None and y is not None and BE_SOUTH <= y <= BE_NORTH and BE_WEST <= x <= BE_EAST:
                            signals.append((float(y), float(x)))

                if not res.get("exceededTransferLimit") and len(features) < page_size:
                    break
                offset += page_size

        print(f"SPW Wallonië: {len(signals)} verkeerslichten opgehaald.")
    except Exception as e:
        print(f"Waarschuwing: SPW Wallonië ophalen mislukt ({e}).")
    return signals


def fetch_awv_flanders_signals():
    """Haalt officiële Vlaamse verkeerslichten (mow:vri_public) op via AWV WFS."""
    signals = []
    endpoints = [
        "https://geoserver.gis.cloud.mow.vlaanderen.be/geoserver/wfs",
        "https://geoserver.gis.cloud.mow.vlaanderen.be/geoserver/mow/wfs",
    ]
    formats = ["application/json", "json"]
    headers = {"User-Agent": "kruispunten-be/1.0"}

    print("Officiële Vlaamse AWV-verkeerslichten (VRI) ophalen...")
    last_error = ""

    for url in endpoints:
        for fmt in formats:
            try:
                params = {
                    "service": "WFS",
                    "version": "2.0.0",
                    "request": "GetFeature",
                    "typeNames": "mow:vri_public",
                    "outputFormat": fmt,
                    "srsName": "EPSG:4326",
                }
                r = requests.get(url, params=params, headers=headers, timeout=60)
                if r.status_code != 200 or not r.text.strip().startswith("{"):
                    last_error = f"{url} ({fmt}) -> HTTP {r.status_code}: {r.text[:160].strip()}"
                    continue

                res = r.json()
                for feat in res.get("features", []):
                    geom = feat.get("geometry") or {}
                    coords = geom.get("coordinates")
                    gtype = geom.get("type")
                    if not coords:
                        continue
                    if gtype == "Point":
                        lon, lat = coords[0], coords[1]
                        if BE_SOUTH <= lat <= BE_NORTH and BE_WEST <= lon <= BE_EAST:
                            signals.append((float(lat), float(lon)))
                    elif gtype == "MultiPoint" and len(coords) > 0:
                        lon, lat = coords[0][0], coords[0][1]
                        if BE_SOUTH <= lat <= BE_NORTH and BE_WEST <= lon <= BE_EAST:
                            signals.append((float(lat), float(lon)))

                if signals:
                    print(f"AWV Vlaanderen: {len(signals)} verkeerslichten opgehaald via {url} ({fmt}).")
                    return signals
            except Exception as e:
                last_error = f"{url} ({fmt}) -> {e}"

    print(f"Waarschuwing: AWV Vlaanderen ophalen mislukt. Laatste reactie: {last_error}")
    return signals


def fetch_mapillary_traffic_lights():
    """Haalt AI-gedetecteerde verkeerslichten op via Mapillary API v4 (apart van OSM/SPW/AWV)."""
    if not MAPILLARY_TOKEN:
        print("Geen MAPILLARY_TOKEN ingesteld; Mapillary-laag wordt overgeslagen.")
        return []

    print("Mapillary AI-verkeerslichten ophalen voor België...")
    url = "https://graph.mapillary.com/map_features"
    obj_values = ",".join([
        "object--traffic-light--general-upright",
        "object--traffic-light--general-horizontal",
        "object--traffic-light--general-single",
        "object--traffic-light--other",
    ])

    # Deel België op in vakjes van 0.09° x 0.09° (< 0.01 sq deg limiet van Mapillary)
    step = 0.09
    bboxes = []
    lat = 49.45
    while lat < 51.55:
        lon = 2.50
        while lon < 6.45:
            bboxes.append((lon, lat, min(lon + step, 6.45), min(lat + step, 51.55)))
            lon += step
        lat += step

    def query_box(box):
        pts = []
        params = {
            "access_token": MAPILLARY_TOKEN,
            "fields": "geometry",
            "bbox": f"{box[0]:.4f},{box[1]:.4f},{box[2]:.4f},{box[3]:.4f}",
            "object_values": obj_values,
            "limit": 2000,
        }
        try:
            r = requests.get(url, params=params, timeout=25)
            if r.status_code == 200:
                for item in r.json().get("data", []):
                    coords = (item.get("geometry") or {}).get("coordinates")
                    if coords and len(coords) >= 2:
                        pts.append((float(coords[1]), float(coords[0])))
        except Exception:
            pass
        return pts

    signals = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(query_box, b) for b in bboxes]
        for f in as_completed(futures):
            signals.extend(f.result())

    print(f"Mapillary: {len(signals)} ruwe verkeerslicht-detecties opgehaald.")
    return signals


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
        cr = n.tags.get("crossing")
        if hw == "traffic_signals" or cr == "traffic_signals":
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
    if not signals:
        return []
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


def enrich_clusters(clusters, lamp_tree, bldg_tree, viirs_file):
    """Voegt lampen, gebouwen en VIIRS-waarden toe aan een lijst met geclusterde kruispunten."""
    if not clusters:
        return
    cluster_xyz = latlon_to_xyz([(c["lat"], c["lon"]) for c in clusters])
    for idx, c in enumerate(clusters):
        pt = cluster_xyz[idx]
        c["l"] = len(lamp_tree.query_ball_point(pt, SEARCH_RADIUS_M)) if lamp_tree else 0
        c["b"] = len(bldg_tree.query_ball_point(pt, SEARCH_RADIUS_M)) if bldg_tree else 0
        c["v"] = None

    if viirs_file and HAS_RASTERIO:
        with rasterio.open(viirs_file) as src:
            lon_lat = [(c["lon"], c["lat"]) for c in clusters]
            for c, val in zip(clusters, src.sample(lon_lat)):
                v = float(val[0])
                c["v"] = round(max(0.0, v), 2) if not math.isnan(v) else None

    for c in clusters:
        c["lat"] = round(c["lat"], 5)
        c["lon"] = round(c["lon"], 5)


def save_points_overlay(coords, filename, rgba_color, thicken=False):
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
    with rasterio.open(viirs_file) as src:
        band = src.read(1).astype(np.float32)
        b = src.bounds
        bounds = [[b.bottom, b.left], [b.top, b.right]]

    band = np.nan_to_num(band, nan=0.0)
    band = np.clip(band, 0.0, 100.0)
    norm = np.log1p(band) / np.log1p(100.0)

    h, w = band.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = np.clip(norm * 2.2 * 255, 0, 255).astype(np.uint8)
    rgba[..., 1] = np.clip((norm - 0.35) * 1.8 * 255, 0, 255).astype(np.uint8)
    rgba[..., 2] = np.clip((1.0 - norm * 1.5) * 180, 0, 255).astype(np.uint8)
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
    print(f"OSM: {len(handler.signals)} verkeerslichten, {len(handler.lamps)} lampen, {len(handler.buildings)} gebouwen.")

    # Officiële overheidsdatabanken (Wallonië SPW + Vlaanderen AWV)
    spw_signals = fetch_spw_wallonia_signals()
    awv_signals = fetch_awv_flanders_signals()
    all_signals = handler.signals + spw_signals + awv_signals
    print(f"Totaal ruwe verkeerslicht-punten (OSM + SPW + AWV): {len(all_signals)}")

    save_points_overlay(handler.lamps, "lamps_overlay.png", [255, 230, 0, 220], thicken=True)
    save_points_overlay(handler.buildings, "buildings_overlay.png", [56, 189, 248, 170], thicken=False)

    lamp_tree = cKDTree(latlon_to_xyz(handler.lamps)) if handler.lamps else None
    bldg_tree = cKDTree(latlon_to_xyz(handler.buildings)) if handler.buildings else None

    viirs_file = get_newest_viirs_tif()
    viirs_name = os.path.basename(viirs_file) if viirs_file and HAS_RASTERIO else None
    viirs_bounds = save_viirs_overlay(viirs_file, "viirs_overlay.png") if viirs_name else None

    # 1. Hoofdlaag (OSM + SPW + AWV)
    print("Kruispunten clusteren (OSM + SPW + AWV)...")
    clusters = cluster_signals(all_signals, CLUSTER_RADIUS_M)
    enrich_clusters(clusters, lamp_tree, bldg_tree, viirs_file)
    print(f"Unieke kruispunten (OSM + SPW + AWV): {len(clusters)}")

    # 2. Aparte Mapillary-laag
    mly_raw = fetch_mapillary_traffic_lights()
    mly_clusters = cluster_signals(mly_raw, CLUSTER_RADIUS_M)
    enrich_clusters(mly_clusters, lamp_tree, bldg_tree, viirs_file)
    print(f"Unieke Mapillary-kruispunten: {len(mly_clusters)}")

    output = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "viirs_source": viirs_name,
        "overlay_bounds": [[BE_SOUTH, BE_WEST], [BE_NORTH, BE_EAST]],
        "viirs_bounds": viirs_bounds,
        "count": len(clusters),
        "intersections": clusters,
        "mapillary_count": len(mly_clusters),
        "mapillary_intersections": mly_clusters,
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, separators=(",", ":"))

    print(f"Klaar! {OUTPUT_JSON} opgeslagen ({os.path.getsize(OUTPUT_JSON) / 1024:.1f} KB).")


if __name__ == "__main__":
    main()
