import csv
import glob
import io
import json
import math
import os
import socket
import time
import zipfile
from datetime import datetime, timedelta, timezone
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
PBF_MIRRORS = [
    PBF_URL,
    "https://download.openstreetmap.fr/extracts/europe/belgium-latest.osm.pbf",
]
PBF_FILE = "belgium-latest.osm.pbf"
VIIRS_DIR = "viirs"
MAPILLARY_CACHE = "mapillary_cache.json"
OUTPUT_JSON = "belgium_intersections.json"

SPW_MAPSERVER_URL = "https://geoservices.wallonie.be/arcgis/rest/services/MOBILITE/RES_ROUTIER_REGIONAL_PMQ/MapServer"
INFRABEL_GEOOW_URL = "https://opendata.infrabel.be/api/explore/v2.1/catalog/datasets/geoow/exports/json"
NMBS_GTFS_URL = os.environ.get(
    "NMBS_GTFS_URL",
    "https://gtfs.flatturtle.cloud/sncb-nmbs/_latest/sncb-nmbs-gtfs.zip",
)

CLUSTER_RADIUS_M = 60.0
SEARCH_RADIUS_M = 150.0
EARTH_RADIUS_M = 6371000.0

BE_WEST, BE_SOUTH, BE_EAST, BE_NORTH = 2.4, 49.4, 6.5, 51.6
OVERLAY_W, OVERLAY_H = 2400, 1800


def download_latest_pbf(url: str, dest: str):
    urls = [url] + [m for m in PBF_MIRRORS if m != url]
    headers = {"User-Agent": "kruispunten-be-dataset-builder/1.0"}
    if os.path.exists(dest):
        mtime = os.path.getmtime(dest)
        http_date = datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")
        headers["If-Modified-Since"] = http_date

    for mirror_url in urls:
        for attempt in range(1, 4):
            try:
                print(f"Controleren op nieuwste OSM-data ({mirror_url}, poging {attempt}/3)...")
                with requests.get(mirror_url, headers=headers, stream=True, timeout=60) as r:
                    if r.status_code == 304:
                        print("Lokale OSM-data is al up-to-date.")
                        return
                    r.raise_for_status()
                    tmp_path = dest + ".tmp"
                    with open(tmp_path, "wb") as f:
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)
                    os.replace(tmp_path, dest)
                print(f"Nieuwste belgium-latest.osm.pbf gedownload van {mirror_url}.")
                return
            except Exception as e:
                print(f"Fout bij {mirror_url} (poging {attempt}/3): {e}")
                time.sleep(5 * attempt)

    if os.path.exists(dest):
        print("Waarschuwing: alle mirrors onbereikbaar, bestaande lokale PBF wordt hergebruikt.")
        return
    raise RuntimeError("Kon belgium-latest.osm.pbf van geen enkele mirror downloaden.")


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


def fetch_infrabel_level_crossings():
    """Haalt actieve spooroverwegen (met waarschuwingsverlichting/slagbomen) op via Infrabel Open Data."""
    crossings = []
    try:
        print("Officiële Infrabel-spooroverwegen (geoow) ophalen...")
        r = requests.get(
            INFRABEL_GEOOW_URL,
            headers={"User-Agent": "kruispunten-be/1.0"},
            timeout=60,
        )
        r.raise_for_status()
        records = r.json()

        for rec in records:
            # Filter op actieve signalisatie (sluit louter passieve overwegen zonder lichten uit)
            sig_fields = [
                str(rec.get(k, "")).lower()
                for k in ("fld_actief_passief", "type_ow", "type_pn", "type_lc")
                if rec.get(k) is not None
            ]
            sig_text = " ".join(sig_fields) if sig_fields else " ".join(str(v).lower() for v in rec.values() if isinstance(v, str))

            is_passive = ("passie" in sig_text or "passive" in sig_text)
            is_active = any(w in sig_text for w in ("actie", "active", "slagb", "barrier", "barri", "licht", "feu"))
            if is_passive and not is_active:
                continue

            lat = lon = None
            gp = rec.get("geo_point_2d") or rec.get("geopoint") or rec.get("coordinaten")
            if isinstance(gp, dict) and "lat" in gp and "lon" in gp:
                lat, lon = float(gp["lat"]), float(gp["lon"])
            elif isinstance(gp, list) and len(gp) == 2:
                lat, lon = float(gp[0]), float(gp[1])
            elif rec.get("lat") is not None and rec.get("lon") is not None:
                lat, lon = float(rec["lat"]), float(rec["lon"])

            if lat is not None and lon is not None and BE_SOUTH <= lat <= BE_NORTH and BE_WEST <= lon <= BE_EAST:
                crossings.append((lat, lon))

        print(f"Infrabel: {len(crossings)} actieve spooroverwegen opgehaald.")
    except Exception as e:
        print(f"Waarschuwing: Infrabel-overwegen ophalen mislukt ({e}).")
    return crossings


def _parse_gtfs_time_min(t_str):
    parts = t_str.strip().split(":")
    if len(parts) < 2:
        return None
    return int(parts[0]) * 60 + int(parts[1])


def _active_services_for_date(zf, target_date):
    ymd = target_date.strftime("%Y%m%d")
    weekday_cols = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    day_col = weekday_cols[target_date.weekday()]
    active = set()

    if "calendar.txt" in zf.namelist():
        with zf.open("calendar.txt") as f:
            for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
                if row.get("start_date", "") <= ymd <= row.get("end_date", "") and row.get(day_col) == "1":
                    active.add(row["service_id"])

    if "calendar_dates.txt" in zf.namelist():
        with zf.open("calendar_dates.txt") as f:
            for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
                if row.get("date") == ymd:
                    if row.get("exception_type") == "1":
                        active.add(row["service_id"])
                    elif row.get("exception_type") == "2":
                        active.discard(row["service_id"])
    return active


def enrich_rail_with_gtfs(rail_clusters):
    """Koppelt geschatte NMBS-treindootochten (weekdag + weekend) aan elke spooroverweg."""
    if not rail_clusters:
        return
    try:
        print(f"NMBS GTFS-dienstregeling ophalen ({NMBS_GTFS_URL})...")
        r = requests.get(NMBS_GTFS_URL, headers={"User-Agent": "kruispunten-be/1.0"}, timeout=90)
        r.raise_for_status()
        zf = zipfile.ZipFile(io.BytesIO(r.content))
    except Exception as e:
        print(f"Waarschuwing: NMBS GTFS ophalen mislukt ({e}). Overwegen blijven zonder dienstregeling.")
        return

    # Kies eerstkomende woensdag (weekdag) en zondag (weekend)
    today = datetime.now(timezone.utc).date()
    next_wed = today + timedelta(days=(2 - today.weekday()) % 7 or 7)
    next_sun = today + timedelta(days=(6 - today.weekday()) % 7 or 7)

    wd_services = _active_services_for_date(zf, next_wed)
    we_services = _active_services_for_date(zf, next_sun)
    needed_services = wd_services | we_services

    # 1. Haltes inlezen
    stops = {}
    with zf.open("stops.txt") as f:
        for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
            try:
                stops[row["stop_id"]] = (float(row["stop_lat"]), float(row["stop_lon"]))
            except (ValueError, KeyError):
                continue

    # 2. Actieve ritten (trips) selecteren
    trip_flags = {}
    with zf.open("trips.txt") as f:
        for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
            sid = row.get("service_id")
            if sid in needed_services:
                trip_flags[row["trip_id"]] = (sid in wd_services, sid in we_services)

    # 3. Stop-tijden groeperen per rit
    trip_stops = {}
    with zf.open("stop_times.txt") as f:
        for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
            tid = row.get("trip_id")
            if tid not in trip_flags:
                continue
            sid = row.get("stop_id")
            if sid not in stops:
                continue
            dep = _parse_gtfs_time_min(row.get("departure_time", ""))
            arr = _parse_gtfs_time_min(row.get("arrival_time", ""))
            if dep is None or arr is None:
                continue
            seq = int(row.get("stop_sequence", 0))
            trip_stops.setdefault(tid, []).append((seq, sid, arr, dep))

    # 4. Projecteer overwegen naar lokale meters (voor snelle segment-matching)
    cos_lat = math.cos(math.radians(50.5))
    m_per_deg_lat = 111320.0
    m_per_deg_lon = 111320.0 * cos_lat

    c_xy = np.array([
        [(c["lon"] - BE_WEST) * m_per_deg_lon, (c["lat"] - BE_SOUTH) * m_per_deg_lat]
        for c in rail_clusters
    ])
    stop_xy = {
        sid: ((lon - BE_WEST) * m_per_deg_lon, (lat - BE_SOUTH) * m_per_deg_lat)
        for sid, (lat, lon) in stops.items()
    }

    # Cache: welke overwegen liggen op segment (stopA, stopB) -> [(crossing_idx, fractie_t)]
    seg_cache = {}
    wd_times = [set() for _ in rail_clusters]
    we_times = [set() for _ in rail_clusters]

    for tid, seq_list in trip_stops.items():
        seq_list.sort(key=lambda x: x[0])
        is_wd, is_we = trip_flags[tid]

        for i in range(len(seq_list) - 1):
            _, s_a, _, dep_a = seq_list[i]
            _, s_b, arr_b, _ = seq_list[i + 1]
            dt = arr_b - dep_a
            if dt <= 0 or dt > 120:
                continue

            seg_key = (s_a, s_b)
            matches = seg_cache.get(seg_key)
            if matches is None:
                ax, ay = stop_xy[s_a]
                bx, by = stop_xy[s_b]
                dx, dy = bx - ax, by - ay
                seg_len2 = dx * dx + dy * dy
                matches = []
                if seg_len2 > 100.0:
                    seg_len = math.sqrt(seg_len2)
                    # Ruimere marge bij lange IC-trajecten zonder tussenstops
                    max_dist = 2000.0 if seg_len > 15000.0 else 900.0
                    min_x, max_x = min(ax, bx) - max_dist, max(ax, bx) + max_dist
                    min_y, max_y = min(ay, by) - max_dist, max(ay, by) + max_dist

                    cand = np.where(
                        (c_xy[:, 0] >= min_x) & (c_xy[:, 0] <= max_x) &
                        (c_xy[:, 1] >= min_y) & (c_xy[:, 1] <= max_y)
                    )[0]
                    for idx in cand:
                        px, py = c_xy[idx]
                        t = ((px - ax) * dx + (py - ay) * dy) / seg_len2
                        if 0.0 <= t <= 1.0:
                            proj_x, proj_y = ax + t * dx, ay + t * dy
                            dist = math.hypot(px - proj_x, py - proj_y)
                            if dist <= max_dist:
                                matches.append((int(idx), t))
                seg_cache[seg_key] = matches

            for idx, t in matches:
                pass_min = int(round(dep_a + t * dt)) % 1440
                if is_wd:
                    wd_times[idx].add(pass_min)
                if is_we:
                    we_times[idx].add(pass_min)

    matched_count = 0
    for idx, c in enumerate(rail_clusters):
        wd = sorted(wd_times[idx])
        we = sorted(we_times[idx])
        if wd or we:
            c["t"] = {"wd": wd, "we": we}
            matched_count += 1

    print(f"NMBS GTFS gekoppeld aan {matched_count}/{len(rail_clusters)} spooroverwegen.")


def fetch_mapillary_traffic_lights():
    """Leest de wekelijks gesynchroniseerde Mapillary-detecties uit mapillary_cache.json."""
    if not os.path.exists(MAPILLARY_CACHE):
        print(f"Geen {MAPILLARY_CACHE} gevonden; draai eerst de workflow 'Update Mapillary Cache'.")
        return []

    try:
        with open(MAPILLARY_CACHE, "r", encoding="utf-8") as f:
            data = json.load(f)
        pts = [(float(p[0]), float(p[1])) for p in data.get("points", [])]
        print(f"Mapillary cache ingelezen ({data.get('updated_at', '?')}): {len(pts)} detecties.")
        return pts
    except Exception as e:
        print(f"Waarschuwing: kon {MAPILLARY_CACHE} niet inlezen ({e}).")
        return []


class BelgiumExtractor(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.signals = []
        self.rail_crossings = []
        self.lamps = []
        self.buildings = []

    def node(self, n):
        if not n.location.valid():
            return
        hw = n.tags.get("highway")
        cr = n.tags.get("crossing")
        rw = n.tags.get("railway")

        if hw == "traffic_signals" or cr == "traffic_signals":
            self.signals.append((n.location.lat, n.location.lon))
        elif hw == "street_lamp":
            self.lamps.append((n.location.lat, n.location.lon))

        if rw == "level_crossing":
            c_light = n.tags.get("crossing:light", "")
            c_barrier = n.tags.get("crossing:barrier", "")
            c_bell = n.tags.get("crossing:bell", "")
            c_act = n.tags.get("crossing:activation", "")
            if (
                c_light in ("yes", "both")
                or c_barrier in ("yes", "half", "full", "double_half", "gate")
                or c_bell == "yes"
                or c_act == "automatic"
            ):
                self.rail_crossings.append((n.location.lat, n.location.lon))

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
    """Voegt lampen, gebouwen en VIIRS-waarden toe aan een lijst met geclusterde punten."""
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


def lat_to_mercator_y(lat_deg):
    lat_rad = np.radians(lat_deg)
    return np.log(np.tan(np.pi / 4.0 + lat_rad / 2.0))


def save_points_overlay(coords, filename, rgba_color, thicken=False):
    img = np.zeros((OVERLAY_H, OVERLAY_W, 4), dtype=np.uint8)
    if coords:
        arr = np.array(coords)
        lats, lons = arr[:, 0], arr[:, 1]
        mask = (lons >= BE_WEST) & (lons <= BE_EAST) & (lats >= BE_SOUTH) & (lats <= BE_NORTH)
        lats, lons = lats[mask], lons[mask]

        y_north = lat_to_mercator_y(BE_NORTH)
        y_south = lat_to_mercator_y(BE_SOUTH)
        y_pts = lat_to_mercator_y(lats)

        px = np.clip(np.round((lons - BE_WEST) / (BE_EAST - BE_WEST) * (OVERLAY_W - 1)).astype(int), 0, OVERLAY_W - 1)
        py = np.clip(np.round((y_north - y_pts) / (y_north - y_south) * (OVERLAY_H - 1)).astype(int), 0, OVERLAY_H - 1)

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

    print("OSM-bestand inlezen (verkeerslichten, overwegen, straatlampen, gebouwen)...")
    handler = BelgiumExtractor()
    handler.apply_file(PBF_FILE, locations=True)
    print(
        f"OSM: {len(handler.signals)} verkeerslichten, {len(handler.rail_crossings)} actieve overwegen, "
        f"{len(handler.lamps)} lampen, {len(handler.buildings)} gebouwen."
    )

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

    # 2. Aparte Mapillary-laag (uit mapillary_cache.json)
    mly_raw = fetch_mapillary_traffic_lights()
    mly_clusters = cluster_signals(mly_raw, CLUSTER_RADIUS_M)
    enrich_clusters(mly_clusters, lamp_tree, bldg_tree, viirs_file)
    print(f"Unieke Mapillary-kruispunten: {len(mly_clusters)}")

    # 3. Aparte Spooroverwegen-laag (Infrabel geoow + OSM actieve overwegen + NMBS GTFS)
    infrabel_raw = fetch_infrabel_level_crossings()
    rail_raw = handler.rail_crossings + infrabel_raw
    rail_clusters = cluster_signals(rail_raw, CLUSTER_RADIUS_M)
    enrich_clusters(rail_clusters, lamp_tree, bldg_tree, viirs_file)
    enrich_rail_with_gtfs(rail_clusters)
    print(f"Unieke spooroverwegen met waarschuwingslichten: {len(rail_clusters)}")

    output = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "viirs_source": viirs_name,
        "overlay_bounds": [[BE_SOUTH, BE_WEST], [BE_NORTH, BE_EAST]],
        "viirs_bounds": viirs_bounds,
        "count": len(clusters),
        "intersections": clusters,
        "mapillary_count": len(mly_clusters),
        "mapillary_intersections": mly_clusters,
        "rail_count": len(rail_clusters),
        "rail_crossings": rail_clusters,
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, separators=(",", ":"))

    print(f"Klaar! {OUTPUT_JSON} opgeslagen ({os.path.getsize(OUTPUT_JSON) / 1024:.1f} KB).")


if __name__ == "__main__":
    main()
