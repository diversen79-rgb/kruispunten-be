import json
import math
import os
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import mapbox_vector_tile
import requests
import urllib3.util.connection

# Zorg dat elke print() direct zichtbaar is in GitHub Actions
sys.stdout.reconfigure(line_buffering=True)

# Forceer IPv4 op GitHub-runners
urllib3.util.connection.allowed_gai_family = lambda: socket.AF_INET

MAPILLARY_TOKEN = (
    os.environ.get("MAPILLARY_TOKEN", "").strip()
    or "MLY|29133383529694952|6c18522b1a1d443a9624c23e54a866e4"
)

OUTPUT_FILE = "mapillary_cache.json"
ZOOM = 14
TILE_URL = "https://tiles.mapillary.com/maps/vtp/mly_map_feature_point/2/{z}/{x}/{y}"

# Bounding box België
BE_WEST, BE_SOUTH, BE_EAST, BE_NORTH = 2.50, 49.45, 6.45, 51.55

logged_error = False


def deg2num(lat_deg, lon_deg, zoom):
    lat_rad = math.radians(lat_deg)
    n = 2.0 ** zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile


def tile_pixel_to_latlon(x, y, px, py, extent, zoom):
    """Zet tile-coördinaten (mapbox_vector_tile standaard: y=0 onderaan) om naar WGS84."""
    n = 2.0 ** zoom
    tx = x + (px / extent)
    ty = y + (1.0 - (py / extent))
    lon = tx / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * ty / n))))
    return lat, lon


def fetch_tile(session, x, y):
    global logged_error
    url = TILE_URL.format(z=ZOOM, x=x, y=y)
    params = {"access_token": MAPILLARY_TOKEN}

    for attempt in range(5):
        try:
            time.sleep(0.05)  # Korte pauze om rate limits te voorkomen
            r = session.get(url, params=params, timeout=15)
            if r.status_code == 204 or not r.content:
                return [], True
            if r.status_code == 200:
                decoded = mapbox_vector_tile.decode(r.content)
                layer = decoded.get("point")
                if not layer:
                    return [], True

                extent = layer.get("extent", 4096)
                pts = []
                for feat in layer.get("features", []):
                    val = (feat.get("properties") or {}).get("value", "")
                    if not val.startswith("object--traffic-light"):
                        continue
                    geom = feat.get("geometry") or {}
                    coords = geom.get("coordinates")
                    if geom.get("type") == "Point" and coords:
                        lat, lon = tile_pixel_to_latlon(x, y, coords[0], coords[1], extent, ZOOM)
                        if BE_SOUTH <= lat <= BE_NORTH and BE_WEST <= lon <= BE_EAST:
                            pts.append([round(lat, 6), round(lon, 6)])
                return pts, True
            if r.status_code == 429:
                retry_after = int(r.headers.get("Retry-After", 15 * (attempt + 1)))
                if not logged_error:
                    print(f"Rate limit (429) geraakt, wacht {retry_after}s...")
                    logged_error = True
                time.sleep(retry_after)
            elif r.status_code in (500, 502, 503, 504):
                time.sleep(3 * (attempt + 1))
            else:
                if not logged_error:
                    print(f"Onverwachte HTTP-status {r.status_code}: {r.text[:200]}")
                    logged_error = True
                return [], False
        except Exception:
            time.sleep(2 * (attempt + 1))
    return [], False


def main():
    if not MAPILLARY_TOKEN:
        raise SystemExit("Geen MAPILLARY_TOKEN gevonden.")

    x_min, y_min = deg2num(BE_NORTH, BE_WEST, ZOOM)
    x_max, y_max = deg2num(BE_SOUTH, BE_EAST, ZOOM)

    tiles = [(x, y) for x in range(x_min, x_max + 1) for y in range(y_min, y_max + 1)]
    print(f"Start Mapillary Vector Tile sync (z={ZOOM}): {len(tiles)} tiles...")

    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=10, pool_maxsize=10)
    session.mount("https://", adapter)

    all_points = []
    ok_tiles = 0
    failed_tiles = 0

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(fetch_tile, session, x, y) for x, y in tiles]
        for idx, fut in enumerate(as_completed(futures), start=1):
            pts, ok = fut.result()
            all_points.extend(pts)
            if ok:
                ok_tiles += 1
            else:
                failed_tiles += 1

            if idx % 1000 == 0 or idx == len(tiles):
                print(f"Voortgang: {idx}/{len(tiles)} tiles | {len(all_points)} detecties | {failed_tiles} mislukt")

    output = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "tiles_ok": ok_tiles,
        "tiles_failed": failed_tiles,
        "count": len(all_points),
        "points": all_points,
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, separators=(",", ":"))

    print(f"Klaar! {OUTPUT_FILE} opgeslagen met {len(all_points)} punten ({os.path.getsize(OUTPUT_FILE) / 1024:.1f} KB).")


if __name__ == "__main__":
    main()
