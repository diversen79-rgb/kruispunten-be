import json
import os
import socket
import time
from datetime import datetime, timezone
import requests
import urllib3.util.connection

# Forceer IPv4 op GitHub-runners
urllib3.util.connection.allowed_gai_family = lambda: socket.AF_INET

MAPILLARY_TOKEN = (
    os.environ.get("MAPILLARY_TOKEN", "").strip()
    or "MLY|29133383529694952|6c18522b1a1d443a9624c23e54a866e4"
)

OUTPUT_FILE = "mapillary_cache.json"
API_URL = "https://graph.mapillary.com/map_features"
OBJ_VALUES = ",".join([
    "object--traffic-light--general-upright",
    "object--traffic-light--general-horizontal",
    "object--traffic-light--general-single",
    "object--traffic-light--other",
])

# Rustig tempo om HTTP 429 (rate-limit) te voorkomen
DELAY_BETWEEN_BOXES_S = 0.35
MAX_RETRIES = 6


def build_belgium_grid(step=0.09):
    """Deelt België op in vakjes van 0.09° x 0.09° (< 0.01 sq deg limiet van Mapillary)."""
    bboxes = []
    lat = 49.45
    while lat < 51.55:
        lon = 2.50
        while lon < 6.45:
            bboxes.append((lon, lat, min(lon + step, 6.45), min(lat + step, 51.55)))
            lon += step
        lat += step
    return bboxes


def fetch_url_with_retry(session, url, params=None):
    for attempt in range(MAX_RETRIES):
        try:
            r = session.get(url, params=params, timeout=30)
            if r.status_code == 200:
                return r.json(), True
            if r.status_code == 429:
                wait = 5 * (attempt + 1)
                print(f"  Rate-limit (429), wacht {wait}s...")
                time.sleep(wait)
            elif r.status_code >= 500:
                wait = 3 * (attempt + 1)
                print(f"  Serverfout ({r.status_code}), wacht {wait}s...")
                time.sleep(wait)
            else:
                print(f"  HTTP {r.status_code}: {r.text[:160]}")
                return None, False
        except Exception as e:
            wait = 3 * (attempt + 1)
            print(f"  Netwerkfout ({e}), wacht {wait}s...")
            time.sleep(wait)
    return None, False


def main():
    if not MAPILLARY_TOKEN:
        raise SystemExit("Geen MAPILLARY_TOKEN gevonden.")

    bboxes = build_belgium_grid(step=0.09)
    session = requests.Session()
    session.headers.update({"Authorization": f"OAuth {MAPILLARY_TOKEN}"})

    all_points = []
    ok_boxes = 0
    failed_boxes = 0

    print(f"Start trage, volledige Mapillary-sync: {len(bboxes)} vakjes...")

    for idx, box in enumerate(bboxes, start=1):
        params = {
            "fields": "geometry",
            "bbox": f"{box[0]:.4f},{box[1]:.4f},{box[2]:.4f},{box[3]:.4f}",
            "object_values": OBJ_VALUES,
            "limit": 2000,
        }

        data, ok = fetch_url_with_retry(session, API_URL, params=params)
        if not ok or not data:
            failed_boxes += 1
            continue

        ok_boxes += 1
        while data:
            for item in data.get("data", []):
                coords = (item.get("geometry") or {}).get("coordinates")
                if coords and len(coords) >= 2:
                    all_points.append([round(float(coords[1]), 6), round(float(coords[0]), 6)])

            # Volg paginering als een stedelijk vakje > 2000 detecties bevat
            next_url = (data.get("paging") or {}).get("next")
            if next_url:
                time.sleep(DELAY_BETWEEN_BOXES_S)
                data, _ = fetch_url_with_retry(session, next_url)
            else:
                break

        if idx % 50 == 0 or idx == len(bboxes):
            print(f"Voortgang: {idx}/{len(bboxes)} vakjes | {len(all_points)} detecties | {failed_boxes} mislukt")

        time.sleep(DELAY_BETWEEN_BOXES_S)

    output = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "boxes_ok": ok_boxes,
        "boxes_failed": failed_boxes,
        "count": len(all_points),
        "points": all_points,
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, separators=(",", ":"))

    print(f"Klaar! {OUTPUT_FILE} opgeslagen met {len(all_points)} punten ({os.path.getsize(OUTPUT_FILE) / 1024:.1f} KB).")


if __name__ == "__main__":
    main()
