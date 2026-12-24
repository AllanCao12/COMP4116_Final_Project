"""Geometry and JSON helpers retained from the original Ottawa data pipeline."""

import json
import math

METRES_PER_DEGREE = math.pi * 6371000 / 180
REFERENCE_LATITUDE = 45.35
LONGITUDE_SCALE = METRES_PER_DEGREE * math.cos(math.radians(REFERENCE_LATITUDE))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_collection(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("type") != "FeatureCollection" or not isinstance(data.get("features"), list):
        raise ValueError(str(path) + " must contain a GeoJSON FeatureCollection.")
    crs = str(data.get("crs", {}).get("properties", {}).get("name", ""))
    if crs and "4326" not in crs and "CRS84" not in crs.upper():
        raise ValueError("Local inputs must use longitude/latitude (EPSG:4326), not " + crs)
    return data


def xy(coordinate):
    lon, lat = coordinate[:2]
    if not all(math.isfinite(value) for value in (lon, lat)) or not (-180 <= lon <= 180 and -90 <= lat <= 90):
        raise ValueError("Expected finite longitude/latitude coordinates in EPSG:4326.")
    return lon * LONGITUDE_SCALE, lat * METRES_PER_DEGREE


def line_parts(feature):
    geometry = feature.get("geometry") or {}
    if geometry.get("type") == "LineString":
        parts = [geometry["coordinates"]]
    elif geometry.get("type") == "MultiLineString":
        parts = geometry["coordinates"]
    else:
        return []
    return [part for part in parts if len(part) >= 2]


def road_class(properties):
    classification = str(properties.get("SUBTYPE_TEXT") or properties.get("SUBCLASS") or "unknown").strip().lower()
    return {"arterial": "arterial road", "freeway": "city freeway", "majcollector": "major collector road",
            "collector": "collector road", "local": "local road"}.get(classification, classification)
