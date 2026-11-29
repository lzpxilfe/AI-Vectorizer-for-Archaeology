"""Seeded selection of the USGS HTMC sheets for slots cal-02, hold-01 and hold-02.

Kept for provenance; not imported by the plugin or the tests.

The candidate pool is the public HTMC GeoTIFF bucket. Its object names
encode state, quadrangle name, HTMC scan id, year and scale, for example
``PA/PA_Altoona_160000_1902_62500_geo.tif``. The constraints for each slot
were fixed in ``usgs-constraints.json`` before any candidate was looked at.

For each slot, candidates that satisfy the filename constraints are ordered
by ``sha256(seed + ":" + slot + ":" + object key)``. They are then inspected
in that order and the first one that passes the visual check recorded in
``usgs-selection.json`` is taken; every inspected candidate and its verdict
is listed there, so the order and the reasons can be checked.

Usage::

    python3 select_usgs.py list   OUT_LISTING.tsv     # list the bucket (slow)
    python3 select_usgs.py order  LISTING.tsv  [N]    # seeded order per slot

The listing used on 2026-11-29 is kept, gzipped, as
``htmc-listing-2026-11-29.tsv.gz`` (SHA-256 of the uncompressed text is in
``usgs-selection.json``), so the order can be reproduced without the bucket.
"""

import gzip
import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUCKET = "https://prd-tnm.s3.amazonaws.com/"
PREFIX = "StagedProducts/Maps/HistoricalTopo/GeoTIFF/"
NAME = re.compile(
    r"^(?P<state>[A-Z]{2})/(?P<file_state>[A-Z]{2})_(?P<name>.+)_(?P<scan>\d+)_(?P<year>\d{4})_(?P<scale>\d+)_geo\.tif$"
)


def _list(prefix, delimiter=None):
    token = None
    while True:
        query = {"list-type": "2", "prefix": prefix}
        if delimiter:
            query["delimiter"] = delimiter
        if token:
            query["continuation-token"] = token
        url = BUCKET + "?" + urllib.parse.urlencode(query)
        text = urllib.request.urlopen(url, timeout=120).read().decode("utf-8")
        yield text
        match = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", text)
        if not match:
            return
        token = match.group(1)


def list_bucket(out_path):
    states = []
    for page in _list(PREFIX, "/"):
        states += re.findall(r"<Prefix>" + re.escape(PREFIX) + r"([A-Z]{2})/</Prefix>", page)
    rows = []
    for state in sorted(set(states)):
        for page in _list(PREFIX + state + "/"):
            for key, size in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", page):
                rows.append((key[len(PREFIX):], size))
    rows.sort()
    with open(out_path, "w", encoding="utf-8") as handle:
        for key, size in rows:
            handle.write(f"{key}\t{size}\n")
    digest = hashlib.sha256(Path(out_path).read_bytes()).hexdigest()
    print(f"{len(rows)} objects; listing SHA-256 {digest}")


def read_listing(listing_path):
    data = Path(listing_path).read_bytes()
    if listing_path.endswith(".gz"):
        data = gzip.decompress(data)
    return data.decode("utf-8")


def parse(listing_path):
    for line in read_listing(listing_path).splitlines():
        key, size = line.split("\t")
        match = NAME.match(key)
        if match and match.group("state") == match.group("file_state"):
            item = match.groupdict()
            item["key"] = key
            item["year"] = int(item["year"])
            item["scale"] = int(item["scale"])
            item["size"] = int(size)
            yield item


def matches(item, rule, excluded_states):
    if item["state"] in excluded_states:
        return False
    if item["scale"] not in rule["scales"]:
        return False
    if not rule["year_min"] <= item["year"] <= rule["year_max"]:
        return False
    return item["size"] <= rule["max_bytes"]


def order(listing_path, limit=12):
    spec = json.loads((HERE / "usgs-constraints.json").read_text(encoding="utf-8"))
    items = list(parse(listing_path))
    result = {}
    for slot, rule in spec["slots"].items():
        pool = [i for i in items if matches(i, rule, set(spec["excluded_states"]))]
        pool.sort(key=lambda i: hashlib.sha256(f"{spec['seed']}:{slot}:{i['key']}".encode()).hexdigest())
        result[slot] = {"pool_size": len(pool), "first": [i["key"] for i in pool[:limit]]}
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "list":
        list_bucket(sys.argv[2])
    else:
        order(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 12)
