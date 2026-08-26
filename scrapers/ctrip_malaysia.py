"""
Ctrip (携程) Malaysia Scraper — Chinese reviews
================================================

Scrapes Chinese-language reviews for Malaysian destinations from Ctrip
(you.ctrip.com and hotels.ctrip.com).

Target: Malaysian cities' attraction + hotel reviews in Chinese.
Ctrip has an internal JSON API that returns review batches; we POST to it
with proper headers. Much more reliable than HTML scraping.

ETHICAL / LEGAL NOTES:
  - Ctrip is a private Chinese OTA; automated access is against their ToS.
  - Academic research use is common but document in thesis limitations.
  - Use delays (2-3s) and reasonable batch sizes.
  - Do not redistribute scraped data. Use only for this thesis.

USAGE:
  python ctrip_malaysia.py --target attractions --max-per-venue 100
  python ctrip_malaysia.py --target hotels --max-per-venue 80

OUTPUT:
  scrapers/output/ctrip_<target>_raw.csv
  scrapers/output/ctrip_<target>_errors.log

NOTE ON VENUE IDS:
  Ctrip uses numeric `poiId` (for attractions) and `hotelId` (for hotels).
  The SEED lists below are manually curated for Malaysia's top destinations.
  You can add more by visiting https://you.ctrip.com/sight/malaysia100042.html
  and copying the numeric id from each attraction's URL.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import requests

HERE = Path(__file__).parent
OUT_DIR = HERE / "output"
OUT_DIR.mkdir(exist_ok=True)

# ------- seed venues (numeric poiIds / hotelIds). Expand as needed -------

# Verified 2026-04-23 via ctrip_discover_pois.py — these 12 POIs return real
# Chinese reviews from the m.ctrip.com review API. Names were not recovered by
# the discovery regex; check each POI manually at
#   https://you.ctrip.com/sight/<anycity>/<poi_id>.html
# The old 75xxx seeds were wrong (empty 425-byte responses) and have been removed.
ATTRACTION_POIS = {
    "poi_136018827":  136018827,
    "poi_153337667":  153337667,
    "poi_136452473":  136452473,
    "poi_109876":     109876,
    "poi_80603":      80603,
    "poi_76517":      76517,
    "poi_79207":      79207,
    "poi_76523":      76523,
    "poi_86740":      86740,
    "poi_61967680":   61967680,
    "poi_145194461":  145194461,
    "poi_136601294":  136601294,
}

# Hotel seeds — add more IDs from hotels.ctrip.com Malaysia pages
HOTEL_IDS = {
    "Shangri_La_KL":         429066,
    "Mandarin_Oriental_KL":  429078,
    "Hilton_KL":             429059,
    "Le_Meridien_KL":        429048,
    "Grand_Hyatt_KL":        429082,
    "Traders_Hotel_KL":      429067,
    # Penang
    "Eastern_Oriental_Penang": 429110,
    "Shangri_La_Rasa_Sayang":  429111,
    # Langkawi
    "Four_Seasons_Langkawi":  429130,
    "The_Datai_Langkawi":     429131,
}

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")


def sleep_jitter(base: float = 2.0, spread: float = 1.0) -> None:
    time.sleep(base + random.random() * spread)


def fetch_attraction_reviews(poi_id: int, page: int, session: requests.Session) -> list[dict]:
    """POST to Ctrip attraction comment API."""
    url = "https://m.ctrip.com/restapi/soa2/13444/json/getCommentCollapseList"
    payload = {
        "arg": {
            "channelType": 2,
            "collapseType": 0,
            "commentTagId": 0,
            "pageIndex": page,
            "pageSize": 10,
            "poiId": poi_id,
            "sourceType": 1,
            "sortType": 3,
            "starType": 0,
        },
        "head": {"cid": "09031052311035410190", "ctok": "", "cver": "1.0",
                 "lang": "01", "sid": "8888", "syscode": "09", "auth": "",
                 "extension": []}
    }
    r = session.post(url, json=payload, timeout=15)
    if page == 1:
        print(f"    [debug] attraction poi={poi_id} status={r.status_code} "
              f"len={len(r.text)} head={r.text[:300]!r}")
    if r.status_code != 200:
        return []
    try:
        items = r.json().get("result", {}).get("items", []) or []
    except json.JSONDecodeError:
        return []
    out = []
    for it in items:
        body = it.get("content", "").strip()
        if not body:
            continue
        out.append({
            "review_id": str(it.get("commentId", "")),
            "user":      it.get("userNick", "") or (it.get("userInfo") or {}).get("userNick", ""),
            "rating":    str(it.get("score", "")),
            "date":      it.get("publishTypeTag", "") or it.get("publishTime", ""),
            "title":     "",
            "review":    body,
            "useful":    str(it.get("usefulCount", 0)),
        })
    return out


def fetch_hotel_reviews(hotel_id: int, page: int, session: requests.Session) -> list[dict]:
    """POST to Ctrip hotel review API."""
    url = "https://m.ctrip.com/restapi/soa2/24626/json/getCommentList"
    payload = {
        "hotelId": hotel_id,
        "pageIndex": page,
        "pageSize": 10,
        "tagId": 0,
        "needStatistic": False,
    }
    r = session.post(url, json=payload, timeout=15)
    if page == 1:
        print(f"    [debug] hotel id={hotel_id} status={r.status_code} "
              f"len={len(r.text)} head={r.text[:300]!r}")
    if r.status_code != 200:
        return []
    try:
        items = r.json().get("otherData", {}).get("commentList", []) or []
    except json.JSONDecodeError:
        return []
    out = []
    for it in items:
        body = it.get("content", "").strip()
        if not body:
            continue
        out.append({
            "review_id": str(it.get("commentId", "")),
            "user":      it.get("nickName", ""),
            "rating":    str(it.get("rating", "")),
            "date":      it.get("checkInDate", "") or it.get("commentDate", ""),
            "title":     "",
            "review":    body,
            "useful":    str(it.get("usefulNum", 0)),
        })
    return out


def scrape(target: str, max_per_venue: int) -> None:
    session = requests.Session()
    session.headers.update({
        "User-Agent": UA,
        "Accept":     "application/json, text/plain, */*",
        "Content-Type": "application/json;charset=UTF-8",
        "Accept-Language": "zh-CN,zh;q=0.9",
        "Origin":     "https://m.ctrip.com",
        "Referer":    "https://m.ctrip.com/",
    })

    if target == "attractions":
        seeds = ATTRACTION_POIS
        fetch_fn = fetch_attraction_reviews
        kind = "attraction"
    elif target == "hotels":
        seeds = HOTEL_IDS
        fetch_fn = fetch_hotel_reviews
        kind = "hotel"
    else:
        raise SystemExit(f"unknown --target {target}")

    out_path = OUT_DIR / f"ctrip_{target}_raw.csv"
    err_path = OUT_DIR / f"ctrip_{target}_errors.log"
    write_header = not out_path.exists()
    f_out = open(out_path, "a", newline="", encoding="utf-8-sig")
    fieldnames = [f"{kind}_slug", f"{kind}_id", "review_id", "user", "rating", "date",
                  "title", "review", "useful"]
    writer = csv.DictWriter(f_out, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()
    f_err = open(err_path, "a", encoding="utf-8")

    total = 0
    try:
        for slug, vid in seeds.items():
            print(f"\n[{kind}] {slug} ({vid})")
            got = 0
            page = 1
            while got < max_per_venue:
                revs = fetch_fn(vid, page, session)
                sleep_jitter()
                if not revs:
                    break
                for r in revs:
                    writer.writerow({
                        f"{kind}_slug": slug,
                        f"{kind}_id":   vid,
                        **r,
                    })
                    got += 1
                    total += 1
                    if got >= max_per_venue:
                        break
                if len(revs) < 10:
                    break
                page += 1
            print(f"  got {got} reviews   (total {total})")
            f_out.flush()
    finally:
        f_out.close()
        f_err.close()

    print(f"\n[done] total reviews: {total}")
    print(f"[done] -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["attractions", "hotels"], default="attractions")
    ap.add_argument("--max-per-venue", type=int, default=100)
    args = ap.parse_args()
    scrape(args.target, args.max_per_venue)
