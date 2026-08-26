"""
Verified Ctrip Malaysia attraction scraper.

This script replaces the unsafe automatic POI discovery route. It only fetches
reviews from hand-listed Ctrip attraction pages whose URL/name/location can be
checked before use. For each page it:

1. opens the Ctrip attraction page,
2. extracts the internal Ctrip poiId, name, district and address from
   __NEXT_DATA__,
3. keeps the page only if it is Malaysia-local according to explicit metadata,
4. fetches Chinese reviews with the internal poiId, and
5. writes full provenance columns so every review can be audited later.

Do not merge output into the thesis corpus until the generated
ctrip_verified_malaysia_attractions_pois.csv has been inspected.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import requests

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

# Hand-listed Malaysia-local Ctrip attraction pages.
# These URLs come from Malaysia destination/city pages on Ctrip, not from the
# previously contaminated numeric-ID auto-discovery output.
VERIFIED_PAGE_URLS = [
    # Kuala Lumpur / Selangor / Genting
    "https://you.ctrip.com/sight/kualalumpur45/2506181.html",
    "https://you.ctrip.com/sight/kualalumpur45/3500.html",
    "https://you.ctrip.com/sight/kualalumpur45/1415964.html",
    "https://you.ctrip.com/sight/subangjaya14854/8084.html",
    "https://you.ctrip.com/sight/kualalumpur45/3509.html",
    "https://you.ctrip.com/sight/gentinghighlands561/138955.html",
    "https://you.ctrip.com/sight/kualalumpur45/69966505.html",
    # Langkawi
    "https://you.ctrip.com/sight/langkawi539/109787.html",
    "https://you.ctrip.com/sight/langkawi539/109788.html",
    "https://you.ctrip.com/sight/langkawi539/1490560.html",
    "https://you.ctrip.com/sight/langkawi539/1700271.html",
    "https://you.ctrip.com/sight/langkawi539/30016.html",
    "https://you.ctrip.com/sight/langkawi539/30017.html",
    "https://you.ctrip.com/sight/langkawi539/18459.html",
    # Kota Kinabalu / Sabah
    "https://you.ctrip.com/sight/gayaisland1446556/146458.html",
    "https://you.ctrip.com/sight/kotakinabalu583/137043.html",
    "https://you.ctrip.com/sight/kotakinabalu583/146459.html",
    "https://you.ctrip.com/sight/kotakinabalu583/18446.html",
    "https://you.ctrip.com/sight/kotakinabalu583/30040.html",
    "https://you.ctrip.com/sight/mantananiislands14893/87605.html",
    "https://you.ctrip.com/sight/kotakinabalu583/141199393.html",
    # Malacca
    "https://you.ctrip.com/sight/melaka42/122838.html",
    "https://you.ctrip.com/sight/melaka42/1482284.html",
    "https://you.ctrip.com/sight/melaka42/3457.html",
    "https://you.ctrip.com/sight/melaka42/4690346.html",
    "https://you.ctrip.com/sight/melaka42/4800453.html",
    "https://you.ctrip.com/sight/melakatengah1453652/1482282.html",
    # Penang
    "https://you.ctrip.com/sight/georgetown57611/1481815.html",
    "https://you.ctrip.com/sight/georgetown57611/2123229.html",
    "https://you.ctrip.com/sight/georgetown57611/3449.html",
    "https://you.ctrip.com/sight/northeastpenangisland1453378/3484.html",
    "https://you.ctrip.com/sight/southwestpenangisland1453653/1481799.html",
    "https://you.ctrip.com/sight/southwestpenangisland1453653/1746326.html",
]

MALAYSIA_DISTRICT_HINTS = {
    "吉隆坡",
    "兰卡威",
    "亚庇",
    "沙巴",
    "槟城",
    "乔治市",
    "马六甲",
    "云顶高原",
    "双溪大年",
    "梳邦再也",
    "布城",
    "柔佛",
    "古晋",
    "怡保",
    "美人鱼岛",
    "Malaysia",
    "Kuala Lumpur",
    "Langkawi",
    "Kota Kinabalu",
    "Sabah",
    "Penang",
    "George Town",
    "Melaka",
    "Malacca",
    "Genting",
    "Subang Jaya",
    "Mantanani",
}


def make_page_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(
        {
            "User-Agent": UA,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.7",
        }
    )
    return s


def make_api_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(
        {
            "User-Agent": UA,
            "Accept": "application/json, text/plain, */*",
            "Content-Type": "application/json;charset=UTF-8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.7",
            "Origin": "https://m.ctrip.com",
            "Referer": "https://m.ctrip.com/",
        }
    )
    return s


def extract_next_data(page_html: str) -> dict[str, Any]:
    m = re.search(
        r'<script id="__NEXT_DATA__" type="application/json"[^>]*>(.*?)</script>',
        page_html,
        flags=re.S,
    )
    if not m:
        raise ValueError("__NEXT_DATA__ not found")
    return json.loads(html.unescape(m.group(1)))


def nested_get(obj: dict[str, Any], path: list[str], default: Any = None) -> Any:
    cur: Any = obj
    for key in path:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(key)
    return default if cur is None else cur


def extract_poi(page_url: str, session: requests.Session) -> dict[str, Any]:
    r = session.get(page_url, timeout=20, allow_redirects=True)
    r.raise_for_status()
    data = extract_next_data(r.text)
    detail = nested_get(data, ["props", "pageProps", "initialState", "poiDetail"], {})
    if not isinstance(detail, dict) or not detail:
        raise ValueError("poiDetail not found")

    title_match = re.search(r"<title>(.*?)</title>", r.text, flags=re.S)
    title = html.unescape(re.sub(r"\s+", " ", title_match.group(1))).strip() if title_match else ""

    poi = {
        "page_url": page_url,
        "resolved_url": r.url,
        "business_id": detail.get("businessId"),
        "internal_poi_id": detail.get("poiId"),
        "poi_name": detail.get("poiName") or "",
        "poi_ename": detail.get("poiEName") or "",
        "district_name": detail.get("districtName") or "",
        "district_ename": detail.get("districtEName") or "",
        "address": detail.get("address") or "",
        "comment_score": detail.get("commentScore"),
        "comment_count_page": detail.get("commentCount"),
        "is_overseas": detail.get("isOverseas"),
        "in_china": detail.get("inChina"),
        "title": title,
    }
    poi["is_malaysia_verified"] = is_malaysia_poi(poi)
    return poi


def is_malaysia_poi(poi: dict[str, Any]) -> bool:
    haystack = " ".join(
        str(poi.get(k, ""))
        for k in ["page_url", "resolved_url", "poi_name", "poi_ename", "district_name", "district_ename", "address", "title"]
    )
    has_hint = any(h in haystack for h in MALAYSIA_DISTRICT_HINTS)
    # Ctrip pages for Malaysia are overseas and not in mainland China. The
    # textual hint prevents a redirected Japan/China page from being accepted.
    return bool(poi.get("is_overseas") is True and poi.get("in_china") is False and has_hint)


def fetch_review_page(internal_poi_id: int, page: int, session: requests.Session) -> list[dict[str, Any]]:
    url = "https://m.ctrip.com/restapi/soa2/13444/json/getCommentCollapseList"
    payload = {
        "arg": {
            "channelType": 2,
            "collapseType": 0,
            "commentTagId": 0,
            "pageIndex": page,
            "pageSize": 10,
            "poiId": int(internal_poi_id),
            "sourceType": 1,
            "sortType": 3,
            "starType": 0,
        },
        "head": {
            "cid": "09031052311035410190",
            "ctok": "",
            "cver": "1.0",
            "lang": "01",
            "sid": "8888",
            "syscode": "09",
            "auth": "",
            "extension": [],
        },
    }
    r = session.post(url, json=payload, timeout=20)
    if r.status_code != 200:
        return []
    try:
        items = r.json().get("result", {}).get("items", []) or []
    except json.JSONDecodeError:
        return []
    rows: list[dict[str, Any]] = []
    for it in items:
        body = str(it.get("content") or "").strip()
        if not body:
            continue
        rows.append(
            {
                "review_id": str(it.get("commentId", "")),
                "user": it.get("userNick", "") or (it.get("userInfo") or {}).get("userNick", ""),
                "rating": it.get("score", ""),
                "date": it.get("publishTypeTag", "") or it.get("publishTime", ""),
                "review": body,
                "useful": it.get("usefulCount", 0),
            }
        )
    return rows


def write_pois(pois: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "page_url",
        "resolved_url",
        "business_id",
        "internal_poi_id",
        "poi_name",
        "poi_ename",
        "district_name",
        "district_ename",
        "address",
        "comment_score",
        "comment_count_page",
        "is_overseas",
        "in_china",
        "is_malaysia_verified",
        "title",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for poi in pois:
            w.writerow({k: poi.get(k, "") for k in fields})


def scrape(max_per_venue: int, delay: float, probe_only: bool) -> None:
    page_session = make_page_session()
    api_session = make_api_session()
    poi_rows: list[dict[str, Any]] = []

    print(f"[1/2] Resolving {len(VERIFIED_PAGE_URLS)} hand-listed Ctrip pages...")
    for i, url in enumerate(VERIFIED_PAGE_URLS, 1):
        try:
            poi = extract_poi(url, page_session)
            status = "OK" if poi["is_malaysia_verified"] else "SKIP"
            print(
                f"  [{i:02d}] {status} id={poi.get('internal_poi_id')} "
                f"name={poi.get('poi_name')} district={poi.get('district_name')} "
                f"comments={poi.get('comment_count_page')}"
            )
            poi_rows.append(poi)
        except Exception as exc:
            print(f"  [{i:02d}] ERROR {url}: {exc}")
        time.sleep(0.25 + random.random() * 0.25)

    poi_path = OUT_DIR / "ctrip_verified_malaysia_attractions_pois.csv"
    write_pois(poi_rows, poi_path)
    print(f"[save] POI audit -> {poi_path}")

    verified = [p for p in poi_rows if p.get("is_malaysia_verified") and p.get("internal_poi_id")]
    if probe_only:
        print("[probe-only] Not fetching reviews.")
        return

    out_path = OUT_DIR / "ctrip_verified_malaysia_attractions_raw.csv"
    fields = [
        "page_url",
        "resolved_url",
        "business_id",
        "internal_poi_id",
        "poi_name",
        "poi_ename",
        "district_name",
        "district_ename",
        "address",
        "comment_count_page",
        "review_id",
        "user",
        "rating",
        "date",
        "review",
        "useful",
    ]

    print(f"\n[2/2] Fetching reviews from {len(verified)} verified Malaysia POIs...")
    total = 0
    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for poi in verified:
            got = 0
            page = 1
            print(f"\n[fetch] {poi['poi_name']} ({poi['internal_poi_id']})")
            while got < max_per_venue:
                rows = fetch_review_page(int(poi["internal_poi_id"]), page, api_session)
                time.sleep(delay + random.random() * max(delay, 0.1))
                if not rows:
                    break
                for row in rows:
                    w.writerow(
                        {
                            "page_url": poi.get("page_url"),
                            "resolved_url": poi.get("resolved_url"),
                            "business_id": poi.get("business_id"),
                            "internal_poi_id": poi.get("internal_poi_id"),
                            "poi_name": poi.get("poi_name"),
                            "poi_ename": poi.get("poi_ename"),
                            "district_name": poi.get("district_name"),
                            "district_ename": poi.get("district_ename"),
                            "address": poi.get("address"),
                            **row,
                        }
                    )
                    got += 1
                    total += 1
                    if got >= max_per_venue:
                        break
                if len(rows) < 10:
                    break
                page += 1
            print(f"  got {got} reviews (total {total})")
            f.flush()

    print(f"\n[done] total reviews: {total}")
    print(f"[done] raw reviews -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-venue", type=int, default=300)
    ap.add_argument("--delay", type=float, default=0.4)
    ap.add_argument("--probe-only", action="store_true")
    args = ap.parse_args()
    scrape(args.max_per_venue, args.delay, args.probe_only)


if __name__ == "__main__":
    main()
