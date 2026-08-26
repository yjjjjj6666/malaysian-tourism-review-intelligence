"""
TripAdvisor Malaysia Attractions Scraper
=========================================

Scrapes reviews for Malaysian tourist attractions from TripAdvisor.

Target: ~200 attractions x 50-100 reviews = ~10k-20k reviews.

ETHICAL / LEGAL NOTES (READ BEFORE RUNNING):
  - Technically violates TripAdvisor ToS (automated access prohibited).
  - Academic / research use is widely practiced; document the scraping clearly
    in your thesis methodology + limitations section.
  - Use generous delays (2-4 s between requests) to avoid load on their servers.
  - Do NOT redistribute scraped data publicly. Use only for this thesis.
  - Attribute source: "Review text scraped from TripAdvisor.com, 2026-04."

USAGE:
  python tripadvisor_attractions.py --max-attractions 200 --reviews-per 80

OUTPUT:
  scrapers/output/tripadvisor_attractions_raw.csv
  scrapers/output/tripadvisor_attractions_errors.log
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

HERE = Path(__file__).parent
OUT_DIR = HERE / "output"
OUT_DIR.mkdir(exist_ok=True)

UA_POOL = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
]

# Malaysia region seed URLs on TripAdvisor. Each "Attractions-gXXXXXX" is a region id.
SEED_REGIONS = {
    "Kuala_Lumpur":  "https://www.tripadvisor.com/Attractions-g298570-Activities-Kuala_Lumpur_Wilayah_Persekutuan.html",
    "Penang":        "https://www.tripadvisor.com/Attractions-g298303-Activities-Penang_Island_Penang.html",
    "Langkawi":      "https://www.tripadvisor.com/Attractions-g298283-Activities-Langkawi_Langkawi_District_Kedah.html",
    "Malacca":       "https://www.tripadvisor.com/Attractions-g306997-Activities-Melaka_Central_Melaka_District_Melaka_State.html",
    "Johor_Bahru":   "https://www.tripadvisor.com/Attractions-g298284-Activities-Johor_Bahru_Johor_Bahru_District_Johor.html",
    "Kota_Kinabalu": "https://www.tripadvisor.com/Attractions-g298287-Activities-Kota_Kinabalu_Kota_Kinabalu_District_West_Coast_Division_Sabah.html",
    "Kuching":       "https://www.tripadvisor.com/Attractions-g298285-Activities-Kuching_Kuching_Division_Sarawak.html",
    "Ipoh":          "https://www.tripadvisor.com/Attractions-g298282-Activities-Ipoh_Kinta_District_Perak.html",
    "Cameron_Highlands": "https://www.tripadvisor.com/Attractions-g298281-Activities-Cameron_Highlands_Pahang.html",
    "Genting_Highlands": "https://www.tripadvisor.com/Attractions-g608526-Activities-Genting_Highlands_Pahang.html",
}


def sleep_jitter(base: float = 2.5, spread: float = 1.5) -> None:
    time.sleep(base + random.random() * spread)


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "User-Agent": random.choice(UA_POOL),
        "Accept-Language": "en-US,en;q=0.9",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    })
    return s


def fetch(session: requests.Session, url: str, retries: int = 3) -> str | None:
    for attempt in range(retries):
        try:
            r = session.get(url, timeout=20)
            if r.status_code == 200:
                return r.text
            if r.status_code in (403, 429):
                print(f"  [!] {r.status_code} on {url[:80]} — backing off...")
                time.sleep(10 + attempt * 10)
                session.headers["User-Agent"] = random.choice(UA_POOL)
                continue
            print(f"  [!] HTTP {r.status_code} on {url[:80]}")
            return None
        except requests.RequestException as e:
            print(f"  [!] exception {e} on {url[:80]}")
            time.sleep(5)
    return None


def parse_attraction_list(html: str) -> list[tuple[str, str]]:
    """Return [(attraction_name, attraction_url)] from a region landing page."""
    soup = BeautifulSoup(html, "html.parser")
    out = []
    seen = set()
    # TripAdvisor uses Attraction_Review URL pattern for each attraction card
    for a in soup.select("a[href*='/Attraction_Review-']"):
        href = a.get("href", "")
        text = a.get_text(strip=True)
        if not href or not text or len(text) < 3:
            continue
        full = href if href.startswith("http") else "https://www.tripadvisor.com" + href
        full = full.split("#")[0]
        key = full.split("-Reviews-")[0]  # dedupe by attraction id, not by review page
        if key in seen:
            continue
        seen.add(key)
        out.append((text, full))
    return out


def build_review_page_url(base_url: str, offset: int) -> str:
    """TripAdvisor paginates via -or<N>- in the URL slug before 'Reviews-'."""
    if offset == 0:
        return base_url
    if "-Reviews-" in base_url:
        return base_url.replace("-Reviews-", f"-Reviews-or{offset}-")
    return base_url  # fallback


def parse_review_page(html: str) -> list[dict]:
    """Extract (title, body, rating, date, language) from an attraction reviews page."""
    soup = BeautifulSoup(html, "html.parser")
    results = []
    # TripAdvisor review cards: try the common selectors. Structure changes over time.
    cards = soup.select("div[data-reviewid]") or soup.select("div.review-container")
    for c in cards:
        rid = c.get("data-reviewid") or ""
        title_el = c.select_one("span.noQuotes, a.title span, div.quote a")
        title = title_el.get_text(strip=True) if title_el else ""
        body_el = c.select_one("q.partial_entry, q span, p._T.FKffI") or c.select_one("q")
        body = body_el.get_text(" ", strip=True) if body_el else ""
        rating = ""
        bub = c.select_one("span.ui_bubble_rating")
        if bub:
            cls = " ".join(bub.get("class", []))
            m = re.search(r"bubble_(\d+)", cls)
            if m:
                rating = str(int(m.group(1)) / 10.0)
        date_el = c.select_one("span.ratingDate, span._T.noQuotes") or c.select_one("span[class*=ratingDate]")
        date = date_el.get("title") if (date_el and date_el.has_attr("title")) else (date_el.get_text(strip=True) if date_el else "")
        if not body:
            continue
        results.append({
            "review_id": rid,
            "title": title,
            "review": body,
            "rating": rating,
            "date": date,
        })
    return results


def scrape(max_attractions: int, reviews_per: int) -> None:
    session = make_session()
    out_path = OUT_DIR / "tripadvisor_attractions_raw.csv"
    err_path = OUT_DIR / "tripadvisor_attractions_errors.log"

    fieldnames = ["city", "attraction", "attraction_url", "review_id", "title", "review", "rating", "date"]
    write_header = not out_path.exists()
    f_out = open(out_path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(f_out, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()
    f_err = open(err_path, "a", encoding="utf-8")

    attractions_collected = 0
    reviews_collected = 0

    try:
        for city, seed_url in SEED_REGIONS.items():
            if attractions_collected >= max_attractions:
                break
            print(f"\n[city] {city}  {seed_url}")
            html = fetch(session, seed_url)
            sleep_jitter()
            if not html:
                f_err.write(f"CITY_FAIL {city}\n")
                continue
            attractions = parse_attraction_list(html)
            print(f"  found {len(attractions)} attractions on seed page")
            # Some TripAdvisor region pages show ~30 per page; first page is enough for top items.

            for name, url in attractions:
                if attractions_collected >= max_attractions:
                    break
                print(f"  [attraction] {name[:60]}")
                collected_for_this = 0
                for offset in range(0, reviews_per, 10):   # TripAdvisor shows 10 reviews/page
                    page_url = build_review_page_url(url, offset)
                    page_html = fetch(session, page_url)
                    sleep_jitter(base=3.0, spread=1.5)
                    if not page_html:
                        f_err.write(f"REVIEW_FAIL {page_url}\n")
                        break
                    revs = parse_review_page(page_html)
                    if not revs:
                        break
                    for r in revs:
                        writer.writerow({
                            "city": city,
                            "attraction": name,
                            "attraction_url": url,
                            **r,
                        })
                        collected_for_this += 1
                        reviews_collected += 1
                        if collected_for_this >= reviews_per:
                            break
                    if len(revs) < 10:  # last page
                        break
                attractions_collected += 1
                print(f"    got {collected_for_this} reviews   (total {reviews_collected})")
                f_out.flush()

    finally:
        f_out.close()
        f_err.close()

    print(f"\n[done] attractions={attractions_collected}, reviews={reviews_collected}")
    print(f"[done] -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-attractions", type=int, default=200)
    ap.add_argument("--reviews-per", type=int, default=80)
    args = ap.parse_args()
    scrape(args.max_attractions, args.reviews_per)
