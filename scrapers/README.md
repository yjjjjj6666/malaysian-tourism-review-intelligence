# Malaysia Tourism Review Scrapers

Two scrapers for augmenting the Malaysia tourism review dataset with **attractions**
(missing from Kaggle) and **Chinese-language** reviews (missing from Western platforms).

## Legal / ethical disclaimer (MUST READ)

Both scrapers technically violate their respective platform's Terms of Service
(automated access). Academic research use is widely practiced but you must:

1. Document the scraping clearly in thesis **Methodology** and **Limitations**.
2. **Do not redistribute** scraped data publicly. Use only for this thesis.
3. Attribute sources: "Review text scraped from TripAdvisor.com / Ctrip.com, 2026-04."
4. Use the throttling settings as configured (2-4 s between requests). Do not
   lower them to "go faster" — that risks IP bans AND is more unethical.
5. If either site returns HTTP 429 (rate limit) or 403 (forbidden) repeatedly,
   STOP and wait 24 hours before retrying. Do not aggressively rotate IPs.

## Install

```bash
pip install requests beautifulsoup4 langdetect
```

## Scraper A: TripAdvisor Attractions (English, occasional ms/zh)

Covers the gap of zero attraction reviews in your current dataset.

```bash
cd scrapers
python tripadvisor_attractions.py --max-attractions 200 --reviews-per 80
```

- Target: 200 attractions across 10 Malaysian cities (KL, Penang, Langkawi,
  Malacca, JB, Kota Kinabalu, Kuching, Ipoh, Cameron Highlands, Genting).
- Expected output: ~10,000-16,000 reviews.
- Runtime: 6-12 hours (throttled). Safe to resume — output appends.
- Output: `scrapers/output/tripadvisor_attractions_raw.csv`

## Scraper B: Ctrip Malaysia (Chinese reviews, attractions + hotels)

Covers the gap of near-zero Chinese reviews in your current dataset.

```bash
# Chinese attraction reviews (top Malaysian POIs)
python ctrip_malaysia.py --target attractions --max-per-venue 100

# Chinese hotel reviews (top Malaysian hotels)
python ctrip_malaysia.py --target hotels --max-per-venue 80
```

- Target attractions: 23 POIs seeded (Petronas Towers, Batu Caves, Penang Hill,
  Langkawi Sky Bridge, Jonker Street, Mount Kinabalu, etc.). Add more IDs in the
  `ATTRACTION_POIS` dict at the top of `ctrip_malaysia.py`.
- Expected output (current seeds): ~2,300 attraction + ~800 hotel reviews.
- Language: near-100% Chinese (Simplified / Traditional).
- Runtime: 1-2 hours.
- Output: `scrapers/output/ctrip_attractions_raw.csv`, `ctrip_hotels_raw.csv`.

### Adding more Ctrip POI IDs

Visit `https://you.ctrip.com/sight/malaysia100042.html`, click any attraction,
and copy the numeric id from the URL. Example:

```
https://you.ctrip.com/sight/kualalumpur359/75104.html
                                           ^^^^^
                                        that's the poiId
```

Add to `ATTRACTION_POIS` dict. Same for hotel ids from `hotels.ctrip.com`.

## Resumability

Both scrapers **append** to their output CSVs and skip re-writing headers,
so you can Ctrl-C and resume — duplicate rows are handled in the later cleaning
step (`scripts/merge_scraped_data.py`, to be written after first successful run).

## After scraping

You will end up with 3 new raw CSVs:

```
scrapers/output/tripadvisor_attractions_raw.csv    (~10-16k en attraction reviews)
scrapers/output/ctrip_attractions_raw.csv          (~2-4k zh attraction reviews)
scrapers/output/ctrip_hotels_raw.csv               (~0.5-1k zh hotel reviews)
```

Send me back the row counts of these 3 files + a sample of 10 rows each.
I will then write the merge + language-detect + dedupe + split pipeline.

## Troubleshooting

- **TripAdvisor 403**: They detect headless scraping. Swap User-Agent and wait
  30 min. Script already rotates UA on 403.
- **Ctrip empty responses**: Their API signature scheme changes occasionally.
  If `fetch_attraction_reviews` returns [] repeatedly for all POIs, open
  https://m.ctrip.com in Chrome DevTools -> Network, find the
  `getCommentCollapseList` POST, and copy-paste the `cid`/`ctok` from the
  request body into the script.
- **Selenium alternative**: If both scripts fail, fall back to browser
  automation via Playwright — slower but more reliable.
