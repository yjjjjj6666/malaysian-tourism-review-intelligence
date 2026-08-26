# Multilingual Source Strategy

## Current Position

- Total dashboard reviews: `21532`
- English rows: `16769`
- Malay rows: `1305`
- Chinese rows: `2430`
- Mixed rows: `936`

## Working Principle

- Keep English as the majority language backbone.
- Prioritize Malay and Chinese expansion before collecting more English-only data.
- Treat code-mixed reviews as a real-world supplement rather than a separate target language.

## Recommended Expansion Order

1. Expand DataForSEO Google Reviews for Malaysian local places.
2. Add DataForSEO Tripadvisor live reviews for Malaysian tourism places.
3. Add a filtered Ctrip Malaysia subset for Chinese tourism review support.
4. Keep Google Play Malay reviews as a multilingual support source.
5. Use Booking.com Malaysia subset only if additional English hotel coverage is still needed.
6. Use ASAP only as auxiliary Chinese training data, not as a core thesis source.

## Why This Order

- Google Reviews and Tripadvisor are the best sources for real Malaysian place reviews.
- Ctrip is the best candidate to strengthen Chinese tourism language coverage.
- Google Play is already the strongest multilingual support source in the current system.
- Booking.com is useful but mainly English, so it is not the first thing to add when English already dominates.

## Current Platform-Language Coverage

- `google_play`: en=11578, mixed=1073, ms=1235, unk=94, zh=2347
- `google_reviews`: en=15, mixed=70, ms=49, unk=1, zh=76
- `tripadvisor`: en=4927, mixed=58, ms=6, zh=3

## Source Roles

- `Current DataForSEO Google Reviews`: best immediate live place-review expansion source (English `medium`, Malay `medium`, Chinese `medium`, mixed `high`)
- `Current Google Play app reviews`: multilingual support source, not primary place-review backbone (English `high`, Malay `high`, Chinese `high`, mixed `high`)
- `Current Tripadvisor backbone`: primary English-majority tourism place-review backbone (English `high`, Malay `low`, Chinese `low`, mixed `low`)
- `Ctrip Malaysia subset`: best offline Chinese tourism review boost candidate (English `low`, Malay `low`, Chinese `high`, mixed `low`)
- `DataForSEO Tripadvisor live reviews`: secondary live tourism place-review expansion source (English `high`, Malay `medium`, Chinese `medium`, mixed `medium`)
- `Booking.com Malaysia subset`: English hotel-review backup only if more English lodging coverage is needed (English `high`, Malay `low`, Chinese `low`, mixed `low`)
- `ASAP Chinese restaurant reviews`: auxiliary Chinese training data only, not main thesis source (English `low`, Malay `low`, Chinese `high`, mixed `low`)

## Immediate Action

- Use `data/raw/google_reviews_dataforseo_watchlist_multilingual_priority.csv` as the next live-review acquisition shortlist.
- Keep the project English-majority, but actively close the Malay and Chinese gaps.
- Do not merge auxiliary Chinese datasets into the main warehouse unless they are explicitly filtered to Malaysian tourism places.
