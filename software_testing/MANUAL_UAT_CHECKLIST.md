# Manual UAT Checklist

Use this checklist during final acceptance testing and defense rehearsal.

## Home / Research Overview

- [ ] Page opens without error.
- [ ] Global time filter changes the scope correctly.
- [ ] Rising Theme Watch shows actionable themes only.
- [ ] Platform Risk Watch is visible and non-empty.

## Place Intelligence

- [ ] Page opens without error.
- [ ] Platform filter includes `tripadvisor` and `google_reviews` when available.
- [ ] Location and place filters update the metrics.
- [ ] Recent Escalations table changes with filters.
- [ ] Google Play source expansion is documented in the current package materials.

## Review Intelligence Lab

- [ ] Pure English positive review returns reasonable positive output.
- [ ] Pure Chinese complaint returns reasonable complaint output.
- [ ] Pure Malay complaint returns reasonable complaint output.
- [ ] Code-mixed review shows clause-level sentiment breakdown.
- [ ] `Supervised experimental heads` mode loads and returns a plausible complaint-state/theme label.
- [ ] Theme routing result and governance recommendation look consistent.

## Governance & Action Center

- [ ] Page opens without error.
- [ ] Theme Evolution Watch is visible.
- [ ] Recent Escalation Watch is visible.
- [ ] Selecting a theme updates the detail panel correctly.

## Final Packaging

- [ ] `FINAL_REPORT_PACKAGE.md` matches the current system state.
- [ ] `results/final_frozen_snapshot.md` matches the current frozen numbers used in the thesis and slides.
- [ ] `final_page_manifest.json` matches the current pages.
- [ ] Screenshots match the actual latest UI.
- [ ] Complaint-state evaluation files are the manually reviewed final version.
- [ ] Neutral error analysis files are present.
- [ ] Theme-routing review pack exists for manual spot-check and supervisor review.
- [ ] `results/chinese_malay_source_catalog.md` reflects the latest source-expansion strategy.