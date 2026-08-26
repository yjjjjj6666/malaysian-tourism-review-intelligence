# Annotation Codebook v2 — Multilingual Tourism Complaint Topics
### (revised from v1 using the A0 IAA confusion diagnosis; target inter-annotator agreement ≥ 0.60)

> **Why v2 exists.** The v1 two-round Cohen's κ was only **0.48** (raw agreement 56%).
> The A0 diagnosis (`analysis/A0_IAA_DIAGNOSIS.md`) showed the disagreement is concentrated in
> (a) two badly-defined classes — **location_access (21% agreement)** and **other (22%)** — and
> (b) a few confusable pairs — **food↔cleanliness (13)**, **service↔other (12)**, **food↔service (8)**,
> **service↔location_access (8)**, **service↔value (6)**. Most of these are reviews that genuinely
> contain **two topics**, but v1 forced a single "dominant" label, so the two annotators split.
> v2 fixes this with: (1) **multi-label annotation**, (2) **negative definitions** (what each class is NOT),
> (3) **explicit decision rules** for the confusable pairs, and (4) a **closed list** for `other`.

---

## 0. The single biggest change: this is now MULTI-LABEL

- Assign **every** complaint topic the review raises, not just one.
- A review can have 1, 2, or 3 topics. Do not pick a "dominant" one.
- If the review raises four or more, record the three clearest and flag it for adjudication.
- This removes the main source of v1 disagreement: reviews like *"food was so-so and the wait was an hour"* now get **both** `food` **and** `service` (in v1 one annotator said food, the other service).

---

## 1. The seven topic classes (definition · INCLUDES · does NOT include · examples)

### food
- **Is:** quality, taste, freshness, portion, menu, drinks, how the food itself is.
- **Includes:** smelly / not fresh / raw / undercooked / bland food, wrong dish, small portion.
- **Does NOT include:** dirt, pests, or stains in the environment (→ `cleanliness`); slow food *delivery by staff* (→ `service`).
- **en/zh/ms:** "fish was not fresh / 鱼不新鲜 / ikan tak segar".

### service
- **Is:** any **staff behaviour or human interaction** — attitude, rudeness, waiting time caused by staff, helpfulness, communication, enforcement of rules **by staff**.
- **Includes:** rude/cold staff, slow service, being ignored, staff causing a scene, discriminatory staff, staff enforcing SOP/rules in an unpleasant way, tour-guide behaviour.
- **Does NOT include:** the price being unfair (→ `value`); a booking/app/refund failure with no staff interaction (→ `other`).
- **en/zh/ms:** "rude waiter / 服务冷淡 / staf biadab".

### facility_condition
- **Is:** the **physical state** of room, building, equipment, furniture, fittings.
- **Includes:** broken AC, old/worn furniture, lift not working, smell of smoke/damp, equipment fault.
- **Does NOT include:** dirt/stains/pests (→ `cleanliness`); the place being far or hard to reach (→ `location_access`).
- **en/zh/ms:** "aircon rosak / 空调坏了 / bilik usang".

### cleanliness
- **Is:** **hygiene of the environment** — dirt, stains, dust, pests, mould, smell of dirtiness.
- **Includes:** dirty table/room/toilet, cockroach/insects, stained sheets, mouldy bathroom.
- **Does NOT include:** food being not fresh or smelly (→ `food`); something broken but clean (→ `facility_condition`).
- **en/zh/ms:** "dirty toilet / 厕所很脏 / tandas kotor".

### value
- **Is:** price, value-for-money, hidden fees, overpricing.
- **Includes:** too expensive, not worth it, surprise charges, overpriced for what you get.
- **Does NOT include:** slow/rude staff (→ `service`); a refund/billing **system** failure (→ `other`).
- **en/zh/ms:** "overpriced / 不值这个价 / mahal sangat".

### location_access  *(scope tightened in v2)*
- **Is:** ONLY the **physical place and how to get to/around it** — location, distance, parking, transport, hard to find, external noise reaching the venue.
- **Includes:** far from town, no parking, hard to find, noisy street outside.
- **Does NOT include:** **staff on a tour or at the venue** (→ `service`, even on a tour bus); internal facility problems (→ `facility_condition`); **calls to build more infrastructure or run more services** (→ `other`, see the rule below).
- **Access-defect vs supply-demand rule:** label `location_access` only when the reviewer hits an **access defect while using what already exists** — cannot find the venue, the drop-off point is far, the pin sends them to the wrong place, there is nowhere to park. When the reviewer instead asks for **more infrastructure or higher service frequency** ("they should build more train stations", "patut buat 5 trip", "buat stesen keretapi banyak sikit"), the complaint is about **provision and policy**, not about a defect in an existing facility → label `other`.
- **en/zh/ms:** "no parking / 停车难 / susah cari tempat letak kereta".

### other  *(now a CLOSED list — use only if it matches one of these)*
- **Use `other` only for:** booking/reservation system errors, payment/refund/billing **system** failures, the app itself (crashes, login), photos not matching reality, policy/rules problems **not** caused by staff behaviour, COVID/SOP rules themselves (not staff enforcing them), **service-provision or infrastructure-density demands** (too few train stations, too few daily trips, tickets must be booked months ahead because capacity is too low).
- **Do NOT use `other` as a "not sure" bucket.** If you are unsure, pick the closest specific class from the six above and add a note; do **not** default to `other`.
- **en/zh/ms:** "booking failed / 订单出错 / tempahan gagal".

---

## 2. Decision rules for the confusable pairs (from A0)

1. **food vs cleanliness** *(13 disagreements)* — Ask: is the problem the **food's own quality** (smell, freshness, raw, taste) or the **environment's hygiene** (dirt, pests, stains)? Food property → `food`; environment hygiene → `cleanliness`. If both ("raw food **and** dirty plates"), label **both**.
2. **service vs other** *(12)* — Any **staff/human behaviour** is `service`, even if unusual (racism, scenes, SOP enforcement). `other` is only for the closed system list in §1. A booking failure with no staff = `other`; staff handling it badly = also `service`.
3. **food vs service** *(8)* — Food taste/quality = `food`; the **wait, the staff, the serving** = `service`. Reviews with both ("food so-so, one-hour wait") get **both**.
4. **service vs location_access** *(8)* — A person (guide, driver, staff) behaving = `service`. The place/route/parking = `location_access`. A "cold tour guide" is `service`, not `location_access`.
5. **service vs value** *(6)* — Slow/rude staff = `service`; "not worth the price" = `value`. "Overrated and slow" = **both**.
6. **facility_condition vs location_access** *(5)* — Broken/old things **inside** = `facility_condition`; the place being far/noisy/hard to reach = `location_access`.
7. **location_access vs other (provision demands)** — Ask: is the reviewer reporting an **access defect in something that already exists**, or asking for **more of it to be built/run**? "I could not find the entrance", "the drop-off is a long walk", "the map pin is wrong" = `location_access`. "They should build more stations", "there should be 5 trips a day, not 2", "tickets sell out 3 months ahead" = `other` (service provision / policy). Frequency, capacity, and density demands are never `location_access`.

---

## 3. Multi-label assignment rules

- Read the whole review (across languages if code-switched).
- Mark **every** topic that has a real complaint or clear negative mention.
- A purely **positive** mention is NOT a complaint topic (e.g., "food was great" alone → do not tag `food`). Tag a topic only when there is a problem or a clearly negative/critical point about it.
- Order the labels by how strongly they are expressed (primary, secondary, third) — but all carry equal weight in the gold set.

---

## 4. Tie-breaking and unsure handling
- **Two topics equally present:** label both (this is the point of multi-label).
- **Genuinely cannot decide between two specific classes:** pick the one matching the **decision rules in §2**; if still tied, choose the class with the more concrete evidence and add a note.
- **Nothing fits any of the six specific classes AND it matches the §1 `other` closed list:** use `other`.
- **Nothing fits at all / not a complaint:** leave topics empty and mark `needs_discussion = yes`. Do **not** force `other`.

---

## 5. Process
1. Open the worksheet (CSV/Sheets). For each row, fill the seven binary topic columns
   `ml_food, ml_service, ml_facility_condition, ml_cleanliness, ml_value, ml_location_access, ml_other`
   (1 = topic present, 0 = absent), plus `sentiment` and `notes`.
2. Annotate independently. Do not look up the review online or use AI assistants.
3. Disagreements are resolved in an **adjudication round** by a third annotator; the adjudicated set is the gold.

---

## 6. Changelog v1 → v2 (for the thesis methodology section)
| Change | Reason (A0 evidence) |
|---|---|
| Single "dominant" label → **multi-label** | Most disagreement was reviews with two real topics split between annotators (food↔service 8, service↔value 6, etc.). |
| Added **negative definitions** ("does NOT include") to every class | κ-killers `location_access` (21%) and `other` (22%) had no boundaries. |
| `other` made a **closed list**; banned as an "unsure" bucket | service↔other (12) and food↔other (6): `other` was absorbing real specific-class cases. |
| `location_access` scope **tightened** to physical place/access only | service↔location_access (8): staff-on-tour was being mislabelled location. |
| Added the **access-defect vs provision-demand** boundary (`location_access` vs `other`) | Adjudication case (pilot_0079, KTM): "build more stations / run more trips" is an infrastructure-density and service-frequency demand, not an access defect in an existing facility. Kept as `other`. |
| Explicit **food vs cleanliness** rule (food property vs environment hygiene) | The single biggest pair (13 disagreements). |
| Removed the v1 rule "pick the closest topic even with no complaint" | It injected noise into a complaint task. |

**Target after re-annotation with v2:** Krippendorff's α (MASI distance, multi-label) **≥ 0.60** on a fresh 3-annotator sample.
