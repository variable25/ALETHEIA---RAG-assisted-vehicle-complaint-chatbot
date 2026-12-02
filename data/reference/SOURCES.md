# Reference data: provenance

Three small, versioned files drive normalisation and scope in the ingestion pipeline. They are
reviewed like code: any change is a pull request, and the version label is bumped when the meaning
changes.

| File | Purpose | SRS / decision | Version |
|---|---|---|---|
| `component_taxonomy_v1.json` | Maps NHTSA component strings to at most 20 taxonomy values plus "Other" | FR-ING-03 | `v1.2` (2026-12-02) |
| `make_deny_list.txt` | Makes excluded from the load scope | FR-ING-04, D-08 | `v1.1` (2026-12-02) |
| `make_aliases_v1.json` | Folds spelling variants of a make into one canonical make; display spellings (`BMW`, `McLaren`) | FR-ING-03 | `v1` (2026-12-02) |

Loaders live in `src/aletheia_data/reference.py`. The directory is found relative to the source
checkout (`data/reference/`); set `ALETHEIA_REFERENCE_DIR` to point at a copy when the package is
installed without the repository.

## Component taxonomy

### Where the strings come from
NHTSA's flat files give each complaint and recall a component description in upper case with a
colon-separated hierarchy, for example `AIR BAGS:FRONTAL:DRIVER SIDE` or
`SERVICE BRAKES, HYDRAULIC:FOUNDATION COMPONENTS` (complaints: field 11, recalls: field 6, 0-based;
see `docs/data-measurement.md`). NHTSA publishes no small standalone component list that matches
these strings, and the large source zips were not available when v1 was written.

**v1.1 status:** v1 was written from knowledge of NHTSA's component naming. On 2026-12-02 it was
compared with the real files (the 2025-2026 complaint file and the recall file, model years
2019-2025, 140,108 component strings, 650 distinct). v1 left **1.9 %** of the strings unmapped,
almost all of them `VISIBILITY/WIPER` (2,364). v1.1 adds a rule for every unmapped string seen, and
**0 strings are now unmapped** in those files. The older complaint files (2015-2019 and 2020-2024)
were not available for the comparison, so the ingestion report must still list unmapped strings
(`ingestion_runs.unmapped_components`) after the first full load.

v1.1 additions, each with its reason:
- `VISIBILITY/WIPER` -> Visibility (NHTSA writes this as one segment, so the `VISIBILITY` rule did
  not match it).
- Child-seat part strings (`Chest Clip, Buckle, Harness`, `Carry Handle, Shell, Base`,
  `Insert, Padding`, `Tether, Lower Anchor (on car seat or vehicle)`,
  `I suspect the car seat is counterfeit`) -> Child seats.
- `COMMUNICATION` (singular, also `: AUTO CRASH NOTIFICATION` and `MANUFACTURER TELEMATICS`) ->
  Electrical system, like the existing `COMMUNICATIONS`.
- `INTERIOR LIGHTING` -> Electrical system. The value "Exterior lighting" is about headlamps and tail
  lamps, so interior and dash lighting go with the electrical system (7 strings in the real files).
- `SERVICE BRAKES, HYDRAULIC; AUTOHOLD BRAKE SYSTEM/BRAKE HOLD` -> Brakes (the segment contains a
  semicolon, so the `SERVICE BRAKES, HYDRAULIC` rule did not match it).
- Explicit "Other" (counted as mapped, not reported): `OTHER` and everything under it,
  `OTHER/I AM NOT SURE`, `EQUIPMENT ADAPTIVE/MOBILITY` (wheelchair lifts and restraints),
  `FIRERELATED`, `ROLLOVER` (a symptom, not a component).

About 10 % of the component references map to "Other" (13,675 of 133,491 in the in-scope records of
the same files), almost all of them NHTSA's own `UNKNOWN OR OTHER` and `EQUIPMENT` strings.

**v1.2 (first full load, all four files):** the ingestion report listed two unmapped strings in the
older complaint files, `NONE` and `Other/Unknown` (a handful of records). Both now map to "Other" explicitly.
Nothing else was unmapped across all 179,439 records, so v1.1's rules cover the real data.

### How mapping works
- A raw string is upper-cased, whitespace-normalised and split on `:`.
- A rule is a **segment prefix**. `AIR BAGS` matches `AIR BAGS` and everything under it;
  `ELECTRICAL SYSTEM:PROPULSION SYSTEM` matches only strings that begin with those two segments.
  Matching is by whole segments, never by characters.
- **The longest matching prefix wins.** That is how battery and propulsion components under
  `ELECTRICAL SYSTEM` map to "EV & hybrid propulsion" while the rest of `ELECTRICAL SYSTEM` stays
  "Electrical system".
- NHTSA names that contain a comma (`SERVICE BRAKES, HYDRAULIC`, `FUEL SYSTEM, GASOLINE`) are
  separate top-level segments, so each has its own rule.
- No match: `map_component` returns "Other" and `map_component_strict` returns `None`; the
  ingestion report lists the string with the number of records that carry it. A rule that targets
  "Other" explicitly (`EQUIPMENT`, `TRAILER HITCHES`, `UNKNOWN OR OTHER`) counts as mapped, so it is
  not reported.
- A blank string is unmapped (`None`). The caller decides whether a missing component is reported.

### Taxonomy values (19 plus "Other")
Airbags · Seat belts & seats · Child seats · Brakes · Steering · Suspension · Tires & wheels ·
Engine & cooling · Fuel system · Powertrain & transmission · Electrical system ·
EV & hybrid propulsion · Driver assistance & stability · Back-over prevention ·
Speed control & accelerator · Visibility · Exterior lighting · Structure & body · Latches & locks ·
**Other**

Judgement calls worth knowing about:
- `OCCUPANT CLASSIFICATION SYSTEM` (airbag suppression sensing) maps to Airbags.
- `ELECTRONIC STABILITY CONTROL` and `TRACTION CONTROL SYSTEM` map to "Driver assistance &
  stability" together with forward-collision avoidance and lane departure.
- `COMMUNICATIONS` maps to "Electrical system".
- Back-over prevention (rear cameras) has its own value because the US rear-visibility rule makes
  it a frequent, distinct topic.
- No dedicated climate-control value: no such component string occurs in the real files compared so
  far. If one shows up in the unmapped list of the first full load, a value can be added then.
- A mapping change only changes `record_components.component`. The record text and `content_hash` are
  built from the raw component strings, never from the taxonomy value, so nothing is re-embedded.

## Make deny-list

### How it was built
The decision (D-08) is to load every passenger-car and light-truck make and exclude RV, trailer,
heavy-truck and motorcycle makers. The list was built in three steps:
1. The make table in `docs/data-measurement.md` (the top makes by volume) identified the large
   non-car makes that must go: Forest River, Grand Design, Winnebago, Thor Motor Coach, Keystone,
   Freightliner, Harley-Davidson and Can-Am.
2. The remaining entries come from knowledge of NHTSA make names in these categories: RV and
   motorhome builders, trailer builders, heavy and medium-duty truck makers, bus and fire-apparatus
   makers, motorcycle / ATV / side-by-side / golf-cart makers, and construction and farm equipment.
3. The list was checked against the passenger-car makes named in the tests so that none of them is
   denied. A regression test (`test_FR_ING_04_passenger_makes_not_denied`) protects this.

### v1.1: comparison with the real files (2026-12-02)
The v1 list was compared with the 567 distinct makes of model years 2019-2025 in the 2025-2026
complaint file and the recall file. v1 kept 4,370 of the 6,491 recall campaigns, and most kept makes
below the top 30 were not cars. v1.1 adds 366 makes (206 to 572) in these groups: RV, camper and travel
trailer brands; trailer and trailer-body builders; buses, ambulances, fire apparatus, step vans and
truck-body builders; construction, utility and sweeper equipment; motorcycles, scooters, golf carts
and three-wheel or low-speed vehicles. Only makes that appear in the real files were added. After
v1.1, **2,921 recall campaigns and 85,121 complaints** of those two files are in the default scope
(93 distinct canonical makes; the top 40 by records are real car makes).

The recall volume is the number to know: the "about 6,500 recalls" of D-08 counts **all** makes.
Without RV, bus, trailer, fire-apparatus and equipment makers the default scope holds less than half
of that.

Kept on purpose (borderline, D-08 favours keeping): van and pickup conversion companies such as
`BRAUN` / `BRAUNABILITY` (wheelchair vans), `QUALITY VAN`, `DRIVERGE`, `FOX FACTORY` and
`TUSCANY MOTOR CO`; delivery and step-van makers (`WORKHORSE`, `WORKHORSE MOTOR WORKS`); `RIVIAN`
(includes its commercial delivery van); `LORDSTOWN`; and every exotic or electric car maker.

Still kept and unverified (one to five vehicle rows each, listed so they can be judged): `EVELAND`,
`ICON EV`, `FIELD VAN`, `SOLAR MOTORS`, `YONGFU`, `DENZEL`, `HELIO`, `REMOTE VANS`,
`NEW ENGLAND WHEELS`, `OUTBACK CUSTOM`, `FR CONVERSIONS`, `TOR`, `MVT-900A`, `FRONTRUNNER`,
`BONTRAGER OUTDOORS`, `BATTISTI CUSTOMS`, `WAYFARER`.

The ingestion report lists the distinct makes that were **kept**, so a non-car make that slipped
through can be added to the list. The older complaint files were not available for this comparison,
so they may bring makes the list has not seen.

### Rules
- One canonical NHTSA make name per line, upper case. Matching is **exact** after whitespace and
  case normalisation, never substring. That is why `MITSUBISHI FUSO` (heavy trucks) is denied while
  `MITSUBISHI` (cars) is not, and `VOLVO TRUCKS` is denied while `VOLVO` is not.
- Spelling variants that NHTSA uses for the same maker are listed separately
  (`HARLEY-DAVIDSON` / `HARLEY DAVIDSON`, `KEYSTONE` / `KEYSTONE RV` / `KEYSTONE RV COMPANY`).
- The deny-list **always** applies, also when the scope names makes explicitly: the product covers
  passenger cars and light trucks only.
- Matching uses the make after the alias table is applied, and an alias can never move a denied make
  into the scope (a test checks that no alias target is denied).

### Decisions on borderline makes
- `INTERNATIONAL` (and `NAVISTAR`): denied. In 2019-2025 this is the International / Navistar
  truck and bus line. The old Scout and Travelall utility vehicles are far outside the year range.
- `ISUZU`: denied. Isuzu sold passenger vehicles and light trucks in the US only until 2008-2016;
  for model years 2019-2025 its US products are commercial (N-series and F-series trucks).
- `SUZUKI`: denied. Suzuki cars left the US market after 2013, so nothing in 2019-2025 scope is
  lost; the 2019-2025 records under this make are motorcycles and ATVs.
- `MITSUBISHI FUSO`, `FUSO`, `HINO`, `UD TRUCKS`, `NISSAN DIESEL`: denied (medium and heavy trucks).
- `WORKHORSE` (step vans, class 2b-3) and similar delivery-van makers are **not** denied. They are
  borderline commercial vehicles, and D-08 favours keeping them; revisit if they add noise.
- `BYD`: denied (buses and heavy electric trucks in the US; no BYD cars are sold there).
- `POLARIS`: denied. Its on-road product, the Slingshot, is a three-wheel motorcycle by law.
- Small electric-vehicle and conversion makers that are **denied** because their products are commercial
  vans or trucks, three-wheelers or off-road conversions. These are the closest calls; remove one from
  `make_deny_list.txt` (and bump the list version) if it should be in scope:
  - `BRIGHTDROP`: GM's electric delivery vans (`EV600`, `ZEVO 400` / `ZEVO 600`, class 2b-3).
  - `LIGHTNING EMOTORS`: electric conversions of commercial chassis (`FE4`, class 4 shuttle buses).
  - `ROUSH CLEANTECH`: propane conversions of Ford `E-350` / `E-450` cutaway vans.
  - `BOLLINGER MOTORS`: the only 2019-2025 record is the `B4`, a class 4 work truck.
  - `ELECTRAMECCANICA`: the `SOLO` is a single-seat three-wheeler.
  - `AEV`: ambulance builder (`TRAUMAHAWK`, Freightliner M2 and Type 1 F-Series ambulances).

### Known limitations
A make deny-list cannot split a maker that sells both cars and motorcycles or powersports under
the same make name. Notably `HONDA` (ATVs and motorcycles) and `BMW` (motorcycles) stay in scope,
so a few motorcycle records can remain.

**Known leak: medium-duty trucks under car makes.** The same applies to makes that also build
medium-duty trucks. These stay in scope because their make is a car make: Ford `F-650` / `F-750`,
Chevrolet `Low Cab Forward` (3500 to 6500), and Ram `4500` / `5500` chassis cabs. They are a small
share of the records, but they are not light trucks. A model-level exclusion would remove them; it is
not implemented.

**Caveat on the evidence:** the make comparison above covers only the 2025-2026 complaint file and the
recall file (see "Where the strings come from"). The 2015-2019 and 2020-2024 complaint files were not
part of it, so they may hold makes and models the list has not seen.

Listing the kept makes in the ingestion report (see above) keeps all of this visible; a model-level
exclusion is a possible follow-up if the volume turns out to matter.

## Make aliases and display spellings

`make_aliases_v1.json` has two parts:
- `aliases`: a spelling variant -> the canonical make. "FORD" and "Ford" are already one make after
  upper-casing (FR-ING-03 criterion 1); the table handles real spelling variants.
  `MERCEDES BENZ` (4 vehicle rows) and `MERCEDES` (1) -> `MERCEDES-BENZ` were **observed** in the real
  files. Six more (`LANDROVER`, `ROLLS ROYCE`, `ALFA-ROMEO`, `ASTON-MARTIN`, `VW`, `CHEVY`) are evident
  spelling or abbreviation variants that did not occur in the files compared; every entry has a
  `basis` text that says which kind it is. Only the make column is folded, never the model.
- `display`: makes whose display spelling plain title case gets wrong (`BMW`, `GMC`, `RAM`, `MINI`,
  `MG`, `AM General`, `McLaren`, `VinFast`, `DeLorean`). `BYD` and `KTM` are not listed: both makes are
  on the deny-list, so a display override would never be used. A display value must be the
  canonical make in another letter case; the loader checks this.
- Rules: aliases are canonical upper case, unique, never equal to their target and never chained.

## Display rules (models and makes)

Display values are for people and feed `body_text`; filters and the content hash use the canonical
values. The rules live in `normalise.py` and are versioned by `DISPLAY_RULES_VERSION` (currently `d1`).
The version is part of the content-hash tag (`recall-v1.d1`, `complaint-v1.d1`), so changing a display
rule is a deliberate re-embed: edit the rule, bump the version and update the pinned tag test together.

`d1` was checked against every distinct make and model of model years 2019-2025 in all four NHTSA files
(both older complaint files included). It fixes `Santa Fe`, `Plug-In Hybrid`, `T-Roc`, `Town Car`,
`Crown Vic`, `Low Cab Forward`, `e-tron`, `xDrive40i` / `sDrive30i`, `iPerformance` and `eSprinter`, and keeps
`FCA US LLC` upper case. Model names that contain stray punctuation or garbage in the source (for example
`GX!`) are shown as NHTSA wrote them.
