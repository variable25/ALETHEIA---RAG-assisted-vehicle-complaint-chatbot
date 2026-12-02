# Reference data: provenance

Two small, versioned files drive normalisation and scope in the ingestion pipeline. They are
reviewed like code: any change is a pull request, and the version label is bumped when the meaning
changes.

| File | Purpose | SRS / decision | Version |
|---|---|---|---|
| `component_taxonomy_v1.json` | Maps NHTSA component strings to at most 20 taxonomy values plus "Other" | FR-ING-03 | `v1` (2026-12-01) |
| `make_deny_list.txt` | Makes excluded from the load scope | FR-ING-04, D-08 | `v1` (2026-12-01) |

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

**v1 status:** the rule list was written from knowledge of NHTSA's component naming. It has not yet
been checked against the real files. It will be validated at DATA-04: the ingestion report lists
every raw component string that no rule matched (`ingestion_runs.unmapped_components`), and each
such string should then either get a rule or be accepted as "Other". Expect a v1.1 / v2 after the
first full load.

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
  ingestion report lists the string. A rule that targets "Other" explicitly (`EQUIPMENT`,
  `TRAILER HITCHES`, `UNKNOWN OR OTHER`) counts as mapped, so it is not reported.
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
- No dedicated climate-control value: NHTSA has no top-level component for it that was confirmed,
  so such strings surface as unmapped at DATA-04 and a value can be added then.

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

Like the taxonomy, the list has not yet been compared with the full set of makes in the real files.
At DATA-04 the ingestion report should also list the distinct makes that were **kept**, so a
non-car make that slipped through can be added to the list.

### Rules
- One canonical NHTSA make name per line, upper case. Matching is **exact** after whitespace and
  case normalisation, never substring. That is why `MITSUBISHI FUSO` (heavy trucks) is denied while
  `MITSUBISHI` (cars) is not, and `VOLVO TRUCKS` is denied while `VOLVO` is not.
- Spelling variants that NHTSA uses for the same maker are listed separately
  (`HARLEY-DAVIDSON` / `HARLEY DAVIDSON`, `KEYSTONE` / `KEYSTONE RV` / `KEYSTONE RV COMPANY`).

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

### Known limitation
A make deny-list cannot split a maker that sells both cars and motorcycles or powersports under
the same make name. Notably `HONDA` (ATVs and motorcycles) and `BMW` (motorcycles) stay in scope,
so a few motorcycle records can remain. Listing the kept makes in the ingestion report (see above) keeps this visible; a model-level
exclusion is a possible follow-up if the volume turns out to matter.
