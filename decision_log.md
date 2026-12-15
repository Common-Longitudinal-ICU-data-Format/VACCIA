# VACCIA Project Decision Log

This log records decisions made in the project conversation and carried into the
stitched RUSH analysis. It is organized by topic rather than message order.
“Implemented” means the decision is represented in the current pipeline code;
production counts refer to the saved RUSH outputs described in
[`generated.md`](generated.md).

## 1. Analysis unit and encounter stitching

### D-01 — Stitch encounters before applying cohort criteria

- **Decision:** Run encounter stitching on the complete source hospitalization
  and ADT inputs before `01_cohort.py` applies eligibility or exclusions.
- **Rationale:** Eligibility must be determined on the full stitched clinical
  encounter, rather than on source hospitalizations split by a short transfer.
- **Implementation:** `code/00_stitch_encounters.py` is the required Step 0.
  The configured interval defaults to six hours.
- **Status:** Implemented. The RUSH saved QC reports 260,027 source
  hospitalizations grouped into 257,331 encounter blocks.

### D-02 — Use canonical stitched IDs and retain original-ID lineage

- **Decision:** The canonical `hospitalization_id` identifies a stitched
  encounter block. Keep every source hospitalization ID in
  `encounter_mapping.parquet` and preserve source lineage on consolidated
  hospitalization rows.
- **Rationale:** Downstream cohort and daily output must have one stable key per
  encounter while retaining the ability to query and trace source clinical
  rows.
- **Implementation:** Canonical IDs use a site-tagged encounter-block form
  (for example, `RUSH_EB########`). Mapping records connect the canonical ID to
  original IDs. Source tables are filtered with original IDs and remapped to
  canonical IDs immediately after loading.
- **Status:** Implemented.

### D-03 — Consolidate each stitched hospitalization coherently

- **Decision:** The stitched encounter window begins at the earliest source
  admission and ends at the latest source discharge. Select coherent
  chronological boundary rows; do not use column-wise `groupby.first()` to
  combine partially populated source rows.
- **Rationale:** Column-wise null-skipping can produce a synthetic row whose
  fields came from unrelated source hospitalizations.
- **Implementation:** The first chronological source hospitalization provides
  the retained row for non-boundary fields; admission/discharge timestamps use
  earliest/latest values, discharge fields come from the last discharge row,
  and explicit source count/ID lineage is retained.
- **Status:** Implemented.

### D-04 — Preserve source tables and treat mapping failures explicitly

- **Decision:** Source CLIF files are read-only. Preserve numeric IDs without
  float rounding, and normalize CLIFpy stringified integer IDs such as
  `"123456789012.0"` without converting through binary floats. Fail on null or
  unmapped clinical IDs where strict mapping is required. ADT rows whose source
  hospitalization has no hospitalization row remain excluded, consistent with
  the prior inner-join behavior, but are counted in QC.
- **Rationale:** Avoid accidental source edits, ID corruption for large
  integers, and silent loss of clinical data.
- **Implementation:** `encounter_pipeline.py` provides shared numeric-safe
  canonicalization and remapping. The RUSH stitch QC reports 52 ADT-only rows
  without a hospitalization mapping and 397 stitched blocks missing a
  discharge timestamp.
- **Status:** Implemented.

### D-05 — Share mapped CRRT across features and DASC

- **Decision:** Load CRRT once using numeric-safe ID handling, remap it to
  stitched encounters, and reuse the mapped data for ICU/AKI features and DASC.
- **Rationale:** In the RUSH source, CRRT hospitalization IDs are numeric
  identifiers but CLIFpy can expose them as strings with a trailing `.0`; these
  must be normalized to the same exact source-ID form as the encounter mapping
  before remapping.
- **Status:** Implemented.

## 2. Cohort and CONSORT

### D-06 — Keep existing cohort criteria and CONSORT workflow

- **Decision:** Stitching changes the encounter unit, not the cohort eligibility
  or exclusion definitions. Preserve the existing adult, study-year, hospital
  type, first-ICU, ED-to-ICU, 48-hour readmission, immunocompromise, short
  hospital LOS, early death, and negative ICU LOS rules and their CONSORT
  tracking.
- **Eligibility retained:** Adults (≥18), first ICU admission across ICU types,
  hospital admission and ICU discharge in 2018–2024, ED-to-ICU pathway, and
  academic/community hospitals (not LTACH).
- **Exclusions retained:** Prior hospitalization within 48 hours;
  neutrophils <500 (missing neutrophils alone do not exclude); hospital LOS
  <96 hours; death within six hours of ICU arrival; and negative first-ICU LOS
  timestamps as a data-quality exclusion.
- **Rationale:** The new preprocessing step should not silently redefine the
  analytic cohort.
- **Status:** Implemented. The saved RUSH analytic cohort contains 15,231
  stitched encounters.

### D-07 — CONSORT starts from post-stitch encounter blocks

- **Decision:** The initial CONSORT denominator is the count of stitched
  encounter blocks, not the count of source hospitalizations.
- **Saved counts:** The CONSORT initial count is 257,331; Step 0 QC separately
  reports 260,027 source hospitalizations.
- **Presentation note:** The current first flowchart box says “Total
  hospitalizations”; it represents the post-stitch denominator but does not
  explicitly show the source-to-stitched count transition. This was identified
  when the user asked whether stitching was shown; no flowchart redesign was
  implemented or approved in the conversation.
- **Status:** Count semantics implemented; explicit pre/post-stitch flowchart
  display remains an optional future documentation improvement.

## 3. Observation window, calendar days, and locations

### D-08 — Use admission-through-discharge calendar dates for the main DASC
analysis

- **Decision:** Create one row per stitched encounter and calendar date from
  earliest admission date through latest discharge date, including dates with
  no antibiotics. Hospital day 1 is the admission calendar date. There are no
  rolling 24-hour windows.
- **Rationale:** This is the validated admission-to-discharge DOT/DASC
  methodology; ICU eligibility does not censor the main DASC timeline.
- **Boundary rule:** Include events only when their exact timestamps are within
  the admission/discharge timestamps, even on partial first/last dates.
- **Status:** Implemented.

### D-09 — Keep every overlapping ADT category in chronological order

- **Decision:** Retain all overlapping daily `location_category` values as
  `location_1`, `location_2`, …, with no fixed five-location cap. Retain
  overlaps and repeated categories, ordering by ADT in-time with deterministic
  tie-breaking.
- **ADT interval rule:** Treat each ADT stay as a half-open interval
  `[in_dttm, out_dttm)`, clipped to encounter admission/discharge. A stay ending
  at midnight does not cover the following date. Exclude missing endpoints and
  nonpositive intervals.
- **No-coverage rule:** A date with no valid ADT coverage has `n_locations = 0`
  and null ordered locations. It can be selected using the special
  `no_adt_coverage` filter.
- **Status:** Implemented. The RUSH production input reaches eight location
  positions; 48,395 days have multiple locations and 1,288 have no valid ADT
  coverage.

### D-10 — Apply location filters after full-encounter regimen processing

- **Decision:** Match selected categories in **any** ordered location position.
  Multiple selections use OR logic; a patient-day is never duplicated.
  An empty selection means all patient-days.
- **Order of operations:** Run renal carry-forward and sustained-switch
  suppression on the complete encounter first; apply the location selection
  afterward. This preserves regimen history and next-day lookahead.
- **Status:** Implemented. The saved all-location analysis has
  `selected_locations: []`. An ICU smoke check selected 95,609 days, with
  70,717 DOT and 495,421 DASC.

### D-11 — Define the first-ICU-stay spectrum subset as consecutive ICU dates

- **Decision:** In the separate ICU spectrum subset, ICU day 1 is the calendar
  date of `first_icu_start_dttm`. A date qualifies when `icu` appears in any
  ordered location column; same-day additional locations such as
  `procedural + icu` are allowed.
- **Gap rule:** ICU days must be consecutive calendar dates. Stop before the
  first date on which ICU is absent (for example, transfer to ward); do not
  skip non-ICU dates and resume counting later.
- **Stay rule:** Use the strict first ICU stay only. Stop at its end date,
  hospital discharge, the first non-ICU date, or ICU day 14, whichever comes
  first. A later ICU readmission does not restart the count.
- **DASC processing rule:** Select from the full-encounter effective regimen
  after carry-forward/suppression processing, so pre-ICU regimen history is
  preserved.
- **Status:** Implemented in `build_first_icu_stay_days()` and exported by
  `02_DOT.py`. The saved RUSH subset has 63,198 ICU patient-days across 15,231
  encounters.

## 4. Antibiotics, DOT, DASC, renal handling, and AFD

### D-12 — The controlling antibiotic set is all 76 reference agents

- **Decision:** Use all 76 antibiotics in
  `code/carry_forward_dosing.csv`. Derive antibiotic columns,
  spectrum scores, and carry-forward rules from that reference; do not use the
  older two-column spectrum file to choose medications.
- **Status:** Implemented.

### D-13 — Actual DOT requires a qualifying administration

- **Decision:** Count one DOT for an antibiotic on a calendar date when at
  least one `given` or `bolus` medication record has a non-null dose. Multiple
  qualifying administrations of the same antibiotic on a date still count as
  one DOT. `not_given` and other MAR actions do not count.
- **Status:** Implemented. The RUSH saved total is 113,458 antibiotic
  administration-days.

### D-14 — Apply explicit renal/RRT carry-forward rules

- **Decision:** Use daily maximum creatinine, forward-fill only within the
  encounter (never backfill from future labs), median valid in-hospital weight,
  and Cockcroft–Gault creatinine clearance. Use the renal/RRT category on the
  administration date to look up carry-forward duration.
- **RRT details:** Preserve all observed modes. Continuing CVVHD uses its
  dedicated rule; each CVVHD run-final date is determined by absence of CVVHD
  on the next calendar date and uses the specified low-CrCl rule. AVVH/IHD use
  the `Anephric/HD` reference. SCUF does not override CrCl selection.
- **Missing reference/renal state:** Use an explicit conservative CFD=1
  administration-day fallback and count it in QC; do not silently invent
  multi-day coverage.
- **Status:** Implemented and covered by synthetic regression tests.

### D-15 — Apply the specified sustained-switch suppression behavior

- **Decision:** Effective daily regimen begins with actual administrations
  plus unexpired carry-forward agents. A qualifying new nonexempt agent must
  appear on the following observed calendar day before eligible prior agents
  are suppressed for their remaining CFD period.
- **Preserved exceptions:** Prior agents administered tomorrow and always-
  include exempt drugs are retained; readministration clears suppression; route
  changes are ignored; no post-discharge tomorrow confirmation is used.
- **Status:** Implemented; local P1–P4 examples and regression tests pass.

### D-16 — Keep equal-score transitions at “Equivalent broadness”

- **Decision:** Do not infer that equal scalar ASC scores mean identical
  antimicrobial coverage. Equal-score transitions remain
  `Equivalent broadness`.
- **Unresolved dependency:** Separating these into `No change` versus
  `Different coverage` requires the full 76-antibiotic × 16-organism activity
  matrix, which was not available in this work.

### D-17 — Define AFD from the effective regimen

- **Decision:** An antibiotic-free day is a date with an empty effective
  regimen and daily DASC equal to zero. A day with no actual dose may still not
  be free if an antibiotic remains active under carry-forward.
- **Status:** Implemented. Saved RUSH output reports 111,380 effective AFDs and
  a mean encounter AFD rate of approximately 61.11%.

## 5. Exports, privacy, and validation

### D-18 — Keep patient-level artifacts separate from shareable summaries

- **Decision:** Write source-lineage, cohort, daily input, patient-level DOT,
  regimen, AFD, and C. difficile treatment data under `PHI_DATA/`; write
  aggregate CSV/JSON summaries and figures under `RESULTS_UPLOAD_ME/`.
- **Privacy note:** `PHI_DATA/` must not be shared outside the institution.
  `RESULTS_UPLOAD_ME/` is intended for aggregate sharing, subject to the
  institution’s normal disclosure review. Clifpy runtime logs are operational
  diagnostics and should not be treated as shareable outputs.
- **Status:** Implemented.

### D-19 — Keep the all-location analysis as the saved default

- **Decision:** The default analysis uses all patient-days. The first-ICU-stay
  days 1–14 subset is an additional view, not a replacement for the full
  admission-to-discharge outputs.
- **Status:** Implemented. Separate ICU subset files live in their own
  subfolders.

### D-20 — Validation expectations

- The full regression suite covers encounter stitching, strict source-ID
  remapping, daily calendar/ADT boundaries, dynamic location positions,
  location filtering, actual MAR action criteria, renal carry-forward, RRT
  run-final logic, regimen suppression, and worked DASC examples.
- The latest path/ID regression run passed 25 tests and marimo notebook
  export/graph validation. Saved RUSH output reconciliation covered cohort and
  CONSORT counts, 187,325 daily rows, 113,458 DOT, 787,188 DASC, 111,380 AFD,
  and the 63,198-row first-ICU subset.
- The source RUSH CLIF directory is read-only; no source tables are written by
  these steps.

### D-21 — Normalize diagnosis-code format before comorbidity scoring

- **Decision:** Uppercase and trim `diagnosis_code_format` after source-ID
  remapping and before calling clifpy's Elixhauser/CCI functions.
- **Rationale:** The RUSH table returns the ICD-10-CM format label in lowercase
  (`icd10cm`), while the installed clifpy scoring utilities match `ICD10CM`
  case-sensitively. Without normalization they return no comorbidity rows.
- **Status:** Implemented in `code/02_DOT.py`; a read-only validation calculated
  both scores for 15,145 diagnosis-covered encounters.
