# Variation in Antimicrobial Consumption in Critically Ill Adults

## Project Overview

Antibiotics are potentially life-saving medications, but their inappropriate use is leading to alarming emergence of resistant organisms and deaths from antibiotic resistance. Although administration of antibiotics in the ICU is pivotal in the management of severe infections and sepsis, antibiotic guidelines differ between ICUs across institutions depending on patient factors, resistance patterns, accessibility, and clinical practice patterns.

This multi-site project aims to characterize the heterogeneity in antibiotic consumption across a diverse set of US medical healthcare centers using the CLIF (Critical Care Learning from Intensive Care and Feeding) consortium data.

### Aim

To evaluate the between-hospital variation in prescription of antibiotics in critically ill adults.

### Data Sources

**Database**: CLIF

**CLIF Sites**: No restriction

**Study Period**: 2018-2024

## Setup

### 1. Install UV Package Manager

**Mac/Linux**:

``` bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows**:

``` powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Install Dependencies

``` bash
uv sync
```

### 3. Run the Pipeline

#### Step 0: Stitch Encounters

Run this preprocessing step **before the cohort notebook**. It uses clifpy to stitch every source hospitalization into encounter blocks separated by more than 6 hours, then saves consolidated hospitalization/ADT inputs and the original-ID mapping under `PHI_DATA/`. Source CLIF files are not modified.

``` bash
uv run python code/00_stitch_encounters.py
```

The optional `stitch_time_interval_hours` setting in `clif_config.json` defaults to 6. Every clinical-table load in later steps uses original source IDs for filtering and then remaps records to the stitched encounter ID.

The pipeline currently analyzes CLIF 2.1-formatted source tables. Keep
`clif_version` set to `"2.1"` when using CLIFpy 3.x; change it to `"3.0"` only
after migrating the source data and reviewing the schema/value changes.

#### Step 1: Generate ICU Cohort

This step applies the existing cohort criteria to stitched encounters and creates consort outputs, clinical features, SOFA scores, and the admission-to-discharge DASC calendar-day input with ordered daily ADT locations.

``` bash
uv run marimo edit code/01_cohort.py
```

#### Step 2: Calculate DOT and Antibiotic Metrics

This step applies renal carry-forward and regimen suppression, calculates all DOT, DASC, and AFD metrics, generates visualizations, and creates Table 1.

``` bash
uv run marimo edit code/02_DOT.py
```

### 4. Run the Encounter and DASC Regression Tests

The tests cover six-hour stitching, source-ID remapping, daily ADT interval ordering and midnight boundaries, more than five same-day locations, any-position patient-day filtering, actual MAR actions, renal carry-forward expiration/reset, sustained-switch suppression, repeated CVVHD runs, and the local P1-P4 worked examples.

``` bash
python -m unittest discover -s code -p 'test_*pipeline.py' -v
```

### 5. Configure Site

Rename `clif_config_template.json` to `clif_config.json` and update it with your site-specific configuration:

``` json
{
    "site": "your_site_name",
    "data_directory": "/path/to/your/clif/data",
    "filetype": "parquet",
    "timezone": "US/Central",
    "clif_version": "2.1",
    "stitch_time_interval_hours": 6
}
```

### 6. Prepare the DASC Reference File

`code/carry_forward_dosing.csv` is the controlling antibiotic reference. It defines all 76 included antibiotics, ASC scores, renal-band thresholds, and carry-forward days by CrCl/RRT status. Medication filters and output columns are derived from this file. `code/antibiotic_spectrum_scoring.csv` is retained as a legacy scalar-score reference only; it is not used to select antibiotics or construct DASC.

## Required CLIF Tables

| Table | Columns | Categories/Filters |
|------------------|---------------------------------------------------------------------------------------------|----------------------------------------------------------------|
| **adt** | hospitalization_id, location_category, location_type, in_dttm, out_dttm | Used for encounter stitching, ICU eligibility, and all daily location overlaps |
| **hospitalization** | patient_id, hospitalization_id, age_at_admission, admission_dttm, discharge_dttm, discharge_category | \- |
| **patient** | patient_id, sex_category, ethnicity_category, race_category, language_category, death_dttm | \- |
| **vitals** | hospitalization_id, recorded_dttm, vital_category, vital_value | temp_c, map, spo2, weight_kg |
| **labs** | hospitalization_id, lab_result_dttm, lab_category, lab_value, lab_value_numeric | wbc, creatinine, platelet_count, po2_arterial, bilirubin_total |
| **patient_assessments** | hospitalization_id, recorded_dttm, assessment_category, numerical_value | gcs_total |
| **medication_admin_continuous** | All columns (including med_dose, med_dose_unit) | norepinephrine, epinephrine, phenylephrine, angiotensin, vasopressin, dopamine, dobutamine, milrinone, isoproterenol |
| **medication_admin_intermittent** | hospitalization_id, admin_dttm, med_category, med_route_category, med_dose, med_dose_unit, mar_action_category | The 76 antibiotics in `carry_forward_dosing.csv`; DASC uses `given`/`bolus` administrations with non-null doses |
| **respiratory_support** | hospitalization_id, recorded_dttm, device_category, fio2_set | All device categories (NIPPV, High Flow NC, etc.) |
| **crrt_therapy** | hospitalization_id, recorded_dttm, crrt_mode_category, blood_flow_rate | Daily CVVHD, AVVH, CVVH, and SCUF metadata for renal carry-forward selection |

## Study Population

### Inclusion Criteria

-   Adults (≥18 years old)
-   First (index) ICU admission within the stitched encounter (`location_category == 'icu'`), across all ICU types
-   Hospital admission and ICU discharge within 2018-2024
-   Admission to ICU through the ED
-   Academic or community hospital (excluding LTACH)

### Exclusion Criteria

-   Prior hospitalization within 48 hours
-   Neutrophils <500 at any recorded timepoint (missing neutrophils do not trigger exclusion)
-   Hospital length of stay <96 hours
-   Death within 6 hours of ICU arrival
-   Negative first-ICU length-of-stay timestamps (data-quality exclusion, included in consort tracking)

## Clinical Features Computed

All features are filtered to the ICU stay window (`start_dttm` to `end_dttm`):

### Vital Signs

-   `highest_temperature` (°C) - Maximum temperature during ICU stay
-   `lowest_temperature` (°C) - Minimum temperature during ICU stay
-   `lowest_map` (mmHg) - Minimum mean arterial pressure during ICU stay

### Laboratory Values

-   `highest_wbc` (10³/μL) - Maximum white blood cell count during ICU stay
-   `highest_creatinine` (mg/dL) - Maximum creatinine during ICU stay

### Respiratory Support

-   `NIPPV_ever` (binary) - Non-invasive positive pressure ventilation usage
-   `HFNO_ever` (binary) - High-flow nasal cannula usage

### Medications

-   `vasopressor_ever` (binary) - Any vasopressor usage during ICU stay
-   `no_of_vasopressor` (count) - Number of unique vasopressor categories used

### Severity Scores

-   SOFA scores - Computed using clifpy ClifOrchestrator
    -   Includes respiratory, cardiovascular, hepatic, coagulation, renal, and neurological components

### Outcomes

-   `hospital_los_days` - Hospital length of stay (days)
-   `icu_los_days` - ICU length of stay (days)
-   `inpatient_mortality` (binary) - Death during hospitalization
-   `icu_mortality` (binary) - Death during ICU stay

## Methodology

### Observation period and calendar days

For every stitched encounter in the analytic cohort, the analysis runs from its earliest source `admission_dttm` through its latest source `discharge_dttm`. The saved canonical `hospitalization_id` identifies this stitched encounter; `encounter_mapping.parquet` retains every original source ID.

- **Day 1** is the hospital admission calendar date.
- `hospital_day = calendar_date - admission_calendar_date + 1`.
- Every calendar date through discharge is included, even when no antibiotic is administered.
- Events on the first and last dates must still fall within the exact admission/discharge timestamps.
- Pre-ICU, ICU, and post-ICU ward days are included. The first ICU stay defines cohort eligibility, not the DASC censoring endpoint.
- There are no rolling 24-hour windows and no `admission_dttm + 24 hours` day boundaries.

Example: admission on January 1 at 23:40 and discharge on January 3 at 08:10 creates hospital days 1, 2, and 3. January 1 excludes pre-admission events; January 3 excludes post-discharge events.

### Daily input dataset

`01_cohort.py` creates `PHI_DATA/dasc_calendar_day_input.parquet` with one row per hospitalization/calendar date and all metadata required by the DASC algorithm:

- Admission, discharge, and first-ICU timestamps
- Calendar date and hospital day
- `n_locations` and ordered `location_1`, `location_2`, … columns containing every ADT `location_category` that overlaps the date; there is no fixed maximum
- Age, sex, and median in-hospital dosing weight
- Observed daily maximum creatinine and within-stay last-observation-carried-forward creatinine
- Cockcroft-Gault CrCl
- Daily CVVHD, AVVH, CVVH, SCUF, and final-CVVHD indicators
- Exactly 76 antibiotic columns from `carry_forward_dosing.csv`

ADT stays use half-open `[in_dttm, out_dttm)` intervals, clipped to exact admission/discharge timestamps. A stay ending at midnight does not appear on the new date. All overlapping stays are ordered by `in_dttm` with deterministic tie-breaking, including repeated categories. Days without valid ADT coverage have `n_locations = 0` and null ordered location columns.

Antibiotic values are 0/1 actual-administration flags. Only `given` and `bolus` MAR actions with non-null doses count. `not_given` and `other` do not count. Multiple doses of one agent on a date collapse to one flag, and IV/PO routes are collapsed.

Creatinine is not backfilled from future results. CrCl is calculated as:

```text
CrCl = ((140 - age) × median_weight_kg) / (72 × creatinine_mg_dL)
       × 0.85 when female
```

### Actual Days of Therapy (DOT)

For each antibiotic, DOT is the number of calendar dates with at least one qualifying actual administration. Carry-forward does not increase DOT.

```text
Antibiotic DOT per 1000 PD = (antibiotic administration-days / total patient-days) × 1000
Overall DOT per 1000 PD = (all antibiotic administration-days / total patient-days) × 1000
```

One patient-day is one observed hospital calendar date in the daily input.

### ADT location patient-day filter

`02_DOT.py` provides an optional multi-select of ADT location categories. Empty selection means all days. Otherwise, a date is retained when any selected category occurs in any ordered `location_N` position; multiple selections use OR logic, and a matching date is never duplicated. The special `no_adt_coverage` option selects dates without valid ADT coverage.

Renal carry-forward and sustained-switch suppression run on the complete encounter before this filter is applied. Filtered DOT, DASC, AFD, plots, and Table 1 then use only the selected patient-days, so filtering does not interrupt regimen state or tomorrow lookahead. `RESULTS_UPLOAD_ME/analysis_filter.json` records the active selection and selected/total patient-day and encounter counts. The multi-site merger requires identical location selections across sites; legacy outputs without this metadata are treated as all patient-days.

### First-ICU-stay spectrum subset (ICU days 1-14)

`02_DOT.py` also exports a separate first-ICU-stay spectrum subset. ICU day 1 is the first ICU start calendar date. Consecutive calendar dates are retained only while `icu` appears in any ordered ADT location position; co-locations such as `procedural + icu` qualify. The sequence stops at the first date without ICU, the end of the first ICU stay, discharge, or day 14. A later ICU readmission does not restart it. The subset uses the already-computed full-encounter regimen so carry-forward and suppression history are preserved.

- `RESULTS_UPLOAD_ME/first_icu_stay_days_1_14/daily_asc_summary.csv` - Aggregate spectrum statistics by ICU day
- `RESULTS_UPLOAD_ME/first_icu_stay_days_1_14/asc_by_window_plot.png` - First-ICU-stay spectrum plot
- `RESULTS_UPLOAD_ME/first_icu_stay_days_1_14/analysis_filter.json` - Selection definition and day/encounter counts
- `PHI_DATA/first_icu_stay_days_1_14/daily_asc_patient_level.parquet` - Patient-level audit subset; do not share

### Renal carry-forward

At each administration, the algorithm selects the antibiotic's carry-forward duration using renal/RRT status on that administration date and the exact thresholds in `carry_forward_dosing.csv`.

- Continuing CVVHD uses the `CRRT (CVVHD)` rule.
- The final calendar date of each contiguous CVVHD run (no CVVHD on the next observed date) uses the antibiotic's lowest CrCl band, following the worked DASC examples.
- AVVH/IHD uses `Anephric/HD`.
- SCUF does not override the CrCl selection.
- Re-administration resets the carry-forward interval using the renal status on the new administration date.

For any antibiotic/calendar-day pair:

```text
CFD day = current calendar date - most recent administration date + 1
```

The antibiotic remains active while `CFD day <= selected carry-forward days`; the comparison is inclusive. Missing renal information, an unspecified CVVH mode, or an explicitly blank CFD reference cell receives a conservative administration-day-only CFD=1 fallback and is counted in QC—not silently converted into multi-day coverage.

### Sustained-switch suppression

The effective daily regimen initially contains actual administrations plus unexpired carry-forward agents. When a new nonexempt antibiotic appears and is also administered on the following observed calendar day, eligible prior nonexempt agents are suppressed for their remaining carry-forward window. The algorithm follows the local DASC decision tree:

- Prior agents administered tomorrow are retained.
- Always-include exempt agents are retained while their CFD window remains active.
- Re-administration clears suppression.
- Route changes are ignored.
- No post-discharge lookahead is used, so a new agent first appearing on the discharge date cannot receive tomorrow-confirmed sustained-switch status.

### Daily DASC and raw DASC

For each hospital calendar day:

```text
Daily DASC = sum of ASC scores in the effective regimen
Raw DASC   = sum of ASC scores actually administered that date
```

Cumulative DASC is the sum of daily DASC across the complete admission-to-discharge series. DASC per 1000 patient-days divides total DASC by all calendar patient-days and multiplies by 1000.

The detailed patient-level output retains actual and effective regimens, initiation/suppression events, carry-forward flags, broadness changes, and fallback counts. A same-score tie is labeled `Equivalent broadness`; separating `No change` from `Different coverage` requires the full 76-antibiotic × 16-organism matrix, which is not inferred from scalar ASC scores.

### Antibiotic-Free Days (AFD)

An antibiotic-free day has an empty **effective regimen** and daily DASC = 0. A date with no actual administration can therefore be non-free when an antibiotic remains active through carry-forward.

```text
AFD rate = effective-regimen antibiotic-free days / hospital calendar patient-days
```

### Daily and yearly summaries

Daily summaries use `hospital_day` beginning at 1; plots and Table 1 show days 1-10. Yearly daily-DASC summaries use the year of each calendar date. DASC-by-year summaries use the hospital admission year.

## Key Metric Definitions

| Metric | Definition |
|---|---|
| DOT | Actual `given`/`bolus` administration days for each antibiotic |
| Patient-day (PD) | One hospitalization-calendar-date row from admission through discharge |
| Daily DASC | Sum of ASC scores in the effective regimen after carry-forward and suppression |
| Raw DASC | Sum of ASC scores for antibiotics actually administered on a date |
| Cumulative DASC | Sum of daily DASC across a hospitalization |
| AFD | Calendar dates with an empty effective regimen and daily DASC = 0 |
| SOFA | Sequential Organ Failure Assessment score computed with CLIFpy |

## Output Files

### PHI_DATA/ (Patient-Level - DO NOT SHARE)

These files contain patient-level data and should **NOT** be shared outside your institution:

-   `cohort_icu_first_stay.parquet` - Complete unchanged cohort with all features and SOFA scores
-   `dasc_calendar_day_input.parquet` - Admission-to-discharge calendar days, renal/RRT metadata, and 76 actual-administration flags
-   `dasc_daily_input_qc.json` - Aggregate input-validation counts
-   `dasc_daily_regimens.parquet` - Full effective-regimen, carry-forward, suppression, and DASC audit table
-   `dot_hospital_level.parquet` - Actual DOT per antibiotic per hospitalization (wide format)
-   `daily_asc_patient_level.parquet` - Daily effective DASC and calendar-day regimen summary
-   `afd_patient_level.parquet` - Effective-regimen antibiotic-free days per hospitalization

### RESULTS_UPLOAD_ME/ (Safe to Share - Summary Statistics)

These files contain only aggregate summary statistics and are **safe to share** for multi-site comparison:

-   `dot_antibiotic_level.csv` - DOT per 1000 PD by antibiotic (cohort-level)
-   `dot_cohort_level.csv` - Overall DOT metrics (all antibiotics combined)
-   `daily_asc_summary.csv` - Mean/SD of effective daily DASC for hospital days 1-10
-   `dasc_overall.csv` - DASC per 1000 PD (all years combined)
-   `dasc_by_year.csv` - DASC per 1000 PD by year (2018-2024)
-   `asc_by_year_summary.csv` - Year-based daily DASC trends for time-series analysis
-   `afd_summary.csv` - Antibiotic-free days summary statistics
-   `table1_summary.json` - Complete Table 1 in JSON format (machine-readable)
-   `table1_summary.csv` - Complete Table 1 in CSV format (human-readable)
-   `asc_by_year_plot.png` - Visualization of daily DASC trends over years
-   `asc_by_window_plot.png` - Visualization of DASC by hospital calendar day (Days 1-10)

## Data Sharing Instructions

### After Successful Pipeline Completion

Once both scripts (`01_cohort.py` and `02_DOT.py`) have completed successfully and all output files are generated in `RESULTS_UPLOAD_ME/`, contact the RUSH coordinating site to obtain the BOX folder link for uploading your results.

**Contact**: [Vaishvik_Chaudhari\@rush.edu](Vaishvik_Chaudhari@rush.edu)

### What to Upload

**IMPORTANT**: Upload **ONLY** files from the `RESULTS_UPLOAD_ME/` folder. **DO NOT** upload files from `PHI_DATA/` folder as they contain patient-level data.

**Upload Checklist**: - \[ \] `dot_antibiotic_level.csv` - \[ \] `dot_cohort_level.csv` - \[ \] `daily_asc_summary.csv` - \[ \] `dasc_overall.csv` - \[ \] `dasc_by_year.csv` - \[ \] `asc_by_year_summary.csv` - \[ \] `afd_summary.csv` - \[ \] `table1_summary.json` - \[ \] `table1_summary.csv` - \[ \] `asc_by_year_plot.png` - \[ \] `asc_by_window_plot.png`
