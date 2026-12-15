import marimo

__generated_with = "0.16.5"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    # Calendar-Day DOT and DASC Analysis

    This notebook uses the validated `01_cohort.py` daily input covering stitched
    encounter admission through discharge. Hospital day 1 is the admission calendar
    date; there are no rolling 24-hour ICU windows. Ordered daily ADT location
    categories can optionally filter patient-days after full-sequence DASC processing.

    ## Measures
    - **DOT:** calendar dates with actual `given`/`bolus` administrations.
    - **Daily DASC:** summed ASC scores after renal carry-forward and sustained-switch suppression.
    - **Patient-days:** observed hospital calendar dates.
    - **AFD:** calendar dates with an empty effective regimen.
    - **Raw DASC:** actual-administration-only spectrum score, retained for audit.

    The 76 antibiotic columns and all renal/RRT carry-forward decisions are driven
    by `code/carry_forward_dosing.csv`.
    """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""## Setup and Configuration""")
    return


@app.cell
def _():
    import pandas as pd
    import numpy as np
    import sys
    from pathlib import Path
    if str(Path.cwd()) not in sys.path:
        sys.path.insert(0, str(Path.cwd()))
    from clifpy import HospitalDiagnosis, MedicationAdminIntermittent, calculate_cci
    from clifpy.utils.comorbidity import calculate_elix
    from encounter_pipeline import (
        load_encounter_mapping,
        remap_to_encounters,
        source_ids_for_encounters,
    )
    import warnings
    import json
    warnings.filterwarnings('ignore')

    print("=== Calendar-Day DOT & DASC Analysis ===")
    print("Setting up environment...")

    # Load site name from config
    with open('clif_config.json', 'r') as f:
        config = json.load(f)
    site_name = config.get('site', 'UNKNOWN_SITE')
    print(f"Site: {site_name}")
    return (
        HospitalDiagnosis,
        MedicationAdminIntermittent,
        Path,
        calculate_cci,
        calculate_elix,
        json,
        load_encounter_mapping,
        np,
        pd,
        remap_to_encounters,
        site_name,
        source_ids_for_encounters,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""## Load Cohort""")
    return


@app.cell
def _(Path, load_encounter_mapping, pd):
    # Load cohort from 01_cohort.py output
    print("Loading ICU cohort...")

    cohort_path = Path('PHI_DATA/cohort_icu_first_stay.parquet')
    cohort_df = pd.read_parquet(cohort_path)
    encounter_mapping = load_encounter_mapping()

    # Strip timezone info from datetime columns (keep local time, remove timezone awareness)
    cohort_df['start_dttm'] = cohort_df['start_dttm'].dt.tz_localize(None)
    cohort_df['end_dttm'] = cohort_df['end_dttm'].dt.tz_localize(None)

    print(f"Cohort loaded: {len(cohort_df):,} hospitalizations")
    print(f"  Unique patients: {cohort_df['patient_id'].nunique():,}")
    print(f"  Date range: {cohort_df['start_dttm'].min()} to {cohort_df['start_dttm'].max()}")
    print(f"  Columns: {len(cohort_df.columns)}")

    # Extract key columns for filtering
    cohort_ids = cohort_df['hospitalization_id'].astype(str).unique().tolist()
    print(f"  Cohort IDs extracted: {len(cohort_ids):,}")
    return cohort_df, cohort_ids, encounter_mapping


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""## Calculate Comorbidity Scores (Elixhauser & CCI)""")
    return


@app.cell
def _(
    HospitalDiagnosis,
    cohort_df,
    encounter_mapping,
    source_ids_for_encounters,
    remap_to_encounters,
):
    # Load hospital diagnosis data for comorbidity calculation
    print("\n=== Comorbidity Score Calculation ===")
    print("Loading hospital diagnosis data...")

    cohort_hosp_ids_dx = source_ids_for_encounters(cohort_df, encounter_mapping)

    hosp_dx_table = HospitalDiagnosis.from_file(
        config_path='clif_config.json',
        filters={
            'hospitalization_id': cohort_hosp_ids_dx
        },
        columns=['hospitalization_id', 'diagnosis_code', 'diagnosis_code_format']
    )

    hosp_dx_table.df = remap_to_encounters(hosp_dx_table.df, encounter_mapping)
    # CLIFpy may return this categorical code format in lowercase (e.g.
    # "icd10cm"), while its comorbidity utilities accept "ICD10CM".
    hosp_dx_table.df['diagnosis_code_format'] = (
        hosp_dx_table.df['diagnosis_code_format']
        .astype('string')
        .str.strip()
        .str.upper()
    )
    print(f"Hospital diagnosis data loaded: {len(hosp_dx_table.df):,} records")
    print(f"  Unique hospitalizations: {hosp_dx_table.df['hospitalization_id'].nunique():,}")
    print(f"  ICD10CM codes: {(hosp_dx_table.df['diagnosis_code_format'] == 'ICD10CM').sum():,}")
    return (hosp_dx_table,)


@app.cell
def _(calculate_elix, hosp_dx_table):
    # Calculate Elixhauser Comorbidity Index
    print("\nCalculating Elixhauser Comorbidity Index...")

    elix_results = calculate_elix(hosp_dx_table, hierarchy=True)

    print(f"\nElixhauser scores calculated: {len(elix_results):,} hospitalizations")
    print(f"  Mean Elixhauser score: {elix_results['elix_score'].mean():.2f}")
    print(f"  Median Elixhauser score: {elix_results['elix_score'].median():.2f}")
    print(f"  Range: {elix_results['elix_score'].min():.0f} to {elix_results['elix_score'].max():.0f}")
    return (elix_results,)


@app.cell
def _(calculate_cci, hosp_dx_table):
    # Calculate Charlson Comorbidity Index
    print("\nCalculating Charlson Comorbidity Index (CCI)...")

    cci_results = calculate_cci(hosp_dx_table, hierarchy=True)

    print(f"\nCCI scores calculated: {len(cci_results):,} hospitalizations")
    print(f"  Mean CCI score: {cci_results['cci_score'].mean():.2f}")
    print(f"  Median CCI score: {cci_results['cci_score'].median():.2f}")
    print(f"  Range: {cci_results['cci_score'].min():.0f} to {cci_results['cci_score'].max():.0f}")
    return (cci_results,)


@app.cell
def _(cci_results, cohort_df, elix_results, pd):
    # Merge comorbidity scores to cohort
    print("\nMerging comorbidity scores to cohort...")

    # Merge Elixhauser scores (select score and chronic_pulmonary column)
    elix_cols_to_merge = ['hospitalization_id', 'elix_score']
    # Check if chronic_pulmonary column exists (may be named differently)
    elix_chronic_col = None
    for col in elix_results.columns:
        if 'chronic' in col.lower() and 'pulmonary' in col.lower():
            elix_chronic_col = col
            elix_cols_to_merge.append(col)
            break

    cohort_with_elix = pd.merge(
        cohort_df,
        elix_results[elix_cols_to_merge],
        on='hospitalization_id',
        how='left'
    )

    # Merge CCI scores (select score and chronic_pulmonary_disease column)
    cci_cols_to_merge = ['hospitalization_id', 'cci_score']
    # Check if chronic_pulmonary_disease column exists
    cci_chronic_col = None
    for col in cci_results.columns:
        if 'chronic' in col.lower() and 'pulmonary' in col.lower():
            cci_chronic_col = col
            cci_cols_to_merge.append(col)
            break

    cohort_with_comorbidity = pd.merge(
        cohort_with_elix,
        cci_results[cci_cols_to_merge],
        on='hospitalization_id',
        how='left',
        suffixes=('', '_cci')
    )

    # Create unified chronic_pulmonary_disease flag (1 if present in either index)
    if elix_chronic_col or cci_chronic_col:
        chronic_cols = []
        if elix_chronic_col:
            chronic_cols.append(cohort_with_comorbidity[elix_chronic_col])
        if cci_chronic_col:
            chronic_cols.append(cohort_with_comorbidity[cci_chronic_col])

        # Take max across available columns (1 if present in any)
        cohort_with_comorbidity['chronic_pulmonary_disease'] = pd.concat(chronic_cols, axis=1).max(axis=1).fillna(0).astype(int)
    else:
        # If no chronic pulmonary column found, set to 0
        cohort_with_comorbidity['chronic_pulmonary_disease'] = 0
        print("  Warning: No chronic pulmonary disease column found in comorbidity results")

    print(f"Comorbidity scores merged: {len(cohort_with_comorbidity):,} hospitalizations")
    print(f"  Elixhauser available: {cohort_with_comorbidity['elix_score'].notna().sum():,}")
    print(f"  CCI available: {cohort_with_comorbidity['cci_score'].notna().sum():,}")
    print(f"  Chronic pulmonary disease: {(cohort_with_comorbidity['chronic_pulmonary_disease'] == 1).sum():,} ({(cohort_with_comorbidity['chronic_pulmonary_disease'] == 1).mean()*100:.1f}%)")
    return (cohort_with_comorbidity,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Load Calendar-Day Input and Run DASC Regimens

    `01_cohort.py` has already constructed one row per hospitalization/calendar
    date from admission through discharge. DOT remains based on observed
    administration days; daily DASC is based on the effective regimen after
    renal carry-forward and sustained-switch suppression.
    """
    )
    return


@app.cell
def _(Path, cohort_ids, pd):
    from dasc_pipeline import (
        get_antibiotic_metadata,
        load_dasc_reference,
        run_dasc_regimens,
        validate_dasc_daily_input,
    )

    print("Loading DASC calendar-day input...")
    dasc_daily_input = pd.read_parquet(
        Path('PHI_DATA/dasc_calendar_day_input.parquet')
    )
    dasc_reference = load_dasc_reference(
        'code/carry_forward_dosing.csv'
    )
    _dasc_antibiotics = (
        dasc_reference['med_category'].drop_duplicates().tolist()
    )
    dasc_input_qc = validate_dasc_daily_input(
        dasc_daily_input, _dasc_antibiotics, cohort_ids
    )
    print(f"  Hospitalizations: {dasc_input_qc['n_hospitalizations']:,}")
    print(f"  Calendar patient-days: {dasc_input_qc['n_calendar_days']:,}")
    print(f"  Actual antibiotic administration-days: "
          f"{dasc_input_qc['total_antibiotic_administration_days']:,}")

    abx_spectrum = get_antibiotic_metadata(dasc_reference)[
        ['med_category', 'asc_score']
    ].rename(columns={'asc_score': 'spectrum_score'})

    print("Running renal carry-forward and DASC regimen suppression...")
    dasc_daily_regimens = run_dasc_regimens(
        dasc_daily_input, dasc_reference
    )
    print(f"  Daily effective regimens created: {len(dasc_daily_regimens):,}")
    print(f"  Sustained-switch suppression days: "
          f"{dasc_daily_regimens['suppressed_by_switch'].ne('').sum():,}")
    print(f"  Days containing an explicit one-day CFD fallback administration: "
          f"{dasc_daily_regimens['n_cfd_fallback_administrations'].gt(0).sum():,}")

    if dasc_daily_regimens.duplicated(
        ['hospitalization_id', 'calendar_date']
    ).any():
        raise ValueError("DASC regimen output has duplicate hospitalization/date rows")

    # Persist the expensive regimen result before aggregate summaries so it is
    # available for audit even if a downstream summary/export step fails.
    dasc_daily_regimens.to_parquet(
        Path('PHI_DATA/dasc_daily_regimens.parquet'), index=False
    )
    return (
        abx_spectrum,
        dasc_daily_input,
        dasc_daily_regimens,
        dasc_reference,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""## Filter Patient-Days by ADT Location Category""")
    return


@app.cell
def _(dasc_daily_input, mo):
    from dasc_pipeline import location_filter_options

    location_options = location_filter_options(dasc_daily_input)
    location_filter = mo.ui.multiselect(
        options=location_options,
        value=[],
        label=(
            "ADT location categories (empty = all patient-days; selections use OR; "
            "any ordered location position matches)"
        ),
        full_width=True,
    )
    mo.vstack([
        mo.md(
            "Filtering occurs **after** full-encounter renal carry-forward and "
            "DASC suppression, so cross-day regimen rules are not interrupted."
        ),
        location_filter,
    ])
    return location_filter, location_options


@app.cell
def _(
    cohort_with_comorbidity,
    dasc_daily_input,
    dasc_daily_regimens,
    location_filter,
):
    from dasc_pipeline import filter_daily_by_location

    selected_locations = list(location_filter.value)
    analysis_daily_input = filter_daily_by_location(
        dasc_daily_input, selected_locations
    )
    analysis_daily_regimens = filter_daily_by_location(
        dasc_daily_regimens, selected_locations
    )
    keys = ["hospitalization_id", "calendar_date"]
    if analysis_daily_input.empty:
        raise ValueError("The selected ADT location filter produced no patient-days")
    if not analysis_daily_input[keys].reset_index(drop=True).equals(
        analysis_daily_regimens[keys].reset_index(drop=True)
    ):
        raise ValueError("Filtered DOT and DASC daily keys do not align")
    selected_encounter_ids = analysis_daily_input["hospitalization_id"].unique()
    analysis_cohort = cohort_with_comorbidity.loc[
        cohort_with_comorbidity["hospitalization_id"].isin(selected_encounter_ids)
    ].copy()
    analysis_filter_qc = {
        "selected_locations": selected_locations,
        "filter_description": (
            "All patient-days" if not selected_locations
            else "Patient-days with any selected category in any ordered ADT position"
        ),
        "n_selected_patient_days": int(len(analysis_daily_input)),
        "n_total_patient_days": int(len(dasc_daily_input)),
        "n_selected_encounters": int(len(selected_encounter_ids)),
        "n_total_encounters": int(cohort_with_comorbidity["hospitalization_id"].nunique()),
    }
    print(f"ADT location filter: {selected_locations or 'ALL'}")
    print(
        f"  Selected {len(analysis_daily_input):,}/{len(dasc_daily_input):,} "
        f"patient-days in {len(selected_encounter_ids):,} encounters"
    )
    return (
        analysis_cohort,
        analysis_daily_input,
        analysis_daily_regimens,
        analysis_filter_qc,
        selected_locations,
    )


@app.cell
def _():
    import polars as pl
    import matplotlib.pyplot as plt
    import scipy.interpolate

    print("Loading analysis libraries...")
    return pl, plt, scipy


@app.cell
def _(analysis_cohort, analysis_daily_input, analysis_daily_regimens, dasc_reference, pd, pl):
    from dasc_pipeline import calculate_daily_dot, get_location_columns

    print("Calculating actual calendar-day DOT and effective-regimen AFD...")
    _dasc_antibiotics = dasc_reference['med_category'].drop_duplicates().tolist()
    dot_pandas = calculate_daily_dot(
        analysis_daily_input, analysis_daily_regimens, dasc_reference
    )
    dot_pandas = dot_pandas.merge(
        analysis_cohort[['patient_id', 'hospitalization_id']],
        on='hospitalization_id',
        how='left',
        validate='one_to_one',
    )
    dot_pandas = dot_pandas[
        ['patient_id', 'hospitalization_id', 'PD']
        + _dasc_antibiotics
        + ['ANTIBIOTIC_FREE']
    ]
    dot_hospital_level = pl.DataFrame(dot_pandas)

    daily_columns = [
        'hospitalization_id',
        'calendar_date',
        'hospital_day',
        'n_locations',
        *get_location_columns(analysis_daily_regimens),
        'daily_asc',
        'raw_dasc',
        'cumulative_dasc',
        'dasc_delta',
        'broadness_action',
        'drug_changed',
        'administered_regimen',
        'effective_regimen',
        'sustained_initiations',
        'suppressed_by_switch',
        'antibiotic_free_day',
        'n_carried_forward_antibiotics',
        'n_cfd_fallback_administrations',
    ]
    daily_asc_patient_level = pl.DataFrame(
        analysis_daily_regimens[daily_columns]
    )
    print(f"  Hospital-level DOT rows: {len(dot_hospital_level):,}")
    print(f"  Total calendar patient-days: {dot_hospital_level['PD'].sum():,}")
    print(f"  Daily regimen rows: {len(daily_asc_patient_level):,}")
    return daily_asc_patient_level, dot_hospital_level


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Antibiotic-Level DOT per 1,000 Calendar Patient-Days

    DOT is the number of calendar dates with at least one qualifying actual
    administration of that antibiotic. Carry-forward does not inflate DOT.
    """
    )
    return


@app.cell
def _(abx_spectrum, dot_hospital_level, pl):
    _total_dot_pd = dot_hospital_level['PD'].sum()
    _total_dot_hospitalizations = len(dot_hospital_level)
    if _total_dot_pd == 0:
        raise ValueError("Total calendar patient-days is zero")

    _antibiotic_cols = [
        col for col in dot_hospital_level.columns
        if col not in ['patient_id', 'hospitalization_id', 'PD', 'ANTIBIOTIC_FREE']
    ]
    antibiotic_metrics = []
    for abx_col in _antibiotic_cols:
        _abx_total_dot = dot_hospital_level[abx_col].sum()
        hospitalizations_with_abx = (dot_hospital_level[abx_col] > 0).sum()
        antibiotic_metrics.append({
            'antibiotic': abx_col,
            'total_dot': _abx_total_dot,
            'total_pd': _total_dot_pd,
            'dot_per_1000_pd': (_abx_total_dot / _total_dot_pd) * 1000,
            'n_any_antibiotic_during_hospitalization': hospitalizations_with_abx,
            'pct_any_antibiotic_during_hospitalization': (
                hospitalizations_with_abx / _total_dot_hospitalizations * 100
            ),
        })

    dot_antibiotic_level = pl.DataFrame(antibiotic_metrics)
    abx_spectrum_pl = pl.DataFrame(abx_spectrum).select([
        pl.col('med_category').alias('antibiotic'),
        'spectrum_score',
    ])
    dot_antibiotic_level = (
        dot_antibiotic_level
        .join(abx_spectrum_pl, on='antibiotic', how='left')
        .sort('dot_per_1000_pd', descending=True)
    )
    print("=== Top 10 Antibiotics by Actual DOT per 1,000 Calendar PD ===")
    print(dot_antibiotic_level.head(10).to_pandas().to_string(index=False))
    return (dot_antibiotic_level,)


@app.cell
def _(dot_hospital_level, pl):
    _antibiotic_cols = [
        col for col in dot_hospital_level.columns
        if col not in ['patient_id', 'hospitalization_id', 'PD', 'ANTIBIOTIC_FREE']
    ]
    _cohort_total_dot = sum(dot_hospital_level[col].sum() for col in _antibiotic_cols)
    _total_cohort_pd = dot_hospital_level['PD'].sum()
    _overall_dot = (_cohort_total_dot / _total_cohort_pd) * 1000
    dot_cohort_level = pl.DataFrame({
        'metric': ['Total DOT', 'Total PD', 'Overall DOT per 1000 PD'],
        'value': [float(_cohort_total_dot), float(_total_cohort_pd), float(_overall_dot)],
    })
    print(f"Total actual DOT: {_cohort_total_dot:,}")
    print(f"Total calendar PD: {_total_cohort_pd:,}")
    print(f"Overall DOT per 1,000 calendar PD: {_overall_dot:.3f}")
    return (dot_cohort_level,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Daily DASC by Hospital Calendar Day

    `hospital_day` starts at 1 on the admission calendar date. Daily DASC is the
    sum of ASC scores for the effective regimen after carry-forward/suppression;
    `raw_dasc` is the corresponding actual-administration-only score.
    """
    )
    return


@app.cell
def _(daily_asc_patient_level, pl):
    daily_asc_summary = (
        daily_asc_patient_level
        .filter(pl.col('hospital_day') <= 10)
        .group_by('hospital_day')
        .agg([
            pl.col('daily_asc').mean().alias('mean_asc'),
            pl.col('daily_asc').std().alias('sd_asc'),
            pl.col('daily_asc').median().alias('median_asc'),
            pl.col('daily_asc').quantile(0.25).alias('q25_asc'),
            pl.col('daily_asc').quantile(0.75).alias('q75_asc'),
            pl.col('daily_asc').min().alias('min_asc'),
            pl.col('daily_asc').max().alias('max_asc'),
            pl.col('raw_dasc').mean().alias('mean_raw_dasc'),
            pl.col('hospitalization_id').count().alias('n_hospitalizations'),
        ])
        .with_columns(
            (pl.col('sd_asc') / pl.col('n_hospitalizations').sqrt()).alias('se_asc')
        )
        .with_columns([
            (pl.col('mean_asc') - 1.96 * pl.col('se_asc')).alias('lower_ci_asc'),
            (pl.col('mean_asc') + 1.96 * pl.col('se_asc')).alias('upper_ci_asc'),
        ])
        .sort('hospital_day')
    )
    print("=== Effective DASC by Hospital Day (Days 1-10) ===")
    print(daily_asc_summary.to_pandas().to_string(index=False))
    return (daily_asc_summary,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""## Spectrum During the First ICU Stay (ICU Days 1-14)""")
    return


@app.cell
def _(Path, dasc_daily_regimens, site_name):
    import json as _json
    import matplotlib.pyplot as _plt
    import numpy as _np
    from dasc_pipeline import (
        build_first_icu_stay_days as _build_first_icu_stay_days,
        get_location_columns as _get_location_columns,
    )

    # This subset is derived from full-encounter regimen processing, independent
    # of the interactive all-location filter used by the main analysis.
    first_icu_stay_daily = _build_first_icu_stay_days(
        dasc_daily_regimens, max_icu_days=14
    )
    if first_icu_stay_daily.empty:
        raise ValueError("No contiguous first-ICU-stay days were available to export")

    _icu_summary = (
        first_icu_stay_daily.groupby("icu_day", as_index=False)
        .agg(
            mean_asc=("daily_asc", "mean"),
            sd_asc=("daily_asc", "std"),
            median_asc=("daily_asc", "median"),
            q25_asc=("daily_asc", lambda values: values.quantile(0.25)),
            q75_asc=("daily_asc", lambda values: values.quantile(0.75)),
            min_asc=("daily_asc", "min"),
            max_asc=("daily_asc", "max"),
            mean_raw_dasc=("raw_dasc", "mean"),
            n_hospitalizations=("hospitalization_id", "nunique"),
        )
        .sort_values("icu_day")
        .reset_index(drop=True)
    )
    _icu_summary["se_asc"] = _icu_summary["sd_asc"] / _np.sqrt(
        _icu_summary["n_hospitalizations"]
    )
    _icu_summary["lower_ci_asc"] = (
        _icu_summary["mean_asc"] - 1.96 * _icu_summary["se_asc"]
    )
    _icu_summary["upper_ci_asc"] = (
        _icu_summary["mean_asc"] + 1.96 * _icu_summary["se_asc"]
    )
    if "site" in _icu_summary.columns:
        _icu_summary["site"] = site_name
        _icu_summary = _icu_summary[
            ["site"] + [column for column in _icu_summary.columns if column != "site"]
        ]
    else:
        _icu_summary.insert(0, "site", site_name)
    first_icu_stay_spectrum_summary = _icu_summary

    _icu_results_dir = Path("RESULTS_UPLOAD_ME") / "first_icu_stay_days_1_14"
    _icu_phi_dir = Path("PHI_DATA") / "first_icu_stay_days_1_14"
    _icu_results_dir.mkdir(parents=True, exist_ok=True)
    _icu_phi_dir.mkdir(parents=True, exist_ok=True)

    _first_icu_stay_daily_export = first_icu_stay_daily.copy()
    if "site" in _first_icu_stay_daily_export.columns:
        _first_icu_stay_daily_export["site"] = site_name
    else:
        _first_icu_stay_daily_export.insert(0, "site", site_name)
    _first_icu_stay_daily_export.to_parquet(
        _icu_phi_dir / "daily_asc_patient_level.parquet", index=False
    )
    first_icu_stay_spectrum_summary.to_csv(
        _icu_results_dir / "daily_asc_summary.csv", index=False
    )

    _icu_filter_metadata = {
        "site": site_name,
        "selection": (
            "Strict first ICU stay; ICU day 1 is the first ICU start calendar date. "
            "Keep consecutive calendar dates only while 'icu' appears in any "
            "ordered ADT location position; same-day additional locations are "
            "allowed. Stop at the first date without ICU, first-ICU end date, "
            "discharge, or ICU day 14. Later ICU readmissions do not restart."
        ),
        "max_icu_day": 14,
        "n_selected_patient_days": int(len(first_icu_stay_daily)),
        "n_selected_encounters": int(
            first_icu_stay_daily["hospitalization_id"].nunique()
        ),
        "icu_day_counts": {
            str(int(day)): int(count)
            for day, count in first_icu_stay_daily.groupby("icu_day")[
                "hospitalization_id"
            ].nunique().items()
        },
        "ordered_location_columns": _get_location_columns(first_icu_stay_daily),
    }
    with open(_icu_results_dir / "analysis_filter.json", "w") as _icu_filter_file:
        _json.dump(_icu_filter_metadata, _icu_filter_file, indent=2)

    _icu_fig, _icu_ax = _plt.subplots(figsize=(10, 6))
    _icu_days = _icu_summary["icu_day"].to_numpy()
    _icu_means = _icu_summary["mean_asc"].to_numpy()
    _icu_ci_lower = _icu_summary["lower_ci_asc"].to_numpy()
    _icu_ci_upper = _icu_summary["upper_ci_asc"].to_numpy()
    _icu_ax.plot(
        _icu_days,
        _icu_means,
        marker="o",
        color="#06A77D",
        linewidth=2.5,
        label="Mean DASC",
    )
    _icu_ax.fill_between(
        _icu_days,
        _icu_ci_lower,
        _icu_ci_upper,
        color="#06A77D",
        alpha=0.25,
        label="95% CI",
    )
    _icu_ax.set_xlabel("Consecutive First ICU-Stay Day", fontsize=12, fontweight="bold")
    _icu_ax.set_ylabel("Mean Daily DASC", fontsize=12, fontweight="bold")
    _icu_ax.set_title(
        "Antibiotic Spectrum During the First ICU Stay\n(ICU Days 1-14)",
        fontsize=14,
        fontweight="bold",
        pad=20,
    )
    _icu_ax.set_xticks(range(1, 15))
    _icu_ax.set_xlim(0.5, 14.5)
    _icu_ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
    _icu_ax.legend(loc="best")
    _icu_ax.text(
        0.02,
        0.98,
        f"{len(first_icu_stay_daily):,} ICU patient-days; "
        f"{first_icu_stay_daily['hospitalization_id'].nunique():,} encounters",
        transform=_icu_ax.transAxes,
        va="top",
        bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": 0.5},
    )
    _icu_fig.tight_layout()
    _icu_fig.savefig(
        _icu_results_dir / "asc_by_window_plot.png",
        dpi=300,
        bbox_inches="tight",
    )
    _plt.close(_icu_fig)

    print(
        f"First-ICU-stay spectrum subset: "
        f"{len(first_icu_stay_daily):,} patient-days in "
        f"{first_icu_stay_daily['hospitalization_id'].nunique():,} encounters"
    )
    print(f"Saved summary and plot under {_icu_results_dir}")
    print(f"Saved patient-level audit data under {_icu_phi_dir}")
    return first_icu_stay_daily, first_icu_stay_spectrum_summary


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""## Cumulative DASC per 1,000 Calendar Patient-Days""")
    return


@app.cell
def _(analysis_cohort, daily_asc_patient_level, dot_hospital_level, pl):
    dasc_per_hosp = (
        daily_asc_patient_level
        .group_by('hospitalization_id')
        .agg(pl.col('daily_asc').sum().alias('DASC'))
    )
    dasc_with_pd = dasc_per_hosp.join(
        dot_hospital_level.select(['hospitalization_id', 'PD']),
        on='hospitalization_id',
        how='left',
        validate='1:1',
    ).with_columns(
        ((pl.col('DASC') / pl.col('PD')) * 1000).alias('dasc_per_1000_pd')
    )

    total_dasc = dasc_with_pd['DASC'].sum()
    _total_dasc_pd = dasc_with_pd['PD'].sum()
    dasc_overall = pl.DataFrame({
        'metric': ['Total DASC', 'Total PD', 'DASC per 1000 PD'],
        'value': [
            float(total_dasc),
            float(_total_dasc_pd),
            float((total_dasc / _total_dasc_pd) * 1000),
        ],
    })

    cohort_with_year = pl.DataFrame(
        analysis_cohort[['hospitalization_id', 'admission_dttm']]
    ).with_columns(
        pl.col('admission_dttm').dt.year().alias('year')
    ).select(['hospitalization_id', 'year'])
    dasc_by_year = (
        dasc_with_pd
        .join(cohort_with_year, on='hospitalization_id', how='left')
        .group_by('year')
        .agg([
            pl.col('DASC').sum().alias('total_dasc'),
            pl.col('PD').sum().alias('total_pd'),
            pl.col('hospitalization_id').count().alias('hospitalizations'),
        ])
        .with_columns(
            ((pl.col('total_dasc') / pl.col('total_pd')) * 1000)
            .round(3)
            .alias('dasc_per_1000_pd')
        )
        .sort('year')
    )
    print(f"Total effective DASC: {total_dasc:,.2f}")
    print(f"DASC per 1,000 calendar PD: {(total_dasc / _total_dasc_pd) * 1000:.2f}")
    print(dasc_by_year.to_pandas().to_string(index=False))
    return dasc_by_year, dasc_overall


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Antibiotic-Free Days (Effective Regimen)

    An antibiotic-free calendar day has an empty effective regimen and daily
    DASC = 0. A raw no-administration day can still be non-free when a valid
    carry-forward window keeps an antibiotic active.
    """
    )
    return


@app.cell
def _(dot_hospital_level, pl):
    afd_patient_level = (
        dot_hospital_level
        .select([
            'hospitalization_id',
            pl.col('ANTIBIOTIC_FREE').alias('antibiotic_free_days'),
            pl.col('PD').alias('patient_calendar_days'),
        ])
        .with_columns(
            (pl.col('antibiotic_free_days') / pl.col('patient_calendar_days'))
            .alias('afd_rate')
        )
    )
    values = afd_patient_level['afd_rate']
    mean_rate = values.mean()
    std_rate = values.std()
    _total_afd_hospitalizations = len(afd_patient_level)
    se_rate = std_rate / (_total_afd_hospitalizations ** 0.5)
    afd_summary = pl.DataFrame({
        'metric': [
            'mean_afd_rate', 'std_afd_rate', 'se_afd_rate', 'median_afd_rate',
            'q25_afd_rate', 'q75_afd_rate', 'min_afd_rate', 'max_afd_rate',
            'total_hospitalizations',
        ],
        'value': [
            float(mean_rate), float(std_rate), float(se_rate),
            float(values.median()), float(values.quantile(0.25)),
            float(values.quantile(0.75)), float(values.min()), float(values.max()),
            float(_total_afd_hospitalizations),
        ],
    })
    print(f"Mean effective-regimen AFD rate: {mean_rate:.4f}")
    return afd_patient_level, afd_summary


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""## Year-Based Daily DASC Summary""")
    return


@app.cell
def _(daily_asc_patient_level, pl):
    asc_by_year_summary = (
        daily_asc_patient_level
        .with_columns(pl.col('calendar_date').dt.year().alias('year'))
        .group_by('year')
        .agg([
            pl.col('daily_asc').mean().alias('mean_asc'),
            pl.col('daily_asc').std().alias('sd_asc'),
            pl.col('daily_asc').median().alias('median_asc'),
            pl.col('daily_asc').quantile(0.25).alias('q25_asc'),
            pl.col('daily_asc').quantile(0.75).alias('q75_asc'),
            pl.col('daily_asc').min().alias('min_asc'),
            pl.col('daily_asc').max().alias('max_asc'),
            pl.col('daily_asc').count().alias('n_patient_days'),
            pl.col('hospitalization_id').n_unique().alias('n_hospitalizations'),
        ])
        .with_columns(
            (pl.col('sd_asc') / pl.col('n_patient_days').sqrt()).alias('se_asc')
        )
        .with_columns([
            (pl.col('mean_asc') - 1.96 * pl.col('se_asc')).alias('lower_ci_asc'),
            (pl.col('mean_asc') + 1.96 * pl.col('se_asc')).alias('upper_ci_asc'),
        ])
        .sort('year')
    )
    print(asc_by_year_summary.to_pandas().to_string(index=False))
    return (asc_by_year_summary,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Calculate C. diff Requiring Treatment Flag

    ### Definition
    **Rate of C. diff** = hospitalization_id with clostridium difficile infection requiring start of treatment in ICU

    ### Criteria (ALL must be met)
    1. **Positive C. diff test**: `clostridium_difficile` detected in non-culture micro, not duplicate within last 14 days
    2. **Treatment course**: Oral vancomycin OR oral fidaxomicin for >10 **consecutive** days
    3. **Timing**: Treatment can start 72 hours before OR after the C. diff result time
    4. **Treatment window**: Count consecutive days from C. diff positive test to hospital discharge
    5. **Location**: Treatment must START in ICU (okay to complete after leaving ICU)
    """
    )
    return


@app.cell
def _(
    MedicationAdminIntermittent,
    analysis_cohort,
    encounter_mapping,
    source_ids_for_encounters,
    remap_to_encounters,
):
    # Load oral vancomycin/fidaxomicin for C. diff treatment
    print("\n=== Loading Oral Vancomycin/Fidaxomicin for C. diff Treatment ===")

    cohort_ids_cdiff = source_ids_for_encounters(analysis_cohort, encounter_mapping)

    cdiff_meds_table = MedicationAdminIntermittent.from_file(
        config_path='clif_config.json',
        filters={
            'hospitalization_id': cohort_ids_cdiff,
            'med_category': ['vancomycin', 'fidaxomicin'],
            'med_route_category': ['enteral']  # Oral route only
        },
        columns=[
            'hospitalization_id',
            'admin_dttm',
            'med_category',
            'med_route_category',
            'med_dose'
        ]
    )

    cdiff_meds_df = remap_to_encounters(cdiff_meds_table.df, encounter_mapping)

    # Strip timezone info
    if len(cdiff_meds_df) > 0:
        cdiff_meds_df['admin_dttm'] = cdiff_meds_df['admin_dttm'].dt.tz_localize(None)

    print(f"Oral vancomycin/fidaxomicin loaded: {len(cdiff_meds_df):,} records")
    print(f"  Unique hospitalizations: {cdiff_meds_df['hospitalization_id'].nunique():,}")
    print(f"  Vancomycin: {(cdiff_meds_df['med_category'] == 'vancomycin').sum():,}")
    print(f"  Fidaxomicin: {(cdiff_meds_df['med_category'] == 'fidaxomicin').sum():,}")
    return (cdiff_meds_df,)


@app.cell
def _(cohort_df):
    cohort_df
    return


@app.cell
def _(cdiff_positive_hosps):
    cdiff_positive_hosps
    return


@app.cell
def _(cdiff_meds_df, analysis_cohort, pd):
    # Calculate C. diff requiring treatment flag
    print("\n=== Calculating C. diff Requiring Treatment Flag ===")

    def count_consecutive_days(admin_dates):
        """Count max consecutive calendar days with medication."""
        if len(admin_dates) == 0:
            return 0

        # Get unique calendar dates, sorted
        unique_dates = sorted(set(d.date() for d in admin_dates))

        if len(unique_dates) == 0:
            return 0

        max_consecutive = 1
        current_consecutive = 1

        for i in range(1, len(unique_dates)):
            # Check if consecutive day
            if (unique_dates[i] - unique_dates[i-1]).days == 1:
                current_consecutive += 1
                max_consecutive = max(max_consecutive, current_consecutive)
            else:
                current_consecutive = 1

        return max_consecutive

    # Get cohort with C. diff positive test info
    # Handle backward compatibility: use cdiff_first_collect_dttm if available, else cdiff_first_positive_dttm
    cdiff_time_col = 'cdiff_first_collect_dttm' if 'cdiff_first_collect_dttm' in analysis_cohort.columns else 'cdiff_first_positive_dttm'

    cohort_cdiff = analysis_cohort[
        ['hospitalization_id', 'start_dttm', 'end_dttm', 'discharge_dttm',
         'cdiff_positive', cdiff_time_col]
    ].copy()

    # Rename to consistent column name for processing
    cohort_cdiff = cohort_cdiff.rename(columns={cdiff_time_col: 'cdiff_first_dttm'})

    # Ensure datetime columns are timezone-naive for consistent comparisons
    cohort_cdiff['start_dttm'] = pd.to_datetime(cohort_cdiff['start_dttm']).dt.tz_localize(None)
    cohort_cdiff['end_dttm'] = pd.to_datetime(cohort_cdiff['end_dttm']).dt.tz_localize(None)
    cohort_cdiff['discharge_dttm'] = pd.to_datetime(cohort_cdiff['discharge_dttm']).dt.tz_localize(None)
    cohort_cdiff['cdiff_first_dttm'] = pd.to_datetime(cohort_cdiff['cdiff_first_dttm']).dt.tz_localize(None)

    # Filter to hospitalizations with C. diff positive
    cdiff_positive_hosps = cohort_cdiff[cohort_cdiff['cdiff_positive'] == 1].copy()
    print(f"Hospitalizations with C. diff positive: {len(cdiff_positive_hosps):,}")

    results = []

    for _, cdiff_row in cdiff_positive_hosps.iterrows():
        hosp_id = cdiff_row['hospitalization_id']
        cdiff_time = cdiff_row['cdiff_first_dttm']
        icu_start = cdiff_row['start_dttm']
        icu_end = cdiff_row['end_dttm']
        discharge = cdiff_row['discharge_dttm']

        # Skip if missing C. diff time
        if pd.isna(cdiff_time):
            continue

        # Get oral treatment meds for this hospitalization
        hosp_meds = cdiff_meds_df[cdiff_meds_df['hospitalization_id'] == hosp_id].copy()

        if len(hosp_meds) == 0:
            continue

        # 72-hour window around C. diff positive test
        window_start = cdiff_time - pd.Timedelta(hours=72)
        window_end = cdiff_time + pd.Timedelta(hours=72)

        # Find first treatment dose
        first_dose_time = hosp_meds['admin_dttm'].min()

        # Check if treatment started within 72-hour window of C. diff test
        # Note: Treatment CAN start before ICU admission
        treatment_started_near_test = window_start <= first_dose_time <= window_end

        if not treatment_started_near_test:
            continue

        # Count consecutive days from C. diff positive to discharge
        treatment_window_meds = hosp_meds[
            (hosp_meds['admin_dttm'] >= cdiff_time) &
            (hosp_meds['admin_dttm'] <= discharge)
        ]

        consecutive_days = count_consecutive_days(treatment_window_meds['admin_dttm'])

        if consecutive_days > 10:
            # Treatment start date = earlier of C. diff collection date or first medication dose
            treatment_start_date = min(cdiff_time, first_dose_time)

            results.append({
                'hospitalization_id': hosp_id,
                'cdiff_requiring_treatment': 1,
                'cdiff_treatment_consecutive_days': consecutive_days,
                'cdiff_treatment_first_dose_dttm': first_dose_time,
                'cdiff_treatment_start_date': treatment_start_date
            })

    # Create summary DataFrame
    if len(results) > 0:
        cdiff_treatment_df = pd.DataFrame(results)
    else:
        cdiff_treatment_df = pd.DataFrame(columns=[
            'hospitalization_id', 'cdiff_requiring_treatment',
            'cdiff_treatment_consecutive_days', 'cdiff_treatment_first_dose_dttm',
            'cdiff_treatment_start_date'
        ])

    print(f"Hospitalizations meeting C. diff treatment criteria: {len(cdiff_treatment_df):,}")
    return cdiff_positive_hosps, cdiff_treatment_df


@app.cell
def _(cdiff_treatment_df, analysis_cohort, pd):
    # Merge C. diff treatment flag with cohort
    print("\n=== Merging C. diff Treatment Flag with Cohort ===")

    cohort_with_cdiff_treatment = pd.merge(
        analysis_cohort,
        cdiff_treatment_df[['hospitalization_id', 'cdiff_requiring_treatment',
                           'cdiff_treatment_consecutive_days', 'cdiff_treatment_first_dose_dttm',
                           'cdiff_treatment_start_date']],
        on='hospitalization_id',
        how='left'
    )

    # Fill NaN with 0 for the flag
    cohort_with_cdiff_treatment['cdiff_requiring_treatment'] = (
        cohort_with_cdiff_treatment['cdiff_requiring_treatment'].fillna(0).astype(int)
    )

    # Calculate rate
    cdiff_total_hosps = len(cohort_with_cdiff_treatment)
    cdiff_positive_count = (cohort_with_cdiff_treatment['cdiff_positive'] == 1).sum()
    cdiff_treatment_count = (cohort_with_cdiff_treatment['cdiff_requiring_treatment'] == 1).sum()

    print(f"Total hospitalizations: {cdiff_total_hosps:,}")
    print(f"C. diff positive: {cdiff_positive_count:,} ({100*cdiff_positive_count/cdiff_total_hosps:.2f}%)")
    print(f"C. diff requiring treatment: {cdiff_treatment_count:,} ({100*cdiff_treatment_count/cdiff_total_hosps:.2f}%)")

    if cdiff_positive_count > 0:
        print(f"  Treatment rate among C. diff positive: {100*cdiff_treatment_count/cdiff_positive_count:.1f}%")
    return (cohort_with_cdiff_treatment,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""## Save Results""")
    return


@app.cell
def _(
    Path,
    analysis_filter_qc,
    afd_patient_level,
    afd_summary,
    asc_by_year_summary,
    cdiff_treatment_df,
    cohort_with_cdiff_treatment,
    daily_asc_patient_level,
    daily_asc_summary,
    dasc_by_year,
    dasc_overall,
    dot_antibiotic_level,
    dot_cohort_level,
    dot_hospital_level,
    dasc_daily_regimens,
    json,
    pl,
    site_name,
):
    # Save results
    print("Saving results...")

    # Ensure output directories exist
    Path('PHI_DATA').mkdir(exist_ok=True)
    Path('RESULTS_UPLOAD_ME').mkdir(exist_ok=True)
    with open('RESULTS_UPLOAD_ME/analysis_filter.json', 'w') as filter_file:
        json.dump(analysis_filter_qc, filter_file, indent=2)

    print("\n=== PHI DATA (Patient-Level - Do Not Share) ===")

    # Save hospital-level DOT table (wide format with PD column)
    print("\n1. Hospital-level DOT table (wide format):")
    dot_hospital_level_with_site = dot_hospital_level.with_columns(
        pl.lit(site_name).alias('site')
    ).select(['site', 'hospitalization_id'] + [col for col in dot_hospital_level.columns if col != 'hospitalization_id'])
    dot_hospital_level_with_site.write_parquet(Path('PHI_DATA') / 'dot_hospital_level.parquet')
    print(f"   Saved: PHI_DATA/dot_hospital_level.parquet")
    print(f"   Shape: {dot_hospital_level_with_site.shape}")

    # Save daily DASC patient-level data
    print("\n2. Daily DASC patient-level (all hospital calendar days):")
    daily_asc_patient_level_with_site = daily_asc_patient_level.with_columns(
        pl.lit(site_name).alias('site')
    ).select(['site'] + [col for col in daily_asc_patient_level.columns])
    daily_asc_patient_level_with_site.write_parquet(Path('PHI_DATA') / 'daily_asc_patient_level.parquet')
    print(f"   Saved: PHI_DATA/daily_asc_patient_level.parquet")
    print(f"   Shape: {daily_asc_patient_level_with_site.shape}")

    print("\n2b. Full daily effective-regimen and carry-forward audit data:")
    dasc_daily_regimens_with_site = pl.DataFrame(
        dasc_daily_regimens
    ).with_columns(pl.lit(site_name).alias('site'))
    dasc_daily_regimens_with_site.write_parquet(
        Path('PHI_DATA/dasc_daily_regimens.parquet')
    )
    print("   Saved: PHI_DATA/dasc_daily_regimens.parquet")
    print(f"   Shape: {dasc_daily_regimens_with_site.shape}")

    # Save AFD patient-level data
    print("\n3. AFD patient-level (all hospitalizations):")
    afd_patient_level_with_site = afd_patient_level.with_columns(
        pl.lit(site_name).alias('site')
    ).select(['site'] + [col for col in afd_patient_level.columns])
    afd_patient_level_with_site.write_parquet(Path('PHI_DATA') / 'afd_patient_level.parquet')
    print(f"   Saved: PHI_DATA/afd_patient_level.parquet")
    print(f"   Shape: {afd_patient_level_with_site.shape}")

    print("\n=== SUMMARY DATA (Safe to Share - Upload These Files) ===")

    # Save antibiotic-level metrics
    print("\n4. Antibiotic-level metrics:")
    dot_antibiotic_level_with_site = dot_antibiotic_level.with_columns(
        pl.lit(site_name).alias('site')
    ).select(['site'] + [col for col in dot_antibiotic_level.columns])
    dot_antibiotic_level_with_site.write_csv(Path('RESULTS_UPLOAD_ME') / 'dot_antibiotic_level.csv')
    print(f"   Saved: RESULTS_UPLOAD_ME/dot_antibiotic_level.csv")
    print(f"   Shape: {dot_antibiotic_level_with_site.shape}")

    # Save cohort-level overall metrics
    print("\n5. Cohort-level overall metrics:")
    dot_cohort_level_with_site = dot_cohort_level.with_columns(
        pl.lit(site_name).alias('site')
    ).select(['site'] + [col for col in dot_cohort_level.columns])
    dot_cohort_level_with_site.write_csv(Path('RESULTS_UPLOAD_ME') / 'dot_cohort_level.csv')
    print(f"   Saved: RESULTS_UPLOAD_ME/dot_cohort_level.csv")
    print(f"   Shape: {dot_cohort_level_with_site.shape}")

    # REMOVED: Location-type-level metrics not needed for MICU-only cohort
    # # Save location-type-level metrics
    # print("\n6. Location-type-level metrics:")
    # dot_location_type_level_with_site = dot_location_type_level.with_columns(
    #     pl.lit(site_name).alias('site')
    # ).select(['site'] + [col for col in dot_location_type_level.columns])
    # dot_location_type_level_with_site.write_csv(Path('RESULTS_UPLOAD_ME') / 'dot_location_type_level.csv')
    # print(f"   Saved: RESULTS_UPLOAD_ME/dot_location_type_level.csv")
    # print(f"   Shape: {dot_location_type_level_with_site.shape}")

    # Save daily ASC summary (for sharing)
    print("\n6. Daily DASC summary (hospital days 1-10, for sharing):")
    daily_asc_summary_with_site = daily_asc_summary.with_columns(
        pl.lit(site_name).alias('site')
    ).select(['site'] + [col for col in daily_asc_summary.columns])
    daily_asc_summary_with_site.write_csv(Path('RESULTS_UPLOAD_ME') / 'daily_asc_summary.csv')
    print(f"   Saved: RESULTS_UPLOAD_ME/daily_asc_summary.csv")
    print(f"   Shape: {daily_asc_summary_with_site.shape}")

    # Save DASC overall metrics
    print("\n7. DASC overall metrics:")
    dasc_overall_with_site = dasc_overall.with_columns(
        pl.lit(site_name).alias('site')
    ).select(['site'] + [col for col in dasc_overall.columns])
    dasc_overall_with_site.write_csv(Path('RESULTS_UPLOAD_ME') / 'dasc_overall.csv')
    print(f"   Saved: RESULTS_UPLOAD_ME/dasc_overall.csv")
    print(f"   Shape: {dasc_overall_with_site.shape}")

    # Save DASC by year metrics
    print("\n8. DASC by year metrics:")
    dasc_by_year_with_site = dasc_by_year.with_columns(
        pl.lit(site_name).alias('site')
    ).select(['site'] + [col for col in dasc_by_year.columns])
    dasc_by_year_with_site.write_csv(Path('RESULTS_UPLOAD_ME') / 'dasc_by_year.csv')
    print(f"   Saved: RESULTS_UPLOAD_ME/dasc_by_year.csv")
    print(f"   Shape: {dasc_by_year_with_site.shape}")

    # Save AFD summary (for sharing)
    print("\n9. AFD summary (for sharing):")
    afd_summary_with_site = afd_summary.with_columns(
        pl.lit(site_name).alias('site')
    ).select(['site'] + [col for col in afd_summary.columns])
    afd_summary_with_site.write_csv(Path('RESULTS_UPLOAD_ME') / 'afd_summary.csv')
    print(f"   Saved: RESULTS_UPLOAD_ME/afd_summary.csv")
    print(f"   Shape: {afd_summary_with_site.shape}")

    # Save year-based ASC summary (for time series plotting)
    print("\n10. Year-based ASC summary (for time series plotting):")
    asc_by_year_summary_with_site = asc_by_year_summary.with_columns(
        pl.lit(site_name).alias('site')
    ).select(['site'] + [col for col in asc_by_year_summary.columns])
    asc_by_year_summary_with_site.write_csv(Path('RESULTS_UPLOAD_ME') / 'asc_by_year_summary.csv')
    print(f"   Saved: RESULTS_UPLOAD_ME/asc_by_year_summary.csv")
    print(f"   Shape: {asc_by_year_summary_with_site.shape}")

    # Save C. diff requiring treatment summary
    print("\n11. C. diff requiring treatment summary:")
    save_total_hosps = len(cohort_with_cdiff_treatment)
    cdiff_positive_n = (cohort_with_cdiff_treatment['cdiff_positive'] == 1).sum()
    cdiff_treatment_n = (cohort_with_cdiff_treatment['cdiff_requiring_treatment'] == 1).sum()

    cdiff_summary_data = {
        'site': [site_name],
        'total_hospitalizations': [save_total_hosps],
        'cdiff_positive_n': [cdiff_positive_n],
        'cdiff_positive_pct': [100 * cdiff_positive_n / save_total_hosps if save_total_hosps > 0 else 0],
        'cdiff_requiring_treatment_n': [cdiff_treatment_n],
        'cdiff_requiring_treatment_pct': [100 * cdiff_treatment_n / save_total_hosps if save_total_hosps > 0 else 0],
        'cdiff_treatment_rate_among_positive_pct': [100 * cdiff_treatment_n / cdiff_positive_n if cdiff_positive_n > 0 else 0]
    }
    cdiff_summary_pl = pl.DataFrame(cdiff_summary_data)
    cdiff_summary_pl.write_csv(Path('RESULTS_UPLOAD_ME') / 'cdiff_treatment_summary.csv')
    print(f"   Saved: RESULTS_UPLOAD_ME/cdiff_treatment_summary.csv")
    print(f"   Shape: {cdiff_summary_pl.shape}")

    # Save C. diff patient-level data (PHI)
    print("\n12. C. diff treatment patient-level (PHI):")
    # Write on every run, including an empty filtered result, so a previous
    # location selection cannot leave a stale patient-level artifact behind.
    cdiff_treatment_with_site = cdiff_treatment_df.copy()
    cdiff_treatment_with_site['site'] = site_name
    cdiff_treatment_pl = pl.DataFrame(cdiff_treatment_with_site)
    cdiff_treatment_pl = cdiff_treatment_pl.select(['site'] + [col for col in cdiff_treatment_pl.columns if col != 'site'])
    cdiff_treatment_pl.write_parquet(Path('PHI_DATA') / 'cdiff_treatment_patient_level.parquet')
    print(f"   Saved: PHI_DATA/cdiff_treatment_patient_level.parquet")
    print(f"   Shape: {cdiff_treatment_pl.shape}")

    print(f"\nAll results saved successfully!")
    print(f"\n{'='*80}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""## Visualizations: ASC Time Series Plots""")
    return


@app.cell
def _(Path, asc_by_year_summary, np, plt, scipy):
    # Plot 1: ASC Trend by Year
    print("Creating ASC by Year plot...")

    # Convert to pandas for easier plotting
    df_year = asc_by_year_summary.to_pandas().sort_values('year')

    # Extract data
    years = df_year['year'].values
    mean_asc_year = df_year['mean_asc'].values
    sd_asc_year = df_year['sd_asc'].values
    n_patient_days_year = df_year['n_patient_days'].values

    # Calculate 95% CI
    se_asc_year = sd_asc_year / np.sqrt(n_patient_days_year)
    ci_lower_year = mean_asc_year - 1.96 * se_asc_year
    ci_upper_year = mean_asc_year + 1.96 * se_asc_year

    # Create spline interpolation (if enough points)
    if len(years) >= 4:
        # Cubic spline requires at least 4 points
        years_smooth = np.linspace(years.min(), years.max(), 500)
        spline = scipy.interpolate.make_interp_spline(years, mean_asc_year, k=3)
        mean_smooth = spline(years_smooth)

        # Interpolate CI bounds as well for smooth error bands
        spline_ci_lower = scipy.interpolate.make_interp_spline(years, ci_lower_year, k=3)
        ci_lower_smooth = spline_ci_lower(years_smooth)

        spline_ci_upper = scipy.interpolate.make_interp_spline(years, ci_upper_year, k=3)
        ci_upper_smooth = spline_ci_upper(years_smooth)
    else:
        # Fall back to original data if insufficient points
        years_smooth = years
        mean_smooth = mean_asc_year
        ci_lower_smooth = ci_lower_year
        ci_upper_smooth = ci_upper_year

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot mean line
    ax.plot(years_smooth, mean_smooth, color='#2E86AB', linewidth=2.5, label='Mean ASC')

    # Plot error band (mean ± 95% CI)
    ax.fill_between(
        years_smooth,
        ci_lower_smooth,
        ci_upper_smooth,
        alpha=0.3,
        color='#2E86AB',
        label='±95% CI'
    )

    # Plot original data points
    ax.scatter(years, mean_asc_year, color='#A23B72', s=80, zorder=5, label='Observed Mean')

    # Styling
    ax.set_xlabel('Year', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mean Antibiotic Spectrum Coverage (ASC)', fontsize=12, fontweight='bold')
    ax.set_title('Antibiotic Spectrum Coverage Trend Over Time\n(Single-Site Analysis)',
                 fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    ax.legend(loc='best', frameon=True, shadow=True, fontsize=10)

    # Format x-axis to show integer years
    ax.set_xticks(years)
    ax.set_xticklabels([int(y) for y in years])

    # Add sample size annotation
    total_patient_days = df_year['n_patient_days'].sum()
    total_patients = df_year['n_hospitalizations'].sum()
    ax.text(0.02, 0.98, f'Total: {total_patients:,} hospitalization-year observations, {total_patient_days:,} patient-days',
            transform=ax.transAxes, fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    # Save
    plt.savefig(Path('RESULTS_UPLOAD_ME') / 'asc_by_year_plot.png', dpi=300, bbox_inches='tight')
    print(f"Saved: RESULTS_UPLOAD_ME/asc_by_year_plot.png")

    plt.close()
    return


@app.cell
def _(Path, daily_asc_summary, np, plt, scipy):
    # Plot 2: DASC by hospital calendar day
    print("Creating DASC by hospital day plot...")

    # Convert to pandas for easier plotting
    df_window = daily_asc_summary.to_pandas().sort_values('hospital_day')

    # Extract data
    windows = df_window['hospital_day'].values
    mean_asc_window = df_window['mean_asc'].values
    sd_asc_window = df_window['sd_asc'].values
    n_hospitalizations_window = df_window['n_hospitalizations'].values

    # Calculate 95% CI
    se_asc_window = sd_asc_window / np.sqrt(n_hospitalizations_window)
    ci_lower_window = mean_asc_window - 1.96 * se_asc_window
    ci_upper_window = mean_asc_window + 1.96 * se_asc_window

    # Create spline interpolation
    if len(windows) >= 4:
        win_windows_smooth = np.linspace(windows.min(), windows.max(), 500)
        win_spline = scipy.interpolate.make_interp_spline(windows, mean_asc_window, k=3)
        win_mean_smooth = win_spline(win_windows_smooth)

        win_spline_ci_lower = scipy.interpolate.make_interp_spline(windows, ci_lower_window, k=3)
        win_ci_lower_smooth = win_spline_ci_lower(win_windows_smooth)

        win_spline_ci_upper = scipy.interpolate.make_interp_spline(windows, ci_upper_window, k=3)
        win_ci_upper_smooth = win_spline_ci_upper(win_windows_smooth)
    else:
        win_windows_smooth = windows
        win_mean_smooth = mean_asc_window
        win_ci_lower_smooth = ci_lower_window
        win_ci_upper_smooth = ci_upper_window

    # Create figure
    win_fig, win_ax = plt.subplots(figsize=(10, 6))

    # Plot mean line
    win_ax.plot(win_windows_smooth, win_mean_smooth, color='#06A77D', linewidth=2.5, label='Mean ASC')

    # Plot error band (mean ± 95% CI)
    win_ax.fill_between(
        win_windows_smooth,
        win_ci_lower_smooth,
        win_ci_upper_smooth,
        alpha=0.3,
        color='#06A77D',
        label='±95% CI'
    )

    # Plot original data points
    win_ax.scatter(windows, mean_asc_window, color='#D62828', s=80, zorder=5, label='Observed Mean')

    # Styling
    win_ax.set_xlabel('Hospital Calendar Day (Admission = Day 1)', fontsize=12, fontweight='bold')
    win_ax.set_ylabel('Mean Daily DASC', fontsize=12, fontweight='bold')
    win_ax.set_title('DASC by Hospital Calendar Day\n(Days 1-10 After Admission)',
                 fontsize=14, fontweight='bold', pad=20)
    win_ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    win_ax.legend(loc='best', frameon=True, shadow=True, fontsize=10)

    # Format x-axis
    win_ax.set_xticks(windows)
    win_ax.set_xticklabels([f'Day {int(w)}' for w in windows])

    # Add sample size annotation
    win_total_windows = df_window['n_hospitalizations'].sum()
    win_ax.text(0.02, 0.98, f'Sample: {win_total_windows:,} calendar-day observations',
            transform=win_ax.transAxes, fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    # Save
    plt.savefig(Path('RESULTS_UPLOAD_ME') / 'asc_by_window_plot.png', dpi=300, bbox_inches='tight')
    print(f"Saved: RESULTS_UPLOAD_ME/asc_by_window_plot.png")

    plt.close()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""## Generate Table 1: Summary Statistics for Multi-Site Comparison""")
    return


@app.cell
def _(
    Path,
    analysis_filter_qc,
    afd_summary,
    cohort_with_cdiff_treatment,
    daily_asc_summary,
    dasc_overall,
    dot_antibiotic_level,
    dot_cohort_level,
    json,
    pl,
    site_name,
):
    print("Generating Table 1 summary statistics...")

    # ============================================================
    # DEMOGRAPHICS & BASELINE
    # ============================================================

    cohort_pl_t1 = pl.DataFrame(cohort_with_cdiff_treatment)

    t1_total_patients = len(cohort_pl_t1)

    # ============================================================
    # MISSINGNESS CALCULATIONS
    # ============================================================

    # Calculate null counts and percentages for all tracked variables
    # Demographics
    age_n_missing = cohort_pl_t1['age_at_admission'].is_null().sum() if 'age_at_admission' in cohort_pl_t1.columns else t1_total_patients
    age_pct_missing = (age_n_missing / t1_total_patients * 100) if t1_total_patients > 0 else 0

    sex_n_missing = cohort_pl_t1['sex_category'].is_null().sum() if 'sex_category' in cohort_pl_t1.columns else t1_total_patients
    sex_pct_missing = (sex_n_missing / t1_total_patients * 100) if t1_total_patients > 0 else 0

    race_n_missing = cohort_pl_t1['race_ethnicity'].is_null().sum() if 'race_ethnicity' in cohort_pl_t1.columns else t1_total_patients
    race_pct_missing = (race_n_missing / t1_total_patients * 100) if t1_total_patients > 0 else 0

    bmi_n_missing = cohort_pl_t1['bmi'].is_null().sum() if 'bmi' in cohort_pl_t1.columns else t1_total_patients
    bmi_pct_missing = (bmi_n_missing / t1_total_patients * 100) if t1_total_patients > 0 else 0

    # Vitals
    highest_temp_n_missing = cohort_pl_t1['highest_temperature'].is_null().sum() if 'highest_temperature' in cohort_pl_t1.columns else t1_total_patients
    highest_temp_pct_missing = (highest_temp_n_missing / t1_total_patients * 100) if t1_total_patients > 0 else 0

    lowest_temp_n_missing = cohort_pl_t1['lowest_temperature'].is_null().sum() if 'lowest_temperature' in cohort_pl_t1.columns else t1_total_patients
    lowest_temp_pct_missing = (lowest_temp_n_missing / t1_total_patients * 100) if t1_total_patients > 0 else 0

    lowest_map_n_missing = cohort_pl_t1['lowest_map'].is_null().sum() if 'lowest_map' in cohort_pl_t1.columns else t1_total_patients
    lowest_map_pct_missing = (lowest_map_n_missing / t1_total_patients * 100) if t1_total_patients > 0 else 0

    # Severity
    sofa_n_missing = cohort_pl_t1['sofa_total'].is_null().sum() if 'sofa_total' in cohort_pl_t1.columns else t1_total_patients
    sofa_pct_missing = (sofa_n_missing / t1_total_patients * 100) if t1_total_patients > 0 else 0

    # Comorbidity Scores
    elix_score_n_missing = cohort_pl_t1['elix_score'].is_null().sum() if 'elix_score' in cohort_pl_t1.columns else t1_total_patients
    elix_score_pct_missing = (elix_score_n_missing / t1_total_patients * 100) if t1_total_patients > 0 else 0

    cci_score_n_missing = cohort_pl_t1['cci_score'].is_null().sum() if 'cci_score' in cohort_pl_t1.columns else t1_total_patients
    cci_score_pct_missing = (cci_score_n_missing / t1_total_patients * 100) if t1_total_patients > 0 else 0

    chronic_pulm_n_missing = cohort_pl_t1['chronic_pulmonary_disease'].is_null().sum() if 'chronic_pulmonary_disease' in cohort_pl_t1.columns else t1_total_patients
    chronic_pulm_pct_missing = (chronic_pulm_n_missing / t1_total_patients * 100) if t1_total_patients > 0 else 0

    # Interventions
    vasopressor_n_missing = cohort_pl_t1['vasopressor_ever'].is_null().sum() if 'vasopressor_ever' in cohort_pl_t1.columns else t1_total_patients
    vasopressor_pct_missing = (vasopressor_n_missing / t1_total_patients * 100) if t1_total_patients > 0 else 0

    nippv_n_missing = cohort_pl_t1['NIPPV_ever'].is_null().sum() if 'NIPPV_ever' in cohort_pl_t1.columns else t1_total_patients
    nippv_pct_missing = (nippv_n_missing / t1_total_patients * 100) if t1_total_patients > 0 else 0

    hfno_n_missing = cohort_pl_t1['HFNO_ever'].is_null().sum() if 'HFNO_ever' in cohort_pl_t1.columns else t1_total_patients
    hfno_pct_missing = (hfno_n_missing / t1_total_patients * 100) if t1_total_patients > 0 else 0

    imv_n_missing = cohort_pl_t1['IMV_ever'].is_null().sum() if 'IMV_ever' in cohort_pl_t1.columns else t1_total_patients
    imv_pct_missing = (imv_n_missing / t1_total_patients * 100) if t1_total_patients > 0 else 0

    crrt_n_missing = cohort_pl_t1['crrt_ever'].is_null().sum() if 'crrt_ever' in cohort_pl_t1.columns else t1_total_patients
    crrt_pct_missing = (crrt_n_missing / t1_total_patients * 100) if t1_total_patients > 0 else 0

    # Labs
    wbc_n_missing = cohort_pl_t1['highest_wbc'].is_null().sum() if 'highest_wbc' in cohort_pl_t1.columns else t1_total_patients
    wbc_pct_missing = (wbc_n_missing / t1_total_patients * 100) if t1_total_patients > 0 else 0

    creatinine_n_missing = cohort_pl_t1['highest_creatinine'].is_null().sum() if 'highest_creatinine' in cohort_pl_t1.columns else t1_total_patients
    creatinine_pct_missing = (creatinine_n_missing / t1_total_patients * 100) if t1_total_patients > 0 else 0

    # Outcomes
    hospital_los_n_missing = cohort_pl_t1['hospital_los_days'].is_null().sum() if 'hospital_los_days' in cohort_pl_t1.columns else t1_total_patients
    hospital_los_pct_missing = (hospital_los_n_missing / t1_total_patients * 100) if t1_total_patients > 0 else 0

    icu_los_n_missing = cohort_pl_t1['icu_los_days'].is_null().sum() if 'icu_los_days' in cohort_pl_t1.columns else t1_total_patients
    icu_los_pct_missing = (icu_los_n_missing / t1_total_patients * 100) if t1_total_patients > 0 else 0

    inpatient_mortality_n_missing = cohort_pl_t1['inpatient_mortality'].is_null().sum() if 'inpatient_mortality' in cohort_pl_t1.columns else t1_total_patients
    inpatient_mortality_pct_missing = (inpatient_mortality_n_missing / t1_total_patients * 100) if t1_total_patients > 0 else 0

    icu_mortality_n_missing = cohort_pl_t1['icu_mortality'].is_null().sum() if 'icu_mortality' in cohort_pl_t1.columns else t1_total_patients
    icu_mortality_pct_missing = (icu_mortality_n_missing / t1_total_patients * 100) if t1_total_patients > 0 else 0

    # ============================================================



    # Calculate demographics
    t1_mean_age = cohort_pl_t1['age_at_admission'].mean() if 'age_at_admission' in cohort_pl_t1.columns else None
    t1_sd_age = cohort_pl_t1['age_at_admission'].std() if 'age_at_admission' in cohort_pl_t1.columns else None

    # BMI
    t1_mean_bmi = cohort_pl_t1['bmi'].mean() if 'bmi' in cohort_pl_t1.columns else None
    t1_sd_bmi = cohort_pl_t1['bmi'].std() if 'bmi' in cohort_pl_t1.columns else None

    # Sex
    t1_pct_female = None
    t1_n_female = None
    if 'sex_category' in cohort_pl_t1.columns:
        t1_n_female = cohort_pl_t1.filter(pl.col('sex_category') == 'Female').shape[0]
        t1_pct_female = (t1_n_female / t1_total_patients * 100)

    # Race/Ethnicity breakdown
    t1_race_ethnicity_counts = {}
    if 'race_ethnicity' in cohort_pl_t1.columns:
        race_groups = cohort_pl_t1.group_by('race_ethnicity').agg(pl.count().alias('n'))
        for t1_row in race_groups.iter_rows(named=True):
            t1_race_ethnicity_counts[t1_row['race_ethnicity']] = {
                'n': t1_row['n'],
                'pct': (t1_row['n'] / t1_total_patients * 100)
            }

    # ICU LOS
    t1_mean_icu_los = cohort_pl_t1['icu_los_days'].mean()
    t1_sd_icu_los = cohort_pl_t1['icu_los_days'].std()

    # Hospital LOS
    t1_mean_hospital_los = cohort_pl_t1['hospital_los_days'].mean()
    t1_sd_hospital_los = cohort_pl_t1['hospital_los_days'].std()

    # Clinical characteristics
    t1_mean_highest_temp = cohort_pl_t1['highest_temperature'].mean()
    t1_sd_highest_temp = cohort_pl_t1['highest_temperature'].std()

    t1_mean_lowest_temp = cohort_pl_t1['lowest_temperature'].mean()
    t1_sd_lowest_temp = cohort_pl_t1['lowest_temperature'].std()

    t1_mean_lowest_map = cohort_pl_t1['lowest_map'].mean()
    t1_sd_lowest_map = cohort_pl_t1['lowest_map'].std()

    t1_mean_highest_sofa = cohort_pl_t1['sofa_total'].mean()
    t1_sd_highest_sofa = cohort_pl_t1['sofa_total'].std()

    # Comorbidity Scores
    t1_mean_elix_score = cohort_pl_t1['elix_score'].mean() if 'elix_score' in cohort_pl_t1.columns else None
    t1_sd_elix_score = cohort_pl_t1['elix_score'].std() if 'elix_score' in cohort_pl_t1.columns else None

    t1_mean_cci_score = cohort_pl_t1['cci_score'].mean() if 'cci_score' in cohort_pl_t1.columns else None
    t1_sd_cci_score = cohort_pl_t1['cci_score'].std() if 'cci_score' in cohort_pl_t1.columns else None

    t1_chronic_pulm_n = None
    t1_chronic_pulm_pct = None
    if 'chronic_pulmonary_disease' in cohort_pl_t1.columns:
        t1_chronic_pulm_n = cohort_pl_t1.filter(pl.col('chronic_pulmonary_disease') == 1).shape[0]
        t1_chronic_pulm_pct = (t1_chronic_pulm_n / t1_total_patients * 100)

    # Interventions (n, %)
    t1_vasopressor_ever_n = cohort_pl_t1['vasopressor_ever'].sum()
    t1_vasopressor_ever_pct = (t1_vasopressor_ever_n / t1_total_patients * 100)

    t1_nippv_ever_n = cohort_pl_t1['NIPPV_ever'].sum()
    t1_nippv_ever_pct = (t1_nippv_ever_n / t1_total_patients * 100)

    t1_hfno_ever_n = cohort_pl_t1['HFNO_ever'].sum()
    t1_hfno_ever_pct = (t1_hfno_ever_n / t1_total_patients * 100)

    t1_imv_ever_n = cohort_pl_t1['IMV_ever'].sum()
    t1_imv_ever_pct = (t1_imv_ever_n / t1_total_patients * 100)

    t1_crrt_ever_n = cohort_pl_t1['crrt_ever'].sum() if 'crrt_ever' in cohort_pl_t1.columns else 0
    t1_crrt_ever_pct = (t1_crrt_ever_n / t1_total_patients * 100) if t1_total_patients > 0 else 0

    # Labs
    t1_mean_highest_wbc = cohort_pl_t1['highest_wbc'].mean()
    t1_sd_highest_wbc = cohort_pl_t1['highest_wbc'].std()

    t1_mean_highest_cr = cohort_pl_t1['highest_creatinine'].mean()
    t1_sd_highest_cr = cohort_pl_t1['highest_creatinine'].std()

    # Outcomes
    t1_inpatient_mortality_n = cohort_pl_t1['inpatient_mortality'].sum()
    t1_inpatient_mortality_pct = (t1_inpatient_mortality_n / t1_total_patients * 100)

    t1_icu_mortality_n = cohort_pl_t1['icu_mortality'].sum()
    t1_icu_mortality_pct = (t1_icu_mortality_n / t1_total_patients * 100)

    # ============================================================
    # ANTIBIOTIC METRICS
    # ============================================================

    # Top 15 antibiotics by DOT per 1000 PD
    t1_top_antibiotics = (
        dot_antibiotic_level
        .sort('dot_per_1000_pd', descending=True)
        .head(15)
        .select(['antibiotic', 'dot_per_1000_pd'])
    )

    # Overall DOT per 1000 PD
    t1_overall_dot_per_1000_pd = dot_cohort_level.filter(
        pl.col('metric') == 'Overall DOT per 1000 PD'
    )['value'][0]

    # Daily DASC scores (hospital days 1-10)
    t1_daily_asc_dict = {}
    for t1_row in daily_asc_summary.iter_rows(named=True):
        t1_day = int(t1_row['hospital_day'])
        t1_daily_asc_dict[f'day_{t1_day}_mean'] = float(t1_row['mean_asc'])
        t1_daily_asc_dict[f'day_{t1_day}_sd'] = float(t1_row['sd_asc'])

    # DASC per 1000 PD
    t1_dasc_per_1000_pd = dasc_overall.filter(
        pl.col('metric') == 'DASC per 1000 PD'
    )['value'][0]

    # AFD metrics
    t1_afd_mean_rate = afd_summary.filter(pl.col('metric') == 'mean_afd_rate')['value'][0]
    t1_afd_sd_rate = afd_summary.filter(pl.col('metric') == 'std_afd_rate')['value'][0]
    t1_afd_mean_pct = t1_afd_mean_rate * 100  # Convert to percentage

    # Total patient-days
    t1_total_patient_days = dot_cohort_level.filter(
        pl.col('metric') == 'Total PD'
    )['value'][0]

    # ============================================================
    # BUILD TABLE 1 STRUCTURE (JSON)
    # ============================================================

    t1_table1_data = {
        "site_id": site_name,
        "analysis_filter": analysis_filter_qc,
        "demographics": {
            "total_patients": int(t1_total_patients),
            "age_mean": float(t1_mean_age) if t1_mean_age is not None else "NOT_AVAILABLE",
            "age_sd": float(t1_sd_age) if t1_sd_age is not None else "NOT_AVAILABLE",
            "bmi_mean": float(t1_mean_bmi) if t1_mean_bmi is not None else "NOT_AVAILABLE",
            "bmi_sd": float(t1_sd_bmi) if t1_sd_bmi is not None else "NOT_AVAILABLE",
            "sex_female_n": int(t1_n_female) if t1_n_female is not None else "NOT_AVAILABLE",
            "sex_female_pct": float(t1_pct_female) if t1_pct_female is not None else "NOT_AVAILABLE",
            "race_ethnicity": t1_race_ethnicity_counts,
            "icu_los_mean_days": float(t1_mean_icu_los),
            "icu_los_sd_days": float(t1_sd_icu_los),
            "hospital_los_mean_days": float(t1_mean_hospital_los),
            "hospital_los_sd_days": float(t1_sd_hospital_los)
        },
        "clinical_characteristics": {
            "highest_temperature_mean": float(t1_mean_highest_temp),
            "highest_temperature_sd": float(t1_sd_highest_temp),
            "lowest_temperature_mean": float(t1_mean_lowest_temp),
            "lowest_temperature_sd": float(t1_sd_lowest_temp),
            "lowest_map_mean": float(t1_mean_lowest_map),
            "lowest_map_sd": float(t1_sd_lowest_map),
            "highest_sofa_mean": float(t1_mean_highest_sofa),
            "highest_sofa_sd": float(t1_sd_highest_sofa),
            "elixhauser_score_mean": float(t1_mean_elix_score) if t1_mean_elix_score is not None else "NOT_AVAILABLE",
            "elixhauser_score_sd": float(t1_sd_elix_score) if t1_sd_elix_score is not None else "NOT_AVAILABLE",
            "cci_score_mean": float(t1_mean_cci_score) if t1_mean_cci_score is not None else "NOT_AVAILABLE",
            "cci_score_sd": float(t1_sd_cci_score) if t1_sd_cci_score is not None else "NOT_AVAILABLE",
            "chronic_pulmonary_disease_n": int(t1_chronic_pulm_n) if t1_chronic_pulm_n is not None else "NOT_AVAILABLE",
            "chronic_pulmonary_disease_pct": float(t1_chronic_pulm_pct) if t1_chronic_pulm_pct is not None else "NOT_AVAILABLE",
            "vasopressor_ever_n": int(t1_vasopressor_ever_n),
            "vasopressor_ever_pct": float(t1_vasopressor_ever_pct),
            "nippv_ever_n": int(t1_nippv_ever_n),
            "nippv_ever_pct": float(t1_nippv_ever_pct),
            "hfno_ever_n": int(t1_hfno_ever_n),
            "hfno_ever_pct": float(t1_hfno_ever_pct),
            "imv_ever_n": int(t1_imv_ever_n),
            "imv_ever_pct": float(t1_imv_ever_pct),
            "crrt_ever_n": int(t1_crrt_ever_n),
            "crrt_ever_pct": float(t1_crrt_ever_pct),
            "highest_wbc_mean": float(t1_mean_highest_wbc),
            "highest_wbc_sd": float(t1_sd_highest_wbc),
            "highest_creatinine_mean": float(t1_mean_highest_cr),
            "highest_creatinine_sd": float(t1_sd_highest_cr)
        },
        "antibiotic_metrics": {
            "top_antibiotics_dot_per_1000_pd": {
                t1_row['antibiotic']: float(t1_row['dot_per_1000_pd'])
                for t1_row in t1_top_antibiotics.iter_rows(named=True)
            },
            "overall_dot_per_1000_pd": float(t1_overall_dot_per_1000_pd),
            "daily_asc_scores": t1_daily_asc_dict,
            "dasc_per_1000_pd": float(t1_dasc_per_1000_pd),
            "afd_mean_rate": float(t1_afd_mean_rate),
            "afd_sd_rate": float(t1_afd_sd_rate),
            "afd_mean_pct_of_patient_calendar_days": float(t1_afd_mean_pct)
        },
        "outcomes": {
            "total_patient_days": int(t1_total_patient_days),
            "hospital_los_mean_days": float(t1_mean_hospital_los),
            "hospital_los_sd_days": float(t1_sd_hospital_los),
            "icu_los_mean_days": float(t1_mean_icu_los),
            "icu_los_sd_days": float(t1_sd_icu_los),
            "inpatient_mortality_n": int(t1_inpatient_mortality_n),
            "inpatient_mortality_pct": float(t1_inpatient_mortality_pct),
            "icu_mortality_n": int(t1_icu_mortality_n),
            "icu_mortality_pct": float(t1_icu_mortality_pct)
        },
        "missingness": {
            "age_at_admission": {
                "n_missing": int(age_n_missing),
                "pct_missing": float(age_pct_missing)
            },
            "sex_category": {
                "n_missing": int(sex_n_missing),
                "pct_missing": float(sex_pct_missing)
            },
            "race_ethnicity": {
                "n_missing": int(race_n_missing),
                "pct_missing": float(race_pct_missing)
            },
            "bmi": {
                "n_missing": int(bmi_n_missing),
                "pct_missing": float(bmi_pct_missing)
            },
            "highest_temperature": {
                "n_missing": int(highest_temp_n_missing),
                "pct_missing": float(highest_temp_pct_missing)
            },
            "lowest_temperature": {
                "n_missing": int(lowest_temp_n_missing),
                "pct_missing": float(lowest_temp_pct_missing)
            },
            "lowest_map": {
                "n_missing": int(lowest_map_n_missing),
                "pct_missing": float(lowest_map_pct_missing)
            },
            "sofa_total": {
                "n_missing": int(sofa_n_missing),
                "pct_missing": float(sofa_pct_missing)
            },
            "elix_score": {
                "n_missing": int(elix_score_n_missing),
                "pct_missing": float(elix_score_pct_missing)
            },
            "cci_score": {
                "n_missing": int(cci_score_n_missing),
                "pct_missing": float(cci_score_pct_missing)
            },
            "chronic_pulmonary_disease": {
                "n_missing": int(chronic_pulm_n_missing),
                "pct_missing": float(chronic_pulm_pct_missing)
            },
            "vasopressor_ever": {
                "n_missing": int(vasopressor_n_missing),
                "pct_missing": float(vasopressor_pct_missing)
            },
            "NIPPV_ever": {
                "n_missing": int(nippv_n_missing),
                "pct_missing": float(nippv_pct_missing)
            },
            "HFNO_ever": {
                "n_missing": int(hfno_n_missing),
                "pct_missing": float(hfno_pct_missing)
            },
            "IMV_ever": {
                "n_missing": int(imv_n_missing),
                "pct_missing": float(imv_pct_missing)
            },
            "crrt_ever": {
                "n_missing": int(crrt_n_missing),
                "pct_missing": float(crrt_pct_missing)
            },
            "highest_wbc": {
                "n_missing": int(wbc_n_missing),
                "pct_missing": float(wbc_pct_missing)
            },
            "highest_creatinine": {
                "n_missing": int(creatinine_n_missing),
                "pct_missing": float(creatinine_pct_missing)
            },
            "hospital_los_days": {
                "n_missing": int(hospital_los_n_missing),
                "pct_missing": float(hospital_los_pct_missing)
            },
            "icu_los_days": {
                "n_missing": int(icu_los_n_missing),
                "pct_missing": float(icu_los_pct_missing)
            },
            "inpatient_mortality": {
                "n_missing": int(inpatient_mortality_n_missing),
                "pct_missing": float(inpatient_mortality_pct_missing)
            },
            "icu_mortality": {
                "n_missing": int(icu_mortality_n_missing),
                "pct_missing": float(icu_mortality_pct_missing)
            }
        }
    }

    # ============================================================
    # SAVE AS JSON (for aggregation)
    # ============================================================

    t1_json_path = Path('RESULTS_UPLOAD_ME') / 'table1_summary.json'
    with open(t1_json_path, 'w') as json_file:
        json.dump(t1_table1_data, json_file, indent=2)

    print(f"\nSaved JSON: {t1_json_path}")

    # ============================================================
    # BUILD TABLE 1 AS CSV (for viewing)
    # ============================================================

    t1_table1_rows = []

    # Demographics section
    t1_table1_rows.append({'Category': 'DEMOGRAPHICS', 'Variable': '', 'Value': '', 'n_missing': '', 'Notes': ''})
    t1_table1_rows.append({'Category': 'Demographics', 'Variable': 'N (total patients)', 'Value': str(t1_total_patients), 'n_missing': '', 'Notes': ''})

    if t1_mean_age is not None:
        t1_table1_rows.append({'Category': 'Demographics', 'Variable': 'Age (mean, SD)',
                           'Value': f"{t1_mean_age:.1f} ± {t1_sd_age:.1f}", 'n_missing': str(age_n_missing), 'Notes': ''})
    else:
        t1_table1_rows.append({'Category': 'Demographics', 'Variable': 'Age (mean, SD)',
                           'Value': 'NOT AVAILABLE', 'n_missing': str(age_n_missing), 'Notes': ''})

    if t1_n_female is not None:
        t1_table1_rows.append({'Category': 'Demographics', 'Variable': 'Sex, female (n, %)',
                           'Value': f"{t1_n_female} ({t1_pct_female:.1f}%)", 'n_missing': str(sex_n_missing), 'Notes': ''})

    # BMI
    if t1_mean_bmi is not None:
        t1_table1_rows.append({'Category': 'Demographics', 'Variable': 'BMI (first value in hospitalization, mean SD)',
                           'Value': f"{t1_mean_bmi:.1f} ± {t1_sd_bmi:.1f}", 'n_missing': str(bmi_n_missing), 'Notes': ''})
    else:
        t1_table1_rows.append({'Category': 'Demographics', 'Variable': 'BMI (first value in hospitalization, mean SD)',
                           'Value': 'NOT AVAILABLE', 'n_missing': str(bmi_n_missing), 'Notes': ''})

    # Race/Ethnicity
    if t1_race_ethnicity_counts:
        t1_table1_rows.append({'Category': 'Demographics', 'Variable': 'Race ethnicity, n %', 'Value': '', 'n_missing': str(race_n_missing), 'Notes': ''})
        for t1_race_cat in ['Hispanic', 'Non-Hispanic White', 'Non-Hispanic Black', 'Non-Hispanic Asian', 'Other', 'Not Reported']:
            if t1_race_cat in t1_race_ethnicity_counts:
                t1_n = t1_race_ethnicity_counts[t1_race_cat]['n']
                t1_pct = t1_race_ethnicity_counts[t1_race_cat]['pct']
                t1_table1_rows.append({'Category': 'Demographics', 'Variable': f'  {t1_race_cat}',
                                   'Value': f"{t1_n} ({t1_pct:.1f}%)", 'n_missing': '', 'Notes': ''})
            else:
                t1_table1_rows.append({'Category': 'Demographics', 'Variable': f'  {t1_race_cat}',
                                   'Value': '0 (0.0%)', 'n_missing': '', 'Notes': ''})

    # Clinical characteristics section
    t1_table1_rows.append({'Category': '', 'Variable': '', 'Value': '', 'n_missing': '', 'Notes': ''})
    t1_table1_rows.append({'Category': 'CLINICAL CHARACTERISTICS', 'Variable': '', 'Value': '', 'n_missing': '', 'Notes': ''})

    t1_table1_rows.append({'Category': 'Vitals', 'Variable': 'Highest temperature (mean, SD)',
                       'Value': f"{t1_mean_highest_temp:.1f} ± {t1_sd_highest_temp:.1f}", 'n_missing': str(highest_temp_n_missing), 'Notes': ''})
    t1_table1_rows.append({'Category': 'Vitals', 'Variable': 'Lowest temperature (mean, SD)',
                       'Value': f"{t1_mean_lowest_temp:.1f} ± {t1_sd_lowest_temp:.1f}", 'n_missing': str(lowest_temp_n_missing), 'Notes': ''})
    t1_table1_rows.append({'Category': 'Vitals', 'Variable': 'Lowest mean arterial pressure (mean, SD)',
                       'Value': f"{t1_mean_lowest_map:.1f} ± {t1_sd_lowest_map:.1f}", 'n_missing': str(lowest_map_n_missing), 'Notes': ''})

    t1_table1_rows.append({'Category': 'Severity', 'Variable': 'Highest SOFA score in 1st 24 hours (mean, SD)',
                       'Value': f"{t1_mean_highest_sofa:.1f} ± {t1_sd_highest_sofa:.1f}", 'n_missing': str(sofa_n_missing), 'Notes': ''})

    # Comorbidity Scores
    if t1_mean_elix_score is not None:
        t1_table1_rows.append({'Category': 'Comorbidity', 'Variable': 'Elixhauser Score (mean, SD)',
                           'Value': f"{t1_mean_elix_score:.1f} ± {t1_sd_elix_score:.1f}", 'n_missing': str(elix_score_n_missing), 'Notes': ''})
    else:
        t1_table1_rows.append({'Category': 'Comorbidity', 'Variable': 'Elixhauser Score (mean, SD)',
                           'Value': 'NOT AVAILABLE', 'n_missing': str(elix_score_n_missing), 'Notes': ''})

    if t1_mean_cci_score is not None:
        t1_table1_rows.append({'Category': 'Comorbidity', 'Variable': 'CCI Score (mean, SD)',
                           'Value': f"{t1_mean_cci_score:.1f} ± {t1_sd_cci_score:.1f}", 'n_missing': str(cci_score_n_missing), 'Notes': ''})
    else:
        t1_table1_rows.append({'Category': 'Comorbidity', 'Variable': 'CCI Score (mean, SD)',
                           'Value': 'NOT AVAILABLE', 'n_missing': str(cci_score_n_missing), 'Notes': ''})

    if t1_chronic_pulm_n is not None:
        t1_table1_rows.append({'Category': 'Comorbidity', 'Variable': 'Chronic Pulmonary Disease (n, %)',
                           'Value': f"{t1_chronic_pulm_n} ({t1_chronic_pulm_pct:.1f}%)", 'n_missing': str(chronic_pulm_n_missing), 'Notes': ''})
    else:
        t1_table1_rows.append({'Category': 'Comorbidity', 'Variable': 'Chronic Pulmonary Disease (n, %)',
                           'Value': 'NOT AVAILABLE', 'n_missing': str(chronic_pulm_n_missing), 'Notes': ''})

    t1_table1_rows.append({'Category': 'Interventions', 'Variable': 'Vasopressor_ever (n, %)',
                       'Value': f"{t1_vasopressor_ever_n} ({t1_vasopressor_ever_pct:.1f}%)", 'n_missing': str(vasopressor_n_missing), 'Notes': ''})
    t1_table1_rows.append({'Category': 'Interventions', 'Variable': 'NIPPV_ever (n, %)',
                       'Value': f"{t1_nippv_ever_n} ({t1_nippv_ever_pct:.1f}%)", 'n_missing': str(nippv_n_missing), 'Notes': ''})
    t1_table1_rows.append({'Category': 'Interventions', 'Variable': 'HFNO_ever (n, %)',
                       'Value': f"{t1_hfno_ever_n} ({t1_hfno_ever_pct:.1f}%)", 'n_missing': str(hfno_n_missing), 'Notes': ''})
    t1_table1_rows.append({'Category': 'Interventions', 'Variable': 'IMV_ever (n, %)',
                       'Value': f"{t1_imv_ever_n} ({t1_imv_ever_pct:.1f}%)", 'n_missing': str(imv_n_missing), 'Notes': ''})
    t1_table1_rows.append({'Category': 'Interventions', 'Variable': 'CRRT_ever (n, %)',
                       'Value': f"{t1_crrt_ever_n} ({t1_crrt_ever_pct:.1f}%)", 'n_missing': str(crrt_n_missing), 'Notes': ''})

    t1_table1_rows.append({'Category': 'Labs', 'Variable': 'Highest WBC (mean, sd)',
                       'Value': f"{t1_mean_highest_wbc:.1f} ± {t1_sd_highest_wbc:.1f}", 'n_missing': str(wbc_n_missing), 'Notes': ''})
    t1_table1_rows.append({'Category': 'Labs', 'Variable': 'Highest_Cr (mean, sd)',
                       'Value': f"{t1_mean_highest_cr:.2f} ± {t1_sd_highest_cr:.2f}", 'n_missing': str(creatinine_n_missing), 'Notes': ''})

    # Antibiotic metrics section
    t1_table1_rows.append({'Category': '', 'Variable': '', 'Value': '', 'n_missing': '', 'Notes': ''})
    t1_table1_rows.append({'Category': 'ANTIBIOTIC METRICS', 'Variable': '', 'Value': '', 'n_missing': '', 'Notes': ''})

    t1_table1_rows.append({'Category': 'Antibiotics', 'Variable': 'Common antibiotics prescribed (DOT per 1000 PD)',
                       'Value': '', 'n_missing': '', 'Notes': 'Top 15'})

    for t1_row in t1_top_antibiotics.iter_rows(named=True):
        t1_table1_rows.append({'Category': 'Antibiotics',
                           'Variable': f"  {t1_row['antibiotic']}",
                           'Value': f"{t1_row['dot_per_1000_pd']:.2f}",
                           'n_missing': '',
                           'Notes': ''})

    t1_table1_rows.append({'Category': 'Antibiotics', 'Variable': 'DOT per 1000 patient days (all antibiotics in excel)',
                       'Value': f"{t1_overall_dot_per_1000_pd:.2f}", 'n_missing': '', 'Notes': ''})

    t1_table1_rows.append({'Category': 'ASC Scores', 'Variable': 'Antibiotic Spectrum Scores (mean, SD per day)',
                       'Value': '', 'n_missing': '', 'Notes': ''})

    for t1_day in range(1, 11):  # Hospital days 1-10
        t1_mean_key = f'day_{t1_day}_mean'
        t1_sd_key = f'day_{t1_day}_sd'
        if t1_mean_key in t1_daily_asc_dict:
            t1_table1_rows.append({'Category': 'ASC Scores',
                               'Variable': f"  Day {t1_day} ASC score",
                               'Value': f"{t1_daily_asc_dict[t1_mean_key]:.2f} ± {t1_daily_asc_dict[t1_sd_key]:.2f}",
                               'n_missing': '',
                               'Notes': ''})

    t1_table1_rows.append({'Category': 'ASC Scores', 'Variable': 'DASC (days of ASC) per 1000 PD',
                       'Value': f"{t1_dasc_per_1000_pd:.2f}", 'n_missing': '', 'Notes': ''})

    t1_table1_rows.append({'Category': 'AFD', 'Variable': 'Antibiotic-Free Days (mean % of hospital calendar days)',
                       'Value': f"{t1_afd_mean_pct:.1f}%", 'n_missing': '', 'Notes': ''})
    t1_table1_rows.append({'Category': 'AFD', 'Variable': 'AFD rate (mean ± SD)',
                       'Value': f"{t1_afd_mean_rate:.3f} ± {t1_afd_sd_rate:.3f}", 'n_missing': '', 'Notes': ''})

    # Outcomes section
    t1_table1_rows.append({'Category': '', 'Variable': '', 'Value': '', 'n_missing': '', 'Notes': ''})
    t1_table1_rows.append({'Category': 'OUTCOMES', 'Variable': '', 'Value': '', 'n_missing': '', 'Notes': ''})
    t1_table1_rows.append({'Category': 'Outcomes', 'Variable': 'Total patient-days',
                       'Value': f"{int(t1_total_patient_days):,}", 'n_missing': '', 'Notes': ''})
    t1_table1_rows.append({'Category': 'Outcomes', 'Variable': 'Hospital LOS (mean, SD) days',
                       'Value': f"{t1_mean_hospital_los:.1f} ± {t1_sd_hospital_los:.1f}", 'n_missing': str(hospital_los_n_missing), 'Notes': ''})
    t1_table1_rows.append({'Category': 'Outcomes', 'Variable': 'ICU LOS of index (mean, SD) days',
                       'Value': f"{t1_mean_icu_los:.1f} ± {t1_sd_icu_los:.1f}", 'n_missing': str(icu_los_n_missing), 'Notes': ''})
    t1_table1_rows.append({'Category': 'Outcomes', 'Variable': 'Inpatient mortality (n, %)',
                       'Value': f"{t1_inpatient_mortality_n} ({t1_inpatient_mortality_pct:.1f}%)", 'n_missing': str(inpatient_mortality_n_missing), 'Notes': ''})
    t1_table1_rows.append({'Category': 'Outcomes', 'Variable': 'ICU mortality (n, %)',
                       'Value': f"{t1_icu_mortality_n} ({t1_icu_mortality_pct:.1f}%)", 'n_missing': str(icu_mortality_n_missing), 'Notes': ''})

    # Convert to DataFrame and save
    t1_table1_df = pl.DataFrame(t1_table1_rows)

    t1_csv_path = Path('RESULTS_UPLOAD_ME') / 'table1_summary.csv'
    t1_table1_df.write_csv(t1_csv_path)

    print(f"Saved CSV: {t1_csv_path}")
    print(f"\n=== Table 1 Summary ===")
    print(f"Total patients: {t1_total_patients:,}")
    print(f"Total patient-days: {int(t1_total_patient_days):,}")
    print(f"Top antibiotic: {t1_top_antibiotics['antibiotic'][0]} (DOT per 1000 PD: {t1_top_antibiotics['dot_per_1000_pd'][0]:.2f})")
    print(f"\nTable 1 generation complete!")
    return


if __name__ == "__main__":
    app.run()
