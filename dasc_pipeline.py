"""Calendar-day antibiotic input construction and DASC regimen processing.

The cohort definition lives in ``code/01_cohort.py``. This module deliberately
contains no cohort inclusion/exclusion logic. It operates from hospital
admission through hospital discharge and uses calendar dates, never rolling
24-hour windows.

The carry-forward and suppression rules follow ``Antibiotic Spectrum/DASC
Antibiotic-Regimen Transition.txt`` and its worked examples.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype


DEFAULT_REFERENCE_PATH = Path("Antibiotic Spectrum/carry_forward_dosing.csv")

# New nonexempt antibiotics trigger the sustained-initiation/discontinuation
# rules. These agents do not trigger suppression and are not suppressed while
# their own carry-forward windows remain active.
EXEMPT_ANTIBIOTICS = {
    "amikacin",
    "gentamicin",
    "plazomicin",
    "tobramycin",
    "dalbavancin",
    "oritavancin",
    "telavancin",
    "vancomycin",
    "daptomycin",
    "doxycycline",
    "linezolid",
    "azithromycin",
}

CATEGORY_ALIASES = {
    "Amikacin/amikacin liposomal": "amikacin",
    "Sulfamethoxazole-trimethoprim": "trimethoprim_sulfamethoxazole",
    "Vancomycin IV": "vancomycin",
    "Colistimethate (colistin)": "colistin",
    "Imipenem-cilastatin-relebactam": "imipenem_relebactam",
    "Imipenem-cilastatin": "imipenem",
    "Penicillin G/V": "penicillin",
    # The older spectrum-scoring CSV contains a typo (ticaricillin). CLIF uses
    # the correctly spelled category below.
    "Ticarcillin-clavulanate": "ticarcillin_clavulanate",
}

# Continuous CrCl interpretations of the integer-looking labels in the source
# CSV. Bounds are explicit so 30.5, 39.5, 50, etc. cannot fall between bands.
CRCL_BANDS = {
    "CrCl >50 mL/min": (50, False, np.inf, True),
    "CrCl 31-50 mL/min": (30, False, 50, True),
    "CrCl 10-30 mL/min": (10, True, 30, True),
    "CrCl < 10 mL/min": (-np.inf, True, 10, False),
    "CrCl >60 mL/min": (60, False, np.inf, True),
    "CrCl 40-59 mL/min": (40, True, 60, True),
    "CrCl 20-39 mL/min": (20, True, 40, False),
    "CrCl < 20 mL/min": (-np.inf, True, 20, False),
    "CrCl 30-59 mL/min": (30, True, 60, True),
    "CrCl 15-29 mL/min": (15, True, 30, False),
    "CrCl < 15 mL/min": (-np.inf, True, 15, False),
}

RRT_MODES = ("cvvhd", "avvh", "cvvh", "scuf", "ihd")
NO_ADT_COVERAGE = "no_adt_coverage"


def get_location_columns(daily: pd.DataFrame) -> list[str]:
    """Return ordered wide ADT location columns, independent of observed maximum."""
    numbered = []
    for column in daily.columns:
        match = re.fullmatch(r"location_(\d+)", column)
        if match:
            numbered.append((int(match.group(1)), column))
    return [column for _, column in sorted(numbered)]


def location_filter_options(daily: pd.DataFrame) -> list[str]:
    """Sorted location categories plus an explicit no-ADT-coverage option."""
    columns = get_location_columns(daily)
    values = set()
    if columns:
        values.update(
            daily[columns]
            .stack()
            .dropna()
            .astype(str)
            .str.strip()
            .loc[lambda values: values.ne("")]
            .unique()
            .tolist()
        )
    options = sorted(values)
    if "n_locations" in daily.columns and daily["n_locations"].eq(0).any():
        options.append(NO_ADT_COVERAGE)
    return options


def filter_daily_by_location(
    daily: pd.DataFrame,
    selected_locations: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Select patient-days containing any selected category in any position.

    Empty selection means all days. A maximum of one row per encounter/date is
    retained even when several positions or selected categories match.
    """
    selected = list(selected_locations or [])
    if not selected:
        return daily.copy()
    columns = get_location_columns(daily)
    unknown = {"n_locations"}.union(columns) - set(daily.columns)
    if unknown:
        raise ValueError(f"Daily data is missing ADT location columns: {sorted(unknown)}")
    valid_options = set(location_filter_options(daily))
    invalid = set(selected) - valid_options
    if invalid:
        raise ValueError(f"Unknown ADT location filter values: {sorted(invalid)}")

    mask = pd.Series(False, index=daily.index)
    category_selection = [value for value in selected if value != NO_ADT_COVERAGE]
    if category_selection and columns:
        mask |= daily[columns].isin(category_selection).any(axis=1)
    if NO_ADT_COVERAGE in selected:
        mask |= daily["n_locations"].eq(0)
    return daily.loc[mask].copy()


def build_first_icu_stay_days(
    daily: pd.DataFrame,
    max_icu_days: int = 14,
) -> pd.DataFrame:
    """Select contiguous ICU calendar dates from each encounter's first ICU day.

    ICU day 1 is the calendar date of ``first_icu_start_dttm``. A date qualifies
    when ``icu`` appears in any ordered ADT location column. Selection stops at
    the first following date without ICU, at the end date of the first ICU stay,
    or after ``max_icu_days``. Later ICU readmissions are not restarted.
    """
    if max_icu_days < 1:
        raise ValueError("max_icu_days must be at least 1")
    required = [
        "hospitalization_id",
        "calendar_date",
        "first_icu_start_dttm",
        "first_icu_end_dttm",
    ]
    _require_columns(daily, required, "daily")
    location_columns = get_location_columns(daily)
    if not location_columns:
        raise ValueError("daily must contain ordered location_N ADT columns")

    working = daily.copy().reset_index(drop=True)
    working["hospitalization_id"] = _string_ids(working["hospitalization_id"])
    if working["hospitalization_id"].isna().any():
        raise ValueError("daily contains null hospitalization IDs")
    working["calendar_date"] = _naive_datetime(working["calendar_date"]).dt.normalize()
    working["first_icu_start_dttm"] = _naive_datetime(
        working["first_icu_start_dttm"]
    )
    working["first_icu_end_dttm"] = _naive_datetime(
        working["first_icu_end_dttm"]
    )
    if working[
        ["calendar_date", "first_icu_start_dttm", "first_icu_end_dttm"]
    ].isna().any().any():
        raise ValueError("daily contains missing calendar or first-ICU timestamps")
    keys = ["hospitalization_id", "calendar_date"]
    if working.duplicated(keys).any():
        raise ValueError("daily contains duplicate hospitalization/calendar-date rows")

    rows = []
    for hospitalization_id, group in working.groupby(
        "hospitalization_id", sort=False
    ):
        starts = group["first_icu_start_dttm"].drop_duplicates()
        ends = group["first_icu_end_dttm"].drop_duplicates()
        if len(starts) != 1 or len(ends) != 1:
            raise ValueError(
                f"Encounter {hospitalization_id} has inconsistent first-ICU bounds"
            )
        start_date = starts.iloc[0].normalize()
        end_date = ends.iloc[0].normalize()
        if end_date < start_date:
            raise ValueError(
                f"Encounter {hospitalization_id} has backward first-ICU bounds"
            )

        dates = group.set_index("calendar_date", drop=False)
        if start_date not in dates.index:
            raise ValueError(
                f"Encounter {hospitalization_id} is missing its first ICU calendar date"
            )
        start_row = dates.loc[start_date]
        start_has_icu = (
            start_row[location_columns]
            .astype("string")
            .str.strip()
            .str.lower()
            .eq("icu")
            .any()
        )
        if not start_has_icu:
            raise ValueError(
                f"Encounter {hospitalization_id} first ICU date has no ICU ADT location"
            )

        for day_number in range(1, max_icu_days + 1):
            calendar_date = start_date + pd.Timedelta(days=day_number - 1)
            if calendar_date > end_date or calendar_date not in dates.index:
                break
            row = dates.loc[calendar_date]
            has_icu = (
                row[location_columns]
                .astype("string")
                .str.strip()
                .str.lower()
                .eq("icu")
                .any()
            )
            if not has_icu:
                break
            selected = row.copy()
            selected["icu_day"] = day_number
            rows.append(selected)

    if not rows:
        result = working.iloc[0:0].copy()
        result["icu_day"] = pd.Series(dtype="int32")
        return result
    result = pd.DataFrame(rows).reset_index(drop=True)
    result["icu_day"] = result["icu_day"].astype("int32")
    return result


def _med_category(antibiotic: str) -> str:
    if antibiotic in CATEGORY_ALIASES:
        return CATEGORY_ALIASES[antibiotic]
    return re.sub(r"[^a-z0-9]+", "_", antibiotic.lower()).strip("_")


def load_dasc_reference(path: str | Path = DEFAULT_REFERENCE_PATH) -> pd.DataFrame:
    """Read the three-section carry-forward CSV into one long reference table.

    Missing CFD cells are retained as an explicit conservative one-day fallback
    (administration day only), marked by ``cfd_missing=True``. They are never
    silently treated as multi-day coverage.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"DASC carry-forward reference not found: {path}")

    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))

    records: list[dict] = []
    current_headers: list[str] | None = None

    for line_number, row in enumerate(rows, start=1):
        if len(row) > 9 and row[1] == "antibiotic" and row[2] == "asc_score":
            current_headers = row[4:10]
            unknown = [h for h in current_headers[:4] if h not in CRCL_BANDS]
            if unknown:
                raise ValueError(
                    f"Unrecognized CrCl headers at {path}:{line_number}: {unknown}"
                )
            continue

        if current_headers is None or len(row) < 12 or not row[1].strip():
            continue
        if row[1] == "antibiotic":
            continue

        antibiotic = row[1].strip()
        asc_score = float(row[2])
        med_category = _med_category(antibiotic)

        for offset, source_band in enumerate(current_headers):
            raw_value = row[4 + offset].strip()
            cfd_missing = raw_value == ""
            cfd_days = 1 if cfd_missing else int(float(raw_value))
            if cfd_days < 1:
                raise ValueError(
                    f"CFD must be at least one day: {path}:{line_number} {antibiotic}"
                )

            if offset < 4:
                lower, lower_inclusive, upper, upper_inclusive = CRCL_BANDS[source_band]
                renal_rule = "crcl"
                band_order = offset
            else:
                lower = lower_inclusive = upper = upper_inclusive = np.nan
                renal_rule = "anephric" if offset == 4 else "cvvhd"
                band_order = np.nan

            records.append(
                {
                    "med_category": med_category,
                    "antibiotic": antibiotic,
                    "antibiotic_class": row[0].strip(),
                    "asc_score": asc_score,
                    "route": row[3].strip(),
                    "renal_rule": renal_rule,
                    "source_band": source_band,
                    "band_order": band_order,
                    "crcl_lower": lower,
                    "crcl_lower_inclusive": lower_inclusive,
                    "crcl_upper": upper,
                    "crcl_upper_inclusive": upper_inclusive,
                    "cfd_days": cfd_days,
                    "cfd_missing": cfd_missing,
                    "notes": row[11].strip(),
                    "source_line": line_number,
                }
            )

    reference = pd.DataFrame.from_records(records)
    metadata = get_antibiotic_metadata(reference)
    if len(metadata) != 76:
        raise ValueError(
            f"Expected 76 antibiotics in {path}; found {len(metadata)}. "
            "The reference must be validated before running DASC."
        )
    if metadata["med_category"].duplicated().any():
        duplicates = metadata.loc[
            metadata["med_category"].duplicated(keep=False), "med_category"
        ].tolist()
        raise ValueError(f"Duplicate CLIF antibiotic mappings: {duplicates}")
    counts = reference.groupby("med_category").size()
    if not counts.eq(6).all():
        bad = counts[counts.ne(6)].to_dict()
        raise ValueError(f"Each antibiotic needs six CFD rules; invalid counts: {bad}")
    if reference.groupby("med_category")["asc_score"].nunique().ne(1).any():
        raise ValueError("An antibiotic has inconsistent ASC scores in the reference")

    print(
        f"DASC reference loaded: {len(metadata)} antibiotics, "
        f"{len(reference)} renal/RRT rules, "
        f"{int(reference['cfd_missing'].sum())} explicit missing-cell fallbacks"
    )
    return reference


def get_antibiotic_metadata(reference: pd.DataFrame) -> pd.DataFrame:
    """Return one row per antibiotic, in source-table order."""
    columns = [
        "med_category",
        "antibiotic",
        "antibiotic_class",
        "asc_score",
        "route",
        "source_line",
    ]
    return reference[columns].drop_duplicates("med_category", keep="first").reset_index(
        drop=True
    )


def _naive_datetime(values: pd.Series) -> pd.Series:
    """Use CLIF wall-clock datetimes consistently without a 24-hour offset."""
    converted = pd.to_datetime(values, errors="coerce")
    if isinstance(converted.dtype, pd.DatetimeTZDtype):
        converted = converted.dt.tz_localize(None)
    return converted


def _string_ids(values: pd.Series) -> pd.Series:
    """Canonicalize IDs, including RUSH CRRT's numeric hospitalization IDs."""
    if is_numeric_dtype(values.dtype):
        def convert(value):
            if pd.isna(value):
                return pd.NA
            # Preserve exact integer IDs above 2**53. Converting an integer to
            # float first can silently round it and break cross-table joins.
            if isinstance(value, (int, np.integer)):
                return str(int(value))
            if isinstance(value, (float, np.floating)):
                if not np.isfinite(value):
                    return pd.NA
                return str(int(value)) if value.is_integer() else format(value, ".17g")
            return str(value).strip()

        return values.map(convert).astype("string")
    return values.astype("string").str.strip()


def _require_columns(df: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _observation_windows(cohort_df: pd.DataFrame) -> pd.DataFrame:
    required = [
        "hospitalization_id",
        "admission_dttm",
        "discharge_dttm",
        "age_at_admission",
        "sex_category",
    ]
    _require_columns(cohort_df, required, "cohort_df")
    optional = ["patient_id", "start_dttm", "end_dttm"]
    selected = required + [column for column in optional if column in cohort_df.columns]
    windows = cohort_df[selected].copy()
    windows["hospitalization_id"] = _string_ids(windows["hospitalization_id"])
    if windows["hospitalization_id"].isna().any():
        raise ValueError("Cohort contains null hospitalization IDs")
    if windows["hospitalization_id"].duplicated().any():
        raise ValueError("Cohort must contain exactly one row per hospitalization")

    for column in ["admission_dttm", "discharge_dttm", "start_dttm", "end_dttm"]:
        if column in windows.columns:
            windows[column] = _naive_datetime(windows[column])
    windows = windows.rename(
        columns={
            "start_dttm": "first_icu_start_dttm",
            "end_dttm": "first_icu_end_dttm",
        }
    )
    invalid = (
        windows["admission_dttm"].isna()
        | windows["discharge_dttm"].isna()
        | (windows["discharge_dttm"] < windows["admission_dttm"])
    )
    if invalid.any():
        raise ValueError(
            f"Cohort has {int(invalid.sum())} hospitalizations with missing or "
            "backward admission/discharge timestamps; no rows were silently removed"
        )
    return windows


def _day_spine(windows: pd.DataFrame) -> pd.DataFrame:
    date_arrays = [
        pd.date_range(
            admission.normalize(), discharge.normalize(), freq="D"
        ).to_numpy()
        for admission, discharge in zip(
            windows["admission_dttm"], windows["discharge_dttm"]
        )
    ]
    lengths = np.fromiter((len(dates) for dates in date_arrays), dtype=np.int64)
    repeated = windows.loc[windows.index.repeat(lengths)].reset_index(drop=True)
    repeated["calendar_date"] = pd.to_datetime(np.concatenate(date_arrays))
    repeated["hospital_day"] = (
        repeated.groupby("hospitalization_id", sort=False).cumcount() + 1
    ).astype(np.int32)
    expected_day = (
        repeated["calendar_date"]
        - repeated["admission_dttm"].dt.normalize()
    ).dt.days + 1
    if not repeated["hospital_day"].eq(expected_day).all():
        raise AssertionError("Hospital-day numbering is not contiguous from day 1")
    return repeated


def _within_windows(
    events: pd.DataFrame,
    time_column: str,
    windows: pd.DataFrame,
) -> pd.DataFrame:
    joined = events.merge(
        windows[["hospitalization_id", "admission_dttm", "discharge_dttm"]],
        on="hospitalization_id",
        how="inner",
        validate="many_to_one",
    )
    result = joined.loc[
        joined[time_column].ge(joined["admission_dttm"])
        & joined[time_column].le(joined["discharge_dttm"])
    ].copy()
    result["calendar_date"] = result[time_column].dt.normalize()
    return result


def _add_daily_adt_locations(
    daily: pd.DataFrame,
    adt_df: pd.DataFrame,
) -> pd.DataFrame:
    """Add every ADT category overlapping each date in chronological order.

    ADT stays use half-open intervals [in_dttm, out_dttm). Their coverage is
    clipped to exact admission/discharge timestamps before expansion to dates.
    """
    adt_columns = [
        "hospitalization_id",
        "in_dttm",
        "out_dttm",
        "location_category",
    ]
    _require_columns(adt_df, adt_columns, "adt_df")
    keys = ["hospitalization_id", "calendar_date"]
    windows = daily[
        ["hospitalization_id", "admission_dttm", "discharge_dttm"]
    ].drop_duplicates("hospitalization_id")
    stays = adt_df[adt_columns].copy()
    stays["hospitalization_id"] = _string_ids(stays["hospitalization_id"])
    stays["in_dttm"] = _naive_datetime(stays["in_dttm"])
    stays["out_dttm"] = _naive_datetime(stays["out_dttm"])
    stays["location_category"] = (
        stays["location_category"].astype("string").str.strip().str.lower()
    )
    stays["_adt_source_order"] = np.arange(len(stays), dtype=np.int64)
    stays = stays.merge(
        windows, on="hospitalization_id", how="inner", validate="many_to_one"
    )
    # DataFrame.max/min skip missing values by default. Exclude missing source
    # endpoints before clipping so they cannot silently turn into full-stay ADT.
    stays = stays.loc[stays["in_dttm"].notna() & stays["out_dttm"].notna()].copy()
    stays["_clipped_in"] = stays[["in_dttm", "admission_dttm"]].max(axis=1)
    stays["_clipped_out"] = stays[["out_dttm", "discharge_dttm"]].min(axis=1)
    stays = stays.loc[
        stays["_clipped_in"].notna()
        & stays["_clipped_out"].notna()
        & stays["location_category"].notna()
        & stays["location_category"].ne("")
        & stays["_clipped_out"].gt(stays["_clipped_in"])
    ].copy()

    wide = daily[keys].copy()
    if not stays.empty:
        stays["_first_date"] = stays["_clipped_in"].dt.normalize()
        # The endpoint is excluded: a stay ending exactly at midnight does not
        # occupy the new calendar date.
        stays["_last_date"] = (
            stays["_clipped_out"] - pd.Timedelta(nanoseconds=1)
        ).dt.normalize()
        stays = stays.loc[stays["_last_date"].ge(stays["_first_date"])].copy()
        stays["_n_dates"] = (
            (stays["_last_date"] - stays["_first_date"]).dt.days + 1
        ).astype(np.int32)
        expanded = stays.loc[
            stays.index.repeat(stays["_n_dates"]),
            [
                "hospitalization_id",
                "_first_date",
                "in_dttm",
                "out_dttm",
                "location_category",
                "_adt_source_order",
            ],
        ].copy()
        expanded["_date_offset"] = expanded.groupby(level=0, sort=False).cumcount()
        expanded["calendar_date"] = expanded["_first_date"] + pd.to_timedelta(
            expanded["_date_offset"], unit="D"
        )
        expanded = expanded.sort_values(
            [
                "hospitalization_id",
                "calendar_date",
                "in_dttm",
                "out_dttm",
                "_adt_source_order",
            ],
            kind="stable",
        )
        expanded["_location_order"] = (
            expanded.groupby(keys, sort=False).cumcount() + 1
        )
        wide = expanded.pivot(
            index=keys,
            columns="_location_order",
            values="location_category",
        )
        wide.columns = [f"location_{int(order)}" for order in wide.columns]
        wide.columns.name = None
        wide = wide.reset_index()

    result = daily.merge(wide, on=keys, how="left", validate="one_to_one")
    location_columns = get_location_columns(result)
    result["n_locations"] = (
        result[location_columns].notna().sum(axis=1).astype(np.int16)
        if location_columns
        else np.int16(0)
    )
    ordered_locations = ["n_locations", *location_columns]
    other_locations = [
        column for column in result.columns if column not in ordered_locations
    ]
    return result[other_locations + ordered_locations]


def build_dasc_daily_input(
    cohort_df: pd.DataFrame,
    meds_df: pd.DataFrame,
    creatinine_df: pd.DataFrame,
    weight_df: pd.DataFrame,
    crrt_df: pd.DataFrame,
    reference: pd.DataFrame,
    adt_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build one row per stitched encounter/calendar day through discharge."""
    windows = _observation_windows(cohort_df)
    daily = _day_spine(windows)
    daily = _add_daily_adt_locations(daily, adt_df)
    metadata = get_antibiotic_metadata(reference)
    antibiotics = metadata["med_category"].tolist()

    # Actual administrations only. Orders, not_given, and other MAR actions are
    # not administrations. A non-null dose preserves the previous DOT rule.
    med_columns = [
        "hospitalization_id",
        "admin_dttm",
        "med_category",
        "med_dose",
        "mar_action_category",
    ]
    _require_columns(meds_df, med_columns, "meds_df")
    meds = meds_df[med_columns].copy()
    meds["hospitalization_id"] = _string_ids(meds["hospitalization_id"])
    meds["admin_dttm"] = _naive_datetime(meds["admin_dttm"])
    meds["med_category"] = meds["med_category"].astype("string").str.strip()
    meds["mar_action_category"] = (
        meds["mar_action_category"].astype("string").str.strip().str.lower()
    )
    meds = meds.loc[
        meds["med_category"].isin(antibiotics)
        & meds["mar_action_category"].isin(["given", "bolus"])
        & meds["med_dose"].notna()
        & meds["admin_dttm"].notna()
    ].copy()
    meds = _within_windows(meds, "admin_dttm", windows)

    if not meds.empty:
        admin_flags = (
            meds.groupby(
                ["hospitalization_id", "calendar_date", "med_category"],
                observed=True,
            )
            .size()
            .rename("administered")
            .reset_index()
        )
        admin_wide = admin_flags.pivot(
            index=["hospitalization_id", "calendar_date"],
            columns="med_category",
            values="administered",
        )
        admin_wide = (admin_wide > 0).astype(np.int8)
        admin_wide.columns.name = None
        admin_wide = admin_wide.reset_index()
        daily = daily.merge(
            admin_wide,
            on=["hospitalization_id", "calendar_date"],
            how="left",
            validate="one_to_one",
        )

    for antibiotic in antibiotics:
        if antibiotic not in daily.columns:
            daily[antibiotic] = np.int8(0)
        daily[antibiotic] = daily[antibiotic].fillna(0).astype(np.int8)

    # Creatinine: observed daily maximum, then forward-fill only within the
    # same hospitalization. No future value is backfilled to an earlier date.
    creatinine_columns = [
        "hospitalization_id",
        "lab_result_dttm",
        "lab_value_numeric",
    ]
    _require_columns(creatinine_df, creatinine_columns, "creatinine_df")
    creatinine = creatinine_df[creatinine_columns].copy()
    creatinine["hospitalization_id"] = _string_ids(creatinine["hospitalization_id"])
    creatinine["lab_result_dttm"] = _naive_datetime(creatinine["lab_result_dttm"])
    creatinine["lab_value_numeric"] = pd.to_numeric(
        creatinine["lab_value_numeric"], errors="coerce"
    )
    creatinine = creatinine.loc[
        creatinine["lab_result_dttm"].notna()
        & creatinine["lab_value_numeric"].gt(0)
    ]
    creatinine = _within_windows(creatinine, "lab_result_dttm", windows)
    if not creatinine.empty:
        daily_cr = (
            creatinine.groupby(
                ["hospitalization_id", "calendar_date"], observed=True
            )["lab_value_numeric"]
            .max()
            .rename("creatinine_daily_max")
            .reset_index()
        )
        daily = daily.merge(
            daily_cr,
            on=["hospitalization_id", "calendar_date"],
            how="left",
            validate="one_to_one",
        )
    if "creatinine_daily_max" not in daily.columns:
        daily["creatinine_daily_max"] = np.nan
    daily = daily.sort_values(
        ["hospitalization_id", "calendar_date"], kind="stable"
    ).reset_index(drop=True)
    daily["creatinine_for_crcl"] = daily.groupby(
        "hospitalization_id", sort=False
    )["creatinine_daily_max"].ffill()

    # Dosing weight: constant median of valid in-hospital measurements.
    weight_columns = ["hospitalization_id", "recorded_dttm", "vital_value"]
    _require_columns(weight_df, weight_columns, "weight_df")
    weights = weight_df[weight_columns].copy()
    weights["hospitalization_id"] = _string_ids(weights["hospitalization_id"])
    weights["recorded_dttm"] = _naive_datetime(weights["recorded_dttm"])
    weights["vital_value"] = pd.to_numeric(weights["vital_value"], errors="coerce")
    weights = weights.loc[
        weights["recorded_dttm"].notna() & weights["vital_value"].gt(0)
    ]
    weights = _within_windows(weights, "recorded_dttm", windows)
    if not weights.empty:
        median_weights = (
            weights.groupby("hospitalization_id", observed=True)["vital_value"]
            .median()
            .rename("median_weight_kg")
            .reset_index()
        )
        daily = daily.merge(
            median_weights, on="hospitalization_id", how="left", validate="many_to_one"
        )
    if "median_weight_kg" not in daily.columns:
        daily["median_weight_kg"] = np.nan

    age = pd.to_numeric(daily["age_at_admission"], errors="coerce")
    female_factor = np.where(
        daily["sex_category"].astype("string").str.strip().str.lower().eq("female"),
        0.85,
        1.0,
    )
    daily["crcl_ml_min"] = (
        (140 - age)
        * daily["median_weight_kg"]
        * female_factor
        / (72 * daily["creatinine_for_crcl"])
    )
    daily.loc[daily["crcl_ml_min"] < 0, "crcl_ml_min"] = np.nan

    # RRT: preserve all observed modes. CVVHD final date is needed to select the
    # final-CVVHD rule in the worked DASC examples.
    crrt_columns = [
        "hospitalization_id",
        "recorded_dttm",
        "crrt_mode_category",
    ]
    _require_columns(crrt_df, crrt_columns, "crrt_df")
    crrt = crrt_df[crrt_columns].copy()
    crrt["hospitalization_id"] = _string_ids(crrt["hospitalization_id"])
    crrt["recorded_dttm"] = _naive_datetime(crrt["recorded_dttm"])
    crrt["crrt_mode_category"] = (
        crrt["crrt_mode_category"].astype("string").str.strip().str.lower()
    )
    crrt = crrt.loc[crrt["recorded_dttm"].notna()]
    crrt = _within_windows(crrt, "recorded_dttm", windows)

    for mode in RRT_MODES:
        daily[f"rrt_{mode}"] = np.int8(0)
    daily["rrt_other"] = np.int8(0)
    daily["rrt_mode"] = ""
    daily["cvvhd_final_day"] = np.int8(0)

    if not crrt.empty:
        crrt["rrt_value"] = np.int8(1)
        rrt_modes = (
            crrt.groupby(["hospitalization_id", "calendar_date"], observed=True)[
                "crrt_mode_category"
            ]
            .agg(lambda values: "|".join(sorted(set(values.dropna()))))
            .rename("rrt_mode")
            .reset_index()
        )
        daily = daily.drop(columns="rrt_mode").merge(
            rrt_modes,
            on=["hospitalization_id", "calendar_date"],
            how="left",
            validate="one_to_one",
        )
        daily["rrt_mode"] = daily["rrt_mode"].fillna("")

        for mode in RRT_MODES:
            mode_days = crrt.loc[crrt["crrt_mode_category"].eq(mode), [
                "hospitalization_id",
                "calendar_date",
            ]].drop_duplicates()
            if not mode_days.empty:
                mode_days = mode_days.assign(**{f"rrt_{mode}": np.int8(1)})
                daily = daily.drop(columns=f"rrt_{mode}").merge(
                    mode_days,
                    on=["hospitalization_id", "calendar_date"],
                    how="left",
                    validate="one_to_one",
                )
                daily[f"rrt_{mode}"] = daily[f"rrt_{mode}"].fillna(0).astype(np.int8)

        other_days = crrt.loc[
            ~crrt["crrt_mode_category"].isin(RRT_MODES),
            ["hospitalization_id", "calendar_date"],
        ].drop_duplicates()
        if not other_days.empty:
            other_days = other_days.assign(rrt_other=np.int8(1))
            daily = daily.drop(columns="rrt_other").merge(
                other_days,
                on=["hospitalization_id", "calendar_date"],
                how="left",
                validate="one_to_one",
            )
            daily["rrt_other"] = daily["rrt_other"].fillna(0).astype(np.int8)


    # A run-final CVVHD day has no CVVHD record on the next calendar day.
    # This correctly identifies the end of every contiguous run, including
    # stopped/restarted CRRT within one hospitalization.
    daily = daily.sort_values(
        ["hospitalization_id", "calendar_date"], kind="stable"
    ).reset_index(drop=True)
    next_cvvhd = daily.groupby("hospitalization_id", sort=False)[
        "rrt_cvvhd"
    ].shift(-1).fillna(0)
    daily["cvvhd_final_day"] = (
        daily["rrt_cvvhd"].eq(1) & next_cvvhd.eq(0)
    ).astype(np.int8)

    leading = [
        "hospitalization_id",
        "admission_dttm",
        "discharge_dttm",
        "calendar_date",
        "hospital_day",
        "n_locations",
        *get_location_columns(daily),
    ]
    traceability = [
        column
        for column in [
            "patient_id",
            "first_icu_start_dttm",
            "first_icu_end_dttm",
            "age_at_admission",
            "sex_category",
            "median_weight_kg",
            "creatinine_daily_max",
            "creatinine_for_crcl",
            "crcl_ml_min",
            "rrt_mode",
            "rrt_cvvhd",
            "rrt_avvh",
            "rrt_cvvh",
            "rrt_scuf",
            "rrt_ihd",
            "rrt_other",
            "cvvhd_final_day",
        ]
        if column in daily.columns
    ]
    daily = daily[leading + traceability + antibiotics]
    validate_dasc_daily_input(daily, antibiotics, windows["hospitalization_id"])
    return daily


def validate_dasc_daily_input(
    daily: pd.DataFrame,
    antibiotics: Iterable[str],
    expected_hospitalization_ids: Iterable[str] | None = None,
) -> dict:
    """Validate the critical first dataset and return aggregate QC counts."""
    antibiotics = list(antibiotics)
    keys = ["hospitalization_id", "calendar_date"]
    if daily.duplicated(keys).any():
        raise ValueError("Daily DASC input has duplicate hospitalization/date rows")
    if daily["hospitalization_id"].isna().any():
        raise ValueError("Daily DASC input has null hospitalization IDs")

    ordered = daily.sort_values(keys, kind="stable")
    expected_day = ordered.groupby("hospitalization_id", sort=False).cumcount() + 1
    if not ordered["hospital_day"].eq(expected_day).all():
        raise ValueError("Daily DASC input has gaps or does not start at hospital day 1")
    calculated_day = (
        ordered["calendar_date"] - ordered["admission_dttm"].dt.normalize()
    ).dt.days + 1
    if not ordered["hospital_day"].eq(calculated_day).all():
        raise ValueError("hospital_day is not based on admission calendar date")
    if ordered["calendar_date"].lt(ordered["admission_dttm"].dt.normalize()).any():
        raise ValueError("Daily input contains a date before hospital admission")
    if ordered["calendar_date"].gt(ordered["discharge_dttm"].dt.normalize()).any():
        raise ValueError("Daily input contains a date after hospital discharge")

    # Contiguous rows alone do not prove full observation coverage. Require the
    # last row of every stay to be its discharge date and its hospital_day to
    # equal the inclusive admission-to-discharge calendar duration.
    last_days = ordered.groupby("hospitalization_id", sort=False).tail(1)
    if not last_days["calendar_date"].eq(
        last_days["discharge_dttm"].dt.normalize()
    ).all():
        raise ValueError("Daily input does not reach discharge for every hospitalization")
    expected_duration = (
        last_days["discharge_dttm"].dt.normalize()
        - last_days["admission_dttm"].dt.normalize()
    ).dt.days + 1
    if not last_days["hospital_day"].eq(expected_duration).all():
        raise ValueError("Daily input has an incomplete admission-to-discharge series")

    if expected_hospitalization_ids is not None:
        expected = set(pd.Series(list(expected_hospitalization_ids)).astype(str))
        actual = set(daily["hospitalization_id"].astype(str))
        if actual != expected:
            raise ValueError(
                "Daily input cohort mismatch: "
                f"missing={len(expected - actual)}, unexpected={len(actual - expected)}"
            )

    location_columns = get_location_columns(daily)
    if "n_locations" not in daily.columns:
        raise ValueError("Daily input is missing n_locations")
    expected_location_columns = [
        f"location_{index}" for index in range(1, len(location_columns) + 1)
    ]
    if location_columns != expected_location_columns:
        raise ValueError("Daily ADT location columns are not contiguous and ordered")
    observed_location_counts = (
        daily[location_columns].notna().sum(axis=1)
        if location_columns
        else pd.Series(0, index=daily.index)
    )
    if not daily["n_locations"].eq(observed_location_counts).all():
        raise ValueError("n_locations does not match populated ordered ADT locations")
    if location_columns:
        nonnull = daily[location_columns].notna().to_numpy()
        # Within each row, populated positions must be a prefix of the wide panel.
        if (np.diff(nonnull.astype(np.int8), axis=1) > 0).any():
            raise ValueError("Daily ADT locations contain gaps between ordered positions")

    missing_columns = [drug for drug in antibiotics if drug not in daily.columns]
    if missing_columns:
        raise ValueError(f"Daily input is missing antibiotic columns: {missing_columns}")
    if antibiotics:
        values = daily[antibiotics].to_numpy()
        if not np.isin(values, [0, 1]).all():
            raise ValueError("Antibiotic administration columns must contain only 0/1")

    location_distribution = daily["n_locations"].value_counts().sort_index()
    return {
        "n_hospitalizations": int(daily["hospitalization_id"].nunique()),
        "n_calendar_days": int(len(daily)),
        "mean_calendar_days_per_hospitalization": float(
            len(daily) / daily["hospitalization_id"].nunique()
        ),
        "max_hospital_day": int(daily["hospital_day"].max()),
        "n_days_without_adt_location": int(daily["n_locations"].eq(0).sum()),
        "n_days_with_multiple_adt_locations": int(daily["n_locations"].gt(1).sum()),
        "max_adt_locations_per_day": int(daily["n_locations"].max()),
        "adt_location_count_distribution": {
            str(int(count)): int(n_days)
            for count, n_days in location_distribution.items()
        },
        "n_missing_crcl_days": int(daily["crcl_ml_min"].isna().sum()),
        "n_missing_median_weight_hospitalizations": int(
            daily.groupby("hospitalization_id")["median_weight_kg"]
            .first()
            .isna()
            .sum()
        ),
        "n_cvvhd_days": int(daily["rrt_cvvhd"].sum()),
        "n_avvh_days": int(daily["rrt_avvh"].sum()),
        "n_cvvh_days": int(daily["rrt_cvvh"].sum()),
        "n_days_with_any_actual_antibiotic": int(
            daily[antibiotics].any(axis=1).sum() if antibiotics else 0
        ),
        "total_antibiotic_administration_days": int(
            daily[antibiotics].to_numpy().sum() if antibiotics else 0
        ),
        "n_hospitalizations_with_any_actual_antibiotic": int(
            daily.loc[daily[antibiotics].any(axis=1), "hospitalization_id"].nunique()
            if antibiotics
            else 0
        ),
    }


def _day_renal_selectors(daily_hosp: pd.DataFrame) -> np.ndarray:
    """Return one renal/RRT selector per calendar day for one hospitalization.

    The worked examples use continuing CVVHD -> CRRT(CVVHD), the final CVVHD
    date -> the antibiotic's lowest CrCl band, and AVVH/IHD -> Anephric/HD.
    Unspecified CVVH/other modes receive the explicit one-day fallback.
    """
    n_days = len(daily_hosp)
    selectors = np.full(n_days, "crcl", dtype=object)
    cvvhd = daily_hosp["rrt_cvvhd"].to_numpy().astype(bool)
    avvh = daily_hosp["rrt_avvh"].to_numpy().astype(bool)
    ihd = daily_hosp["rrt_ihd"].to_numpy().astype(bool)
    unknown = (
        daily_hosp["rrt_cvvh"].to_numpy().astype(bool)
        | daily_hosp["rrt_other"].to_numpy().astype(bool)
    ) & ~(cvvhd | avvh | ihd)
    selectors[unknown] = "unknown"
    selectors[avvh | ihd] = "anephric"
    final_cvvhd = cvvhd & daily_hosp["cvvhd_final_day"].to_numpy().astype(bool)
    selectors[final_cvvhd] = "lowest_crcl"
    selectors[cvvhd & ~final_cvvhd] = "cvvhd"
    return selectors


def _prepare_cfd_rules(
    reference: pd.DataFrame, antibiotics: list[str]
) -> list[dict]:
    """Index each antibiotic's rules once, outside the hospitalization loop."""
    prepared = []
    for drug in antibiotics:
        rules = reference.loc[reference["med_category"].eq(drug)]
        crcl_rules = rules.loc[rules["renal_rule"].eq("crcl")].sort_values(
            "band_order"
        )
        special_rules = {}
        for renal_rule in ["anephric", "cvvhd"]:
            matches = rules.loc[rules["renal_rule"].eq(renal_rule)]
            if len(matches) != 1:
                raise ValueError(f"Expected one {renal_rule} rule for {drug}")
            special_rules[renal_rule] = matches.iloc[0].to_dict()
        prepared.append(
            {
                "crcl": crcl_rules.to_dict("records"),
                "special": special_rules,
                "lowest": crcl_rules.iloc[-1].to_dict(),
            }
        )
    return prepared


def _cfd_matrices(
    daily_hosp: pd.DataFrame,
    rules_by_drug: list[dict],
    antibiotics: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    n_days = len(daily_hosp)
    n_drugs = len(antibiotics)
    cfd = np.ones((n_days, n_drugs), dtype=np.int16)
    fallback = np.zeros((n_days, n_drugs), dtype=bool)
    selectors = _day_renal_selectors(daily_hosp)
    crcl = daily_hosp["crcl_ml_min"].to_numpy(dtype=float)

    for drug_index, rules in enumerate(rules_by_drug):
        normal = selectors == "crcl"
        matched_normal = np.zeros(n_days, dtype=bool)

        for rule in rules["crcl"]:
            lower_ok = (
                crcl >= rule["crcl_lower"]
                if rule["crcl_lower_inclusive"]
                else crcl > rule["crcl_lower"]
            )
            upper_ok = (
                crcl <= rule["crcl_upper"]
                if rule["crcl_upper_inclusive"]
                else crcl < rule["crcl_upper"]
            )
            selected = normal & lower_ok & upper_ok
            cfd[selected, drug_index] = int(rule["cfd_days"])
            fallback[selected, drug_index] = bool(rule["cfd_missing"])
            matched_normal |= selected

        # Includes missing CrCl or an otherwise unmatched numeric value.
        fallback[normal & ~matched_normal, drug_index] = True

        for selector_name, renal_rule in [
            ("anephric", "anephric"),
            ("cvvhd", "cvvhd"),
        ]:
            selected = selectors == selector_name
            if not selected.any():
                continue
            match = rules["special"][renal_rule]
            cfd[selected, drug_index] = int(match["cfd_days"])
            fallback[selected, drug_index] = bool(match["cfd_missing"])

        selected_lowest = selectors == "lowest_crcl"
        if selected_lowest.any():
            lowest = rules["lowest"]
            cfd[selected_lowest, drug_index] = int(lowest["cfd_days"])
            fallback[selected_lowest, drug_index] = bool(lowest["cfd_missing"])

        fallback[selectors == "unknown", drug_index] = True

    return cfd, fallback


def run_dasc_regimens(
    daily_input: pd.DataFrame,
    reference: pd.DataFrame,
) -> pd.DataFrame:
    """Apply renal carry-forward and sustained-switch suppression by calendar day."""
    metadata = get_antibiotic_metadata(reference)
    antibiotics = metadata["med_category"].tolist()
    _require_columns(
        daily_input,
        [
            "hospitalization_id",
            "calendar_date",
            "hospital_day",
            "crcl_ml_min",
            "rrt_cvvhd",
            "rrt_avvh",
            "rrt_cvvh",
            "rrt_scuf",
            "rrt_ihd",
            "rrt_other",
            "cvvhd_final_day",
            *antibiotics,
        ],
        "daily_input",
    )
    scores = metadata.set_index("med_category")["asc_score"].to_dict()
    score_vector = np.array([scores[drug] for drug in antibiotics], dtype=float)
    exempt_vector = np.array(
        [drug in EXEMPT_ANTIBIOTICS for drug in antibiotics], dtype=bool
    )
    nonexempt_vector = ~exempt_vector

    base_columns = [
        column
        for column in daily_input.columns
        if column not in antibiotics
    ]
    pieces: list[pd.DataFrame] = []
    rules_by_drug = _prepare_cfd_rules(reference, antibiotics)
    hospitalization_groups = daily_input.groupby(
        "hospitalization_id", sort=False, observed=True
    )

    for hospitalization_index, (hospitalization_id, hospital) in enumerate(
        hospitalization_groups, start=1
    ):
        hospital = hospital.sort_values("calendar_date", kind="stable").reset_index(
            drop=True
        )
        n_days = len(hospital)
        n_drugs = len(antibiotics)
        admin = hospital[antibiotics].to_numpy(dtype=bool)
        cfd, cfd_fallback = _cfd_matrices(hospital, rules_by_drug, antibiotics)

        day_number = np.arange(n_days, dtype=float)[:, None]
        last_admin_day = pd.DataFrame(
            np.where(admin, day_number, np.nan)
        ).ffill().to_numpy()
        last_admin_cfd = pd.DataFrame(
            np.where(admin, cfd.astype(float), np.nan)
        ).ffill().to_numpy()
        elapsed = day_number - last_admin_day + 1
        active = np.isfinite(last_admin_day) & (elapsed <= last_admin_cfd)

        effective = np.zeros((n_days, n_drugs), dtype=bool)
        carried_forward = np.zeros((n_days, n_drugs), dtype=bool)
        suppressed = np.zeros(n_drugs, dtype=bool)
        yesterday_effective = np.zeros(n_drugs, dtype=bool)
        daily_asc = np.zeros(n_days, dtype=float)
        raw_dasc = np.zeros(n_days, dtype=float)
        effective_regimens: list[str] = []
        administered_regimens: list[str] = []
        sustained_initiations: list[str] = []
        suppression_events: list[str] = []
        drug_changed = np.zeros(n_days, dtype=np.int8)
        dasc_delta = np.full(n_days, np.nan)
        broadness_actions: list[str] = []

        for day_index in range(n_days):
            administered_today = admin[day_index]
            tomorrow = (
                admin[day_index + 1]
                if day_index + 1 < n_days
                else np.zeros(n_drugs, dtype=bool)
            )

            suppressed &= active[day_index]
            suppressed[administered_today] = False

            new_nonexempt = (
                administered_today & nonexempt_vector & ~yesterday_effective
            )
            confirmed_new = new_nonexempt & tomorrow
            initiated_indices = np.flatnonzero(confirmed_new)
            suppressed_now = np.zeros(n_drugs, dtype=bool)

            for new_index in initiated_indices:
                # Evaluate every event against yesterday's stable regimen, not
                # against a partially updated same-day regimen.
                prior_candidates = yesterday_effective & ~tomorrow & ~exempt_vector
                suppressed_now |= prior_candidates
            suppressed |= suppressed_now

            effective_today = active[day_index] & ~suppressed
            effective[day_index] = effective_today
            carried_forward[day_index] = effective_today & ~administered_today
            raw_dasc[day_index] = score_vector[administered_today].sum()
            daily_asc[day_index] = score_vector[effective_today].sum()

            effective_regimens.append(
                " + ".join(antibiotics[index] for index in np.flatnonzero(effective_today))
            )
            administered_regimens.append(
                " + ".join(
                    antibiotics[index] for index in np.flatnonzero(administered_today)
                )
            )
            sustained_initiations.append(
                " + ".join(antibiotics[index] for index in initiated_indices)
            )
            suppression_events.append(
                " + ".join(antibiotics[index] for index in np.flatnonzero(suppressed_now))
            )
            drug_changed[day_index] = int(
                day_index > 0 and np.any(effective_today != yesterday_effective)
            )
            if day_index > 0:
                dasc_delta[day_index] = daily_asc[day_index] - daily_asc[day_index - 1]
                if dasc_delta[day_index] > 0:
                    broadness_actions.append("Escalation")
                elif dasc_delta[day_index] < 0:
                    broadness_actions.append("De-escalation")
                else:
                    # Distinguishing No change from Different coverage requires
                    # the full 16-organism matrix, which is not a local input.
                    broadness_actions.append("Equivalent broadness")
            else:
                broadness_actions.append("")
            yesterday_effective = effective_today

        result = hospital[base_columns].copy()
        result["administered_regimen"] = administered_regimens
        result["effective_regimen"] = effective_regimens
        result["daily_asc"] = daily_asc
        result["raw_dasc"] = raw_dasc
        result["cumulative_dasc"] = np.cumsum(daily_asc)
        result["dasc_delta"] = dasc_delta
        result["broadness_action"] = broadness_actions
        result["drug_changed"] = drug_changed
        result["sustained_initiations"] = sustained_initiations
        result["suppressed_by_switch"] = suppression_events
        result["antibiotic_free_day"] = (~effective.any(axis=1)).astype(np.int8)
        result["raw_antibiotic_free_day"] = (~admin.any(axis=1)).astype(np.int8)
        result["n_effective_antibiotics"] = effective.sum(axis=1).astype(np.int16)
        result["n_carried_forward_antibiotics"] = carried_forward.sum(axis=1).astype(
            np.int16
        )
        result["n_cfd_fallback_administrations"] = (
            (admin & cfd_fallback).sum(axis=1).astype(np.int16)
        )

        effective_columns = pd.DataFrame(
            effective.astype(np.int8),
            columns=[f"effective__{drug}" for drug in antibiotics],
        )
        carryforward_columns = pd.DataFrame(
            carried_forward.astype(np.int8),
            columns=[f"carryforward__{drug}" for drug in antibiotics],
        )
        result = pd.concat([result, effective_columns, carryforward_columns], axis=1)
        pieces.append(result)
        if hospitalization_index % 250 == 0:
            print(
                f"  DASC regimens processed: {hospitalization_index:,}/"
                f"{len(hospitalization_groups):,} hospitalizations"
            )

    if not pieces:
        raise ValueError("Cannot run DASC on an empty daily input")
    return pd.concat(pieces, ignore_index=True)


def calculate_daily_dot(
    daily_input: pd.DataFrame,
    daily_regimens: pd.DataFrame,
    reference: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate actual DOT by antibiotic and effective-regimen AFD per stay."""
    antibiotics = get_antibiotic_metadata(reference)["med_category"].tolist()
    grouped = daily_input.groupby("hospitalization_id", observed=True)
    dot = grouped[antibiotics].sum().astype(np.int32)
    dot["PD"] = grouped.size().astype(np.int32)
    afd = daily_regimens.groupby("hospitalization_id", observed=True)[
        "antibiotic_free_day"
    ].sum()
    dot["ANTIBIOTIC_FREE"] = afd.astype(np.int32)
    dot = dot.reset_index()
    dot = dot[["hospitalization_id", "PD", *antibiotics, "ANTIBIOTIC_FREE"]]
    return dot
