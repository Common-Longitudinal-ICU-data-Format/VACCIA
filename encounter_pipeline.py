"""Encounter stitching and source-ID remapping utilities.

The analysis unit is a clifpy ``encounter_block``. Source CLIF tables retain
original hospitalization IDs, so table filters must use source IDs and returned
records must be mapped back to the canonical stitched encounter ID.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from clifpy import stitch_encounters


ENCOUNTER_MAPPING_PATH = Path("PHI_DATA/encounter_mapping.parquet")
STITCHED_HOSPITALIZATION_PATH = Path("PHI_DATA/stitched_hospitalization.parquet")
STITCHED_ADT_PATH = Path("PHI_DATA/stitched_adt.parquet")
STITCHING_QC_PATH = Path("PHI_DATA/encounter_stitching_qc.json")


def string_ids(values: pd.Series) -> pd.Series:
    """Canonicalize IDs without rounding large numbers or retaining ``.0``.

    Some CLIF tables are loaded with numeric IDs while others stringify those
    same integer identifiers as values such as ``"123456789012.0"``. Strip
    only a zero-only decimal suffix from numeric-looking strings; do not pass
    long string IDs through float conversion.
    """
    if is_numeric_dtype(values.dtype):
        def convert(value):
            if pd.isna(value):
                return pd.NA
            if isinstance(value, (int, np.integer)):
                return str(int(value))
            if isinstance(value, (float, np.floating)):
                if not np.isfinite(value):
                    return pd.NA
                return str(int(value)) if value.is_integer() else format(value, ".17g")
            return str(value).strip()

        return values.map(convert).astype("string")
    normalized = values.astype("string").str.strip()
    integer_float_text = normalized.str.fullmatch(r"\d+\.0+", na=False)
    if integer_float_text.any():
        normalized.loc[integer_float_text] = normalized.loc[
            integer_float_text
        ].str.replace(r"\.0+$", "", regex=True)
    return normalized


def _datetime(values: pd.Series) -> pd.Series:
    # Preserve clifpy's timezone representation. Existing cohort feature cells
    # compare against timezone-aware CLIF timestamps; DASC deliberately converts
    # both its cohort and event inputs to wall-clock-naive datetimes downstream.
    return pd.to_datetime(values, errors="coerce")


def encounter_id(site_name: str, encounter_block: int) -> str:
    site_tag = re.sub(r"[^A-Za-z0-9]+", "_", str(site_name)).strip("_").upper()
    if not site_tag:
        site_tag = "SITE"
    return f"{site_tag}_EB{int(encounter_block):08d}"


def prepare_stitched_tables(
    hospitalization: pd.DataFrame,
    adt: pd.DataFrame,
    site_name: str,
    time_interval: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Stitch all encounters before cohort filters and consolidate each block."""
    if not isinstance(time_interval, int) or time_interval < 0:
        raise ValueError("Encounter stitching interval must be a nonnegative integer")

    hosp = hospitalization.copy()
    adt_source = adt.copy()
    for frame, name in [(hosp, "hospitalization"), (adt_source, "adt")]:
        if "hospitalization_id" not in frame.columns:
            raise ValueError(f"{name} is missing hospitalization_id")
        frame["hospitalization_id"] = string_ids(frame["hospitalization_id"])
        if frame["hospitalization_id"].isna().any():
            raise ValueError(f"{name} contains null hospitalization IDs")
    if hosp["hospitalization_id"].duplicated().any():
        raise ValueError("Hospitalization source IDs must be unique before stitching")
    for column in ["admission_dttm", "discharge_dttm"]:
        hosp[column] = _datetime(hosp[column])
    for column in ["in_dttm", "out_dttm"]:
        adt_source[column] = _datetime(adt_source[column])

    # Call clifpy directly: ClifOrchestrator.run_stitch_encounters logs and
    # suppresses stitching exceptions, which could silently run an unstitched cohort.
    _, _, raw_mapping = stitch_encounters(
        hosp, adt_source, time_interval=time_interval
    )
    raw_mapping["hospitalization_id"] = string_ids(raw_mapping["hospitalization_id"])
    if raw_mapping["hospitalization_id"].duplicated().any():
        raise ValueError("clifpy returned duplicate source-to-encounter mappings")
    if raw_mapping["encounter_block"].isna().any():
        raise ValueError("clifpy returned unmapped encounter blocks")

    mapping = raw_mapping.rename(
        columns={"hospitalization_id": "source_hospitalization_id"}
    ).copy()
    mapping["encounter_block"] = mapping["encounter_block"].astype(np.int32)
    patient_lookup = hosp[["hospitalization_id", "patient_id"]].rename(
        columns={"hospitalization_id": "source_hospitalization_id"}
    )
    mapping = mapping.merge(
        patient_lookup,
        on="source_hospitalization_id",
        how="left",
        validate="one_to_one",
    )
    mapping["hospitalization_id"] = mapping["encounter_block"].map(
        lambda block: encounter_id(site_name, int(block))
    )
    expected_sources = set(hosp["hospitalization_id"].astype(str))
    mapped_sources = set(mapping["source_hospitalization_id"].astype(str))
    if mapped_sources != expected_sources:
        raise ValueError(
            "Encounter stitching did not map every hospitalization exactly once: "
            f"missing={len(expected_sources - mapped_sources)}, "
            f"unexpected={len(mapped_sources - expected_sources)}"
        )
    if mapping.groupby("encounter_block")["patient_id"].nunique().gt(1).any():
        raise ValueError("An encounter_block contains more than one patient")
    mapping = mapping[
        [
            "source_hospitalization_id",
            "hospitalization_id",
            "encounter_block",
            "patient_id",
        ]
    ].sort_values(["encounter_block", "source_hospitalization_id"], kind="stable")
    mapping = mapping.reset_index(drop=True)

    annotated = hosp.rename(columns={"hospitalization_id": "source_hospitalization_id"})
    annotated = annotated.merge(
        mapping[["source_hospitalization_id", "hospitalization_id", "encounter_block"]],
        on="source_hospitalization_id",
        how="inner",
        validate="one_to_one",
    )
    by_admission = annotated.sort_values(
        [
            "hospitalization_id",
            "admission_dttm",
            "discharge_dttm",
            "source_hospitalization_id",
        ],
        kind="stable",
    )
    grouped = by_admission.groupby("hospitalization_id", sort=False, dropna=False)
    # groupby.first() is column-wise and skips nulls, which can mix fields from
    # different source encounters. Take one coherent chronological source row.
    stitched_hosp = grouped.head(1).copy().reset_index(drop=True)

    # Consolidate time-varying fields independently: the stitched observation
    # window spans all linked encounters, not just one source hospitalization.
    bounds = grouped.agg(
        admission_dttm=("admission_dttm", "min"),
        discharge_dttm=("discharge_dttm", "max"),
    ).reset_index()
    stitched_hosp = stitched_hosp.drop(columns=["admission_dttm", "discharge_dttm"])
    stitched_hosp = stitched_hosp.merge(
        bounds, on="hospitalization_id", how="left", validate="one_to_one"
    )
    discharge_columns = [
        column for column in ["discharge_category", "discharge_name"] if column in hosp.columns
    ]
    if discharge_columns:
        last_by_discharge = annotated.sort_values(
            [
                "hospitalization_id",
                "discharge_dttm",
                "admission_dttm",
                "source_hospitalization_id",
            ],
            kind="stable",
            na_position="first",
        ).groupby("hospitalization_id", sort=False).tail(1)
        stitched_hosp = stitched_hosp.drop(columns=discharge_columns)
        stitched_hosp = stitched_hosp.merge(
            last_by_discharge[["hospitalization_id", *discharge_columns]],
            on="hospitalization_id",
            how="left",
            validate="one_to_one",
        )

    lineage = grouped.agg(
        source_hospitalization_count=("source_hospitalization_id", "nunique"),
        source_hospitalization_ids=(
            "source_hospitalization_id",
            lambda values: "|".join(sorted(set(values.astype(str)))),
        ),
    ).reset_index()
    stitched_hosp = stitched_hosp.merge(
        lineage, on="hospitalization_id", how="left", validate="one_to_one"
    )
    # This source-specific field must not be mistaken for a stitched identifier.
    stitched_hosp = stitched_hosp.drop(
        columns=["source_hospitalization_id", "hospitalization_joined_id"],
        errors="ignore",
    )

    stitched_adt = adt_source.rename(
        columns={"hospitalization_id": "source_hospitalization_id"}
    ).merge(
        mapping[["source_hospitalization_id", "hospitalization_id", "encounter_block"]],
        on="source_hospitalization_id",
        how="inner",
        validate="many_to_one",
    )

    source_counts = mapping.groupby("hospitalization_id")[
        "source_hospitalization_id"
    ].nunique()
    qc = {
        "site": str(site_name),
        "stitch_time_interval_hours": int(time_interval),
        "n_source_hospitalizations": int(len(hosp)),
        "n_source_adt_rows": int(len(adt_source)),
        "n_encounter_blocks": int(mapping["hospitalization_id"].nunique()),
        "n_multi_source_encounter_blocks": int(source_counts.gt(1).sum()),
        "n_blocks_missing_admission_dttm": int(
            stitched_hosp["admission_dttm"].isna().sum()
        ),
        "n_blocks_missing_discharge_dttm": int(
            stitched_hosp["discharge_dttm"].isna().sum()
        ),
        "n_blocks_with_discharge_before_admission": int(
            stitched_hosp["discharge_dttm"].lt(stitched_hosp["admission_dttm"]).sum()
        ),
        "n_source_hospitalizations_in_multi_source_blocks": int(
            source_counts.loc[source_counts.gt(1)].sum()
        ),
        "max_source_hospitalizations_per_block": int(source_counts.max()),
        "n_stitched_adt_rows": int(len(stitched_adt)),
        "n_adt_rows_without_hospitalization_mapping": int(
            len(adt_source) - len(stitched_adt)
        ),
    }
    # ADT-only source IDs cannot participate in a hospitalization-derived
    # encounter block. They were likewise discarded by the original inner
    # ADT/hospitalization cohort join; expose the count rather than hide it.
    if qc["n_stitched_adt_rows"] > qc["n_source_adt_rows"]:
        raise ValueError("Encounter stitching unexpectedly duplicated ADT rows")
    if len(stitched_hosp) != qc["n_encounter_blocks"]:
        raise ValueError("Consolidated hospitalization row count does not match blocks")
    return stitched_hosp, stitched_adt, mapping, qc


def source_ids_for_encounters(
    encounters: pd.DataFrame | Iterable[str],
    encounter_mapping: pd.DataFrame,
) -> list[str]:
    """Return original IDs needed to query source CLIF tables for selected blocks."""
    if isinstance(encounters, pd.DataFrame):
        selected = encounters["hospitalization_id"]
    else:
        selected = pd.Series(list(encounters), dtype="string")
    selected_ids = set(string_ids(pd.Series(selected)).dropna().astype(str))
    mapping = encounter_mapping.copy()
    mapping["hospitalization_id"] = string_ids(mapping["hospitalization_id"])
    selected_mapping = mapping.loc[mapping["hospitalization_id"].astype(str).isin(selected_ids)]
    mapped_encounters = set(selected_mapping["hospitalization_id"].astype(str))
    missing = selected_ids - mapped_encounters
    if missing:
        raise ValueError(f"Selected encounters absent from mapping: {len(missing)}")
    return sorted(
        set(string_ids(selected_mapping["source_hospitalization_id"]).dropna().astype(str))
    )


def remap_to_encounters(
    events: pd.DataFrame,
    encounter_mapping: pd.DataFrame,
    require_all_mapped: bool = True,
) -> pd.DataFrame:
    """Map source hospitalization IDs to canonical stitched encounter IDs."""
    if "hospitalization_id" not in events.columns:
        raise ValueError("Clinical table is missing hospitalization_id")
    mapping = encounter_mapping.copy()
    mapping["source_hospitalization_id"] = string_ids(
        mapping["source_hospitalization_id"]
    )
    mapping["hospitalization_id"] = string_ids(mapping["hospitalization_id"])
    if mapping["source_hospitalization_id"].duplicated().any():
        raise ValueError("Encounter mapping has duplicate source hospitalization IDs")

    result = events.copy()
    result["source_hospitalization_id"] = string_ids(result["hospitalization_id"])
    result = result.drop(columns=["hospitalization_id", "encounter_block"], errors="ignore")
    lookup = mapping[
        ["source_hospitalization_id", "hospitalization_id", "encounter_block"]
    ]
    merged = result.merge(
        lookup,
        on="source_hospitalization_id",
        how="left",
        validate="many_to_one",
    )
    # A null source ID is just as unmappable as an unknown non-null ID.
    unmapped = merged["hospitalization_id"].isna()
    if require_all_mapped and unmapped.any():
        raise ValueError(
            f"Clinical table contains {int(unmapped.sum()):,} rows with unmapped "
            "or null source hospitalization IDs"
        )
    if unmapped.any():
        n_source_ids = merged.loc[unmapped, "source_hospitalization_id"].nunique(
            dropna=True
        )
        print(
            f"Warning: dropping {int(unmapped.sum()):,} clinical rows without an "
            f"encounter mapping ({int(n_source_ids):,} distinct non-null source IDs)"
        )
    result = merged.loc[~unmapped].reset_index(drop=True)
    if result[["hospitalization_id", "encounter_block"]].isna().any().any():
        raise ValueError("Remapped clinical output contains null encounter identifiers")
    return result


def load_encounter_mapping(path: str | Path = ENCOUNTER_MAPPING_PATH) -> pd.DataFrame:
    mapping = pd.read_parquet(path)
    required = {
        "source_hospitalization_id",
        "hospitalization_id",
        "encounter_block",
        "patient_id",
    }
    missing = required - set(mapping.columns)
    if missing:
        raise ValueError(f"Encounter mapping is missing columns: {sorted(missing)}")
    mapping["source_hospitalization_id"] = string_ids(
        mapping["source_hospitalization_id"]
    )
    mapping["hospitalization_id"] = string_ids(mapping["hospitalization_id"])
    if mapping["source_hospitalization_id"].duplicated().any():
        raise ValueError("Encounter mapping source IDs are not unique")
    return mapping


def write_stitching_qc(qc: dict, path: str | Path = STITCHING_QC_PATH) -> None:
    with Path(path).open("w") as handle:
        json.dump(qc, handle, indent=2)
