#!/usr/bin/env python3
"""Step 0: stitch all CLIF encounters before cohort generation.

Run from the VACCIA repository root. Source CLIF files are read-only; stitched
PHI inputs and the source-to-encounter mapping are written under PHI_DATA.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

# Support the documented `python code/00_stitch_encounters.py` entry point
# without requiring callers to set PYTHONPATH or install this repository.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from clifpy.tables import Adt, Hospitalization

from encounter_pipeline import (
    ENCOUNTER_MAPPING_PATH,
    STITCHED_ADT_PATH,
    STITCHED_HOSPITALIZATION_PATH,
    prepare_stitched_tables,
    write_stitching_qc,
)


def main() -> None:
    with Path("clif_config.json").open() as handle:
        config = json.load(handle)
    site_name = config.get("site", "UNKNOWN_SITE")
    time_interval = int(config.get("stitch_time_interval_hours", 6))

    print("=== Step 0: Encounter Stitching ===")
    print(f"Site: {site_name}")
    print(f"Time interval: {time_interval} hours")
    print("Loading complete hospitalization and ADT tables...")
    hosp_table = Hospitalization.from_file(config_path="clif_config.json")
    adt_table = Adt.from_file(config_path="clif_config.json")

    stitched_hosp, stitched_adt, mapping, qc = prepare_stitched_tables(
        hosp_table.df,
        adt_table.df,
        site_name=site_name,
        time_interval=time_interval,
    )

    Path("PHI_DATA").mkdir(exist_ok=True)
    stitched_hosp.to_parquet(STITCHED_HOSPITALIZATION_PATH, index=False)
    stitched_adt.to_parquet(STITCHED_ADT_PATH, index=False)
    mapping.to_parquet(ENCOUNTER_MAPPING_PATH, index=False)
    write_stitching_qc(qc)

    print(f"Stitched hospitalizations saved: {STITCHED_HOSPITALIZATION_PATH}")
    print(f"Stitched ADT saved: {STITCHED_ADT_PATH}")
    print(f"Encounter mapping saved: {ENCOUNTER_MAPPING_PATH}")
    print(json.dumps(qc, indent=2))
    print("Next: run code/01_cohort.py")


if __name__ == "__main__":
    main()
