"""Synthetic tests for pre-cohort encounter stitching and source remapping."""

import unittest

import pandas as pd

from encounter_pipeline import (
    prepare_stitched_tables,
    remap_to_encounters,
    source_ids_for_encounters,
    string_ids,
)


class EncounterPipelineTests(unittest.TestCase):
    def test_string_ids_normalizes_stringified_integer_floats_exactly(self):
        values = pd.Series(
            [
                "100240485329.0",
                "9007199254740993.0",
                "00123.000",
                "9007199254740993",
                "12.5",
                pd.NA,
            ],
            dtype="string",
        )
        normalized = string_ids(values)
        expected = pd.Series(
            [
                "100240485329",
                "9007199254740993",
                "00123",
                "9007199254740993",
                "12.5",
                pd.NA,
            ],
            dtype="string",
        )
        pd.testing.assert_series_equal(normalized, expected)

    def test_stitch_consolidate_and_remap_large_ids(self):
        large_id = 2**53 + 1
        source_ids = [large_id + offset for offset in range(4)] + [9001]
        patient_ids = ["p1"] * 4 + ["p2"]
        admissions = pd.to_datetime(
            [
                "2024-01-01 08:00",
                "2024-01-01 15:00",  # Five hours after source 1 discharge.
                "2024-01-02 16:00",  # Four hours after source 2 discharge.
                "2024-01-04 08:00",  # Beyond six hours: a separate block.
                "2024-01-01 09:00",
            ]
        )
        discharges = pd.to_datetime(
            [
                "2024-01-01 10:00",
                "2024-01-02 12:00",
                "2024-01-02 18:00",
                "2024-01-04 10:00",
                "2024-01-01 11:00",
            ]
        )
        hosp = pd.DataFrame(
            {
                "hospitalization_id": pd.Series(source_ids, dtype="int64"),
                "patient_id": patient_ids,
                "admission_dttm": admissions,
                "discharge_dttm": discharges,
                "age_at_admission": [60, 61, 62, 63, 40],
                "admission_type_category": ["ed"] * 5,
                "admission_type_name": ["Emergency"] * 5,
                "discharge_category": ["home", "home", "SNF", "home", "home"],
                "discharge_name": ["Home", "Home", "Facility", "Home", "Home"],
            }
        )
        adt = pd.DataFrame(
            {
                "hospitalization_id": pd.Series(source_ids, dtype="int64"),
                "in_dttm": admissions,
                "out_dttm": discharges,
                "location_category": ["ed", "icu", "ward", "ward", "ed"],
                "hospital_id": ["h1"] * 5,
            }
        )

        stitched_hosp, stitched_adt, mapping, qc = prepare_stitched_tables(
            hosp, adt, "RUSH", time_interval=6
        )
        self.assertEqual(qc["n_source_hospitalizations"], 5)
        self.assertEqual(qc["n_encounter_blocks"], 3)
        self.assertEqual(qc["n_multi_source_encounter_blocks"], 1)
        self.assertEqual(qc["max_source_hospitalizations_per_block"], 3)
        self.assertEqual(len(stitched_adt), len(adt))

        p1_rows = stitched_hosp.loc[stitched_hosp["patient_id"].eq("p1")]
        self.assertEqual(len(p1_rows), 2)
        combined = p1_rows.loc[p1_rows["source_hospitalization_count"].eq(3)].iloc[0]
        self.assertEqual(combined["admission_dttm"], pd.Timestamp("2024-01-01 08:00"))
        self.assertEqual(combined["discharge_dttm"], pd.Timestamp("2024-01-02 18:00"))
        self.assertEqual(combined["age_at_admission"], 60)
        self.assertEqual(combined["discharge_category"], "SNF")

        expected_sources = [str(value) for value in source_ids[:3]]
        selected_sources = source_ids_for_encounters(
            pd.DataFrame({"hospitalization_id": [combined["hospitalization_id"]]}),
            mapping,
        )
        self.assertEqual(selected_sources, expected_sources)

        events = pd.DataFrame(
            {
                "hospitalization_id": pd.Series(source_ids[:3], dtype="int64"),
                "value": [1, 2, 3],
            }
        )
        remapped = remap_to_encounters(events, mapping)
        self.assertEqual(remapped["value"].sum(), 6)
        self.assertEqual(
            remapped["hospitalization_id"].unique().tolist(),
            [combined["hospitalization_id"]],
        )
        self.assertNotIn(float(2**53 + 1), set(remapped["source_hospitalization_id"]))

        unknown = pd.DataFrame(
            {"hospitalization_id": ["missing", pd.NA, ""], "value": [1, 2, 3]}
        )
        with self.assertRaisesRegex(ValueError, "unmapped"):
            remap_to_encounters(unknown, mapping)
        dropped = remap_to_encounters(unknown, mapping, require_all_mapped=False)
        self.assertTrue(dropped.empty)
        self.assertFalse(
            dropped[["hospitalization_id", "encounter_block"]].isna().any().any()
        )

    def test_consolidation_uses_coherent_boundary_rows(self):
        hosp = pd.DataFrame(
            {
                "hospitalization_id": ["a", "b", "c"],
                "patient_id": ["p", "p", "p"],
                "admission_dttm": pd.to_datetime(
                    ["2024-01-01 08:00", "2024-01-01 15:00", "2024-01-01 23:00"]
                ),
                "discharge_dttm": pd.to_datetime(
                    ["2024-01-01 10:00", "2024-01-01 18:00", None]
                ),
                "age_at_admission": [None, 17, 99],
                "admission_type_category": ["ed_first", "ward_second", "icu_third"],
                "discharge_category": ["home_first", "home_second", "unknown_third"],
            }
        )
        adt = pd.DataFrame(
            {
                "hospitalization_id": ["a", "b", "c"],
                "in_dttm": hosp["admission_dttm"],
                "out_dttm": hosp["discharge_dttm"],
                "location_category": ["ed", "ward", "icu"],
                "hospital_id": ["h", "h", "h"],
            }
        )
        stitched, _, _, _ = prepare_stitched_tables(hosp, adt, "test", 6)
        self.assertEqual(len(stitched), 1)
        row = stitched.iloc[0]
        self.assertTrue(pd.isna(row["age_at_admission"]))
        self.assertEqual(row["admission_type_category"], "ed_first")
        self.assertEqual(row["discharge_category"], "home_second")
        self.assertEqual(row["discharge_dttm"], pd.Timestamp("2024-01-01 18:00"))

    def test_clifpy_timezone_representation_is_preserved(self):
        hosp = pd.DataFrame(
            {
                "hospitalization_id": ["a"],
                "patient_id": ["p"],
                "admission_dttm": pd.to_datetime(["2024-01-01 08:00"]).tz_localize("US/Central"),
                "discharge_dttm": pd.to_datetime(["2024-01-01 10:00"]).tz_localize("US/Central"),
                "age_at_admission": [50],
                "admission_type_category": ["ed"],
                "discharge_category": ["home"],
            }
        )
        adt = pd.DataFrame(
            {
                "hospitalization_id": ["a"],
                "in_dttm": hosp["admission_dttm"],
                "out_dttm": hosp["discharge_dttm"],
                "location_category": ["ed"],
                "hospital_id": ["h"],
            }
        )
        stitched, stitched_adt, _, _ = prepare_stitched_tables(hosp, adt, "test", 6)
        self.assertIsNotNone(stitched["admission_dttm"].dt.tz)
        self.assertIsNotNone(stitched_adt["in_dttm"].dt.tz)
        self.assertEqual(stitched.loc[0, "admission_dttm"], hosp.loc[0, "admission_dttm"])

    def test_six_hour_boundary_is_inclusive(self):
        hosp = pd.DataFrame(
            {
                "hospitalization_id": ["a", "b"],
                "patient_id": ["p", "p"],
                "admission_dttm": pd.to_datetime(["2024-01-01 00:00", "2024-01-01 16:00"]),
                "discharge_dttm": pd.to_datetime(["2024-01-01 10:00", "2024-01-01 18:00"]),
                "age_at_admission": [50, 50],
                "admission_type_category": ["ed", "ed"],
                "discharge_category": ["home", "home"],
            }
        )
        adt = pd.DataFrame(
            {
                "hospitalization_id": ["a", "b"],
                "in_dttm": hosp["admission_dttm"],
                "out_dttm": hosp["discharge_dttm"],
                "location_category": ["ed", "ward"],
                "hospital_id": ["h", "h"],
            }
        )
        _, _, mapping, qc = prepare_stitched_tables(hosp, adt, "test", 6)
        self.assertEqual(qc["n_encounter_blocks"], 1)
        self.assertEqual(mapping["hospitalization_id"].nunique(), 1)


if __name__ == "__main__":
    unittest.main()
