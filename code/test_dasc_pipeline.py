"""Focused synthetic checks for the calendar-day DASC implementation."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from dasc_pipeline import (
    NO_ADT_COVERAGE,
    build_dasc_daily_input,
    build_first_icu_stay_days,
    calculate_daily_dot,
    filter_daily_by_location,
    get_antibiotic_metadata,
    load_dasc_reference,
    run_dasc_regimens,
    validate_dasc_daily_input,
)


ROOT = Path(__file__).resolve().parents[1]


class DascPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = load_dasc_reference(ROOT / "Antibiotic Spectrum/carry_forward_dosing.csv")
        cls.antibiotics = get_antibiotic_metadata(cls.reference)["med_category"].tolist()

    def _cohort(self):
        return pd.DataFrame(
            {
                "patient_id": ["p1", "p2"],
                "hospitalization_id": ["100", "200"],
                "admission_dttm": pd.to_datetime(
                    ["2024-01-01 23:30", "2024-02-01 10:00"]
                ),
                "discharge_dttm": pd.to_datetime(
                    ["2024-01-03 08:00", "2024-02-01 18:00"]
                ),
                "start_dttm": pd.to_datetime(
                    ["2024-01-02 02:00", "2024-02-01 11:00"]
                ),
                "end_dttm": pd.to_datetime(
                    ["2024-01-02 12:00", "2024-02-01 12:00"]
                ),
                "age_at_admission": [60, 50],
                "sex_category": ["Male", "Female"],
            }
        )

    @staticmethod
    def _empty_events(columns):
        return pd.DataFrame({column: pd.Series(dtype="object") for column in columns})

    def test_first_icu_days_are_contiguous_strict_first_stay_and_capped(self):
        records = []
        start = pd.Timestamp("2024-04-01 09:30")
        end = pd.Timestamp("2024-04-20 18:00")
        for day in range(1, 17):
            date = pd.Timestamp("2024-04-01") + pd.Timedelta(days=day - 1)
            records.append(
                {
                    "hospitalization_id": "cap",
                    "calendar_date": date,
                    "first_icu_start_dttm": start,
                    "first_icu_end_dttm": end,
                    "n_locations": 1,
                    "location_1": "icu",
                    "location_2": None,
                }
            )

        first_stay_locations = [
            ["ward", None],            # Before first ICU day.
            ["procedural", "icu"],     # ICU in any ordered position.
            ["icu", "procedural"],     # Combined ICU + procedural counts.
            ["ward", None],            # Stop before this non-ICU day.
            ["icu", None],             # Later ICU readmission must not restart.
        ]
        for day, locations in enumerate(first_stay_locations, start=1):
            date = pd.Timestamp("2024-05-01") + pd.Timedelta(days=day - 1)
            records.append(
                {
                    "hospitalization_id": "gap",
                    "calendar_date": date,
                    "first_icu_start_dttm": date if day == 2 else pd.Timestamp("2024-05-02 03:00"),
                    "first_icu_end_dttm": pd.Timestamp("2024-05-05 12:00"),
                    "n_locations": sum(value is not None for value in locations),
                    "location_1": locations[0],
                    "location_2": locations[1],
                }
            )

        # Correct the repeated first-ICU start timestamp for the encounter.
        for record in records:
            if record["hospitalization_id"] == "gap":
                record["first_icu_start_dttm"] = pd.Timestamp("2024-05-02 03:00")

        selected = build_first_icu_stay_days(pd.DataFrame(records))
        capped = selected.loc[selected["hospitalization_id"].eq("cap")]
        self.assertEqual(capped["icu_day"].tolist(), list(range(1, 15)))
        self.assertEqual(len(capped), 14)

        gap = selected.loc[selected["hospitalization_id"].eq("gap")]
        self.assertEqual(gap["calendar_date"].tolist(), [
            pd.Timestamp("2024-05-02"),
            pd.Timestamp("2024-05-03"),
        ])
        self.assertEqual(gap["icu_day"].tolist(), [1, 2])
        self.assertTrue(gap["location_2"].eq("icu").iloc[0])

    def test_first_icu_days_reject_missing_icu_on_start_date(self):
        daily = pd.DataFrame(
            {
                "hospitalization_id": ["x"],
                "calendar_date": pd.to_datetime(["2024-01-01"]),
                "first_icu_start_dttm": pd.to_datetime(["2024-01-01 10:00"]),
                "first_icu_end_dttm": pd.to_datetime(["2024-01-02 10:00"]),
                "location_1": ["ward"],
            }
        )
        with self.assertRaisesRegex(ValueError, "first ICU date has no ICU"):
            build_first_icu_stay_days(daily)

    def test_daily_input_boundaries_actions_and_renal_metadata(self):
        meds = pd.DataFrame(
            {
                "hospitalization_id": ["100"] * 6,
                "admin_dttm": pd.to_datetime(
                    [
                        "2024-01-01 23:00",  # Before admission: exclude.
                        "2024-01-01 23:45",  # Include.
                        "2024-01-02 00:15",  # not_given: exclude.
                        "2024-01-02 01:00",  # Null dose: exclude.
                        "2024-01-03 07:00",  # Bolus on discharge day: include.
                        "2024-01-03 09:00",  # After discharge: exclude.
                    ]
                ),
                "med_category": [
                    "vancomycin",
                    "vancomycin",
                    "piperacillin_tazobactam",
                    "cefepime",
                    "levofloxacin",
                    "cefepime",
                ],
                "med_dose": [1, 1, 1, np.nan, 1, 1],
                "mar_action_category": [
                    "given", "given", "not_given", "given", "bolus", "given",
                ],
            }
        )
        creatinine = pd.DataFrame(
            {
                "hospitalization_id": ["100", "100"],
                "lab_result_dttm": pd.to_datetime(
                    ["2024-01-02 01:00", "2024-01-02 12:00"]
                ),
                "lab_value_numeric": [1.0, 2.0],
            }
        )
        weights = pd.DataFrame(
            {
                "hospitalization_id": ["100", "100"],
                "recorded_dttm": pd.to_datetime(
                    ["2024-01-02 01:00", "2024-01-03 01:00"]
                ),
                "vital_value": [70.0, 90.0],
            }
        )
        crrt = pd.DataFrame(
            {
                "hospitalization_id": [100.0, 100.0],  # RUSH CRRT uses numeric IDs.
                "recorded_dttm": pd.to_datetime(
                    ["2024-01-01 23:40", "2024-01-03 01:00"]
                ),
                "crrt_mode_category": ["cvvhd", "cvvhd"],
            }
        )
        adt = pd.DataFrame(
            {
                "hospitalization_id": ["100"] * 7,
                "in_dttm": pd.to_datetime(
                    [
                        "2024-01-01 22:00",  # Clipped to admission.
                        "2024-01-01 23:45",  # Ends at midnight: day 1 only.
                        "2024-01-02 00:00",
                        "2024-01-02 01:00",  # Overlaps two calendar dates.
                        "2024-01-02 11:00",
                        "2024-01-03 07:00",  # Clipped to 08:00 discharge.
                        "2024-01-03 07:30",  # Zero-length stay: exclude.
                    ]
                ),
                "out_dttm": pd.to_datetime(
                    [
                        "2024-01-01 23:40",
                        "2024-01-02 00:00",
                        "2024-01-02 12:00",
                        "2024-01-03 07:00",
                        "2024-01-02 12:00",
                        "2024-01-03 09:00",
                        "2024-01-03 07:30",
                    ]
                ),
                "location_category": [
                    "ed", "icu", "ward", "procedural", "icu", "hospice", "psych",
                ],
            }
        )
        daily = build_dasc_daily_input(
            self._cohort(), meds, creatinine, weights, crrt, self.reference, adt
        )
        self.assertEqual(len(daily), 4)
        first = daily[daily.hospitalization_id.eq("100")].set_index("hospital_day")
        self.assertEqual(first.loc[1, "vancomycin"], 1)
        self.assertEqual(first.loc[1, "cefepime"], 0)
        self.assertEqual(first.loc[2, "piperacillin_tazobactam"], 0)
        self.assertEqual(first.loc[2, "cefepime"], 0)
        self.assertEqual(first.loc[3, "levofloxacin"], 1)
        self.assertEqual(first.loc[3, "cefepime"], 0)
        self.assertTrue(pd.isna(first.loc[1, "creatinine_for_crcl"]))
        self.assertEqual(first.loc[2, "creatinine_daily_max"], 2.0)
        self.assertTrue(pd.isna(first.loc[3, "creatinine_daily_max"]))
        self.assertEqual(first.loc[3, "creatinine_for_crcl"], 2.0)  # LOCF
        self.assertEqual(first.loc[2, "median_weight_kg"], 80.0)
        self.assertAlmostEqual(first.loc[2, "crcl_ml_min"], 80 * 80 / (72 * 2))
        # Two isolated CVVHD records are two separate run-final days, not just
        # one hospital-wide final CVVHD date.
        self.assertEqual(first.loc[1, "cvvhd_final_day"], 1)
        self.assertEqual(first.loc[2, "cvvhd_final_day"], 0)
        self.assertEqual(first.loc[3, "cvvhd_final_day"], 1)
        self.assertEqual(first.loc[1, "n_locations"], 2)
        self.assertEqual(first.loc[1, ["location_1", "location_2"]].tolist(), ["ed", "icu"])
        self.assertEqual(first.loc[2, "n_locations"], 3)
        self.assertEqual(
            first.loc[2, ["location_1", "location_2", "location_3"]].tolist(),
            ["ward", "procedural", "icu"],
        )
        self.assertEqual(
            first.loc[3, ["location_1", "location_2"]].tolist(),
            ["procedural", "hospice"],
        )
        self.assertEqual(first.loc[3, "n_locations"], 2)
        second = daily[daily.hospitalization_id.eq("200")]
        self.assertEqual(second["hospital_day"].tolist(), [1])
        self.assertEqual(second["n_locations"].tolist(), [0])
        self.assertEqual(second[self.antibiotics].to_numpy().sum(), 0)

        truncated = daily.loc[
            ~(
                daily["hospitalization_id"].eq("100")
                & daily["hospital_day"].eq(3)
            )
        ].copy()
        with self.assertRaisesRegex(ValueError, "does not reach discharge"):
            validate_dasc_daily_input(truncated, self.antibiotics)

    def test_large_integer_id_and_full_coverage_validation(self):
        large_id = 2**53 + 1
        cohort = pd.DataFrame(
            {
                "hospitalization_id": [str(large_id)],
                "admission_dttm": pd.to_datetime(["2024-01-01"]),
                "discharge_dttm": pd.to_datetime(["2024-01-01 23:59"]),
                "age_at_admission": [50],
                "sex_category": ["Male"],
            }
        )
        empty_meds = self._empty_events(
            ["hospitalization_id", "admin_dttm", "med_category", "med_dose", "mar_action_category"]
        )
        empty_cr = self._empty_events(
            ["hospitalization_id", "lab_result_dttm", "lab_value_numeric"]
        )
        empty_weight = self._empty_events(
            ["hospitalization_id", "recorded_dttm", "vital_value"]
        )
        crrt = pd.DataFrame(
            {
                "hospitalization_id": pd.Series([large_id], dtype="int64"),
                "recorded_dttm": pd.to_datetime(["2024-01-01 12:00"]),
                "crrt_mode_category": ["cvvhd"],
            }
        )
        empty_adt = self._empty_events(
            ["hospitalization_id", "in_dttm", "out_dttm", "location_category"]
        )
        daily = build_dasc_daily_input(
            cohort, empty_meds, empty_cr, empty_weight, crrt, self.reference, empty_adt
        )
        self.assertEqual(daily.loc[0, "hospitalization_id"], str(large_id))
        self.assertEqual(daily.loc[0, "rrt_cvvhd"], 1)
        qc = validate_dasc_daily_input(daily, self.antibiotics, [str(large_id)])
        self.assertEqual(qc["n_calendar_days"], 1)
        self.assertEqual(qc["n_days_without_adt_location"], 1)

    def test_more_than_five_locations_and_any_position_filter(self):
        categories = ["ed", "icu", "ward", "procedural", "stepdown", "psych"]
        adt = pd.DataFrame(
            {
                "hospitalization_id": ["200"] * 6 + ["100", "100"],
                "in_dttm": list(pd.date_range("2024-02-01 10:00", periods=6, freq="h"))
                + [pd.NaT, pd.Timestamp("2024-01-02 10:00")],
                "out_dttm": list(pd.date_range("2024-02-01 11:00", periods=6, freq="h"))
                + [pd.Timestamp("2024-01-02 11:00"), pd.NaT],
                "location_category": categories + ["ed", "icu"],
            }
        )
        empty_meds = self._empty_events(
            ["hospitalization_id", "admin_dttm", "med_category", "med_dose", "mar_action_category"]
        )
        empty_cr = self._empty_events(
            ["hospitalization_id", "lab_result_dttm", "lab_value_numeric"]
        )
        empty_weight = self._empty_events(
            ["hospitalization_id", "recorded_dttm", "vital_value"]
        )
        empty_crrt = self._empty_events(
            ["hospitalization_id", "recorded_dttm", "crrt_mode_category"]
        )
        daily = build_dasc_daily_input(
            self._cohort(),
            empty_meds,
            empty_cr,
            empty_weight,
            empty_crrt,
            self.reference,
            adt,
        )
        located = daily.loc[daily["hospitalization_id"].eq("200")].iloc[0]
        self.assertEqual(located["n_locations"], 6)
        self.assertEqual(
            located[[f"location_{index}" for index in range(1, 7)]].tolist(),
            categories,
        )
        self.assertNotIn("location_7", daily.columns)
        self.assertTrue(
            daily.loc[daily["hospitalization_id"].eq("100"), "n_locations"].eq(0).all(),
            "ADT stays missing in_dttm or out_dttm must not become full-stay coverage",
        )

        self.assertEqual(len(filter_daily_by_location(daily, ["psych"])), 1)
        self.assertEqual(
            len(filter_daily_by_location(daily, ["icu", "ward"])),
            1,
            "Multiple selected categories must not duplicate a matching day",
        )
        self.assertEqual(
            len(filter_daily_by_location(daily, [NO_ADT_COVERAGE])),
            3,
        )
        self.assertEqual(len(filter_daily_by_location(daily)), len(daily))
        with self.assertRaisesRegex(ValueError, "Unknown ADT location"):
            filter_daily_by_location(daily, ["not_a_location"])

    def _daily_for_regimen(self, admins, crcl=80.0, mode="none", final_cvvhd=False):
        n_days = len(admins)
        data = {
            "hospitalization_id": ["test"] * n_days,
            "admission_dttm": pd.to_datetime(["2024-01-01"] * n_days),
            "discharge_dttm": pd.to_datetime([f"2024-01-{n_days:02d}"] * n_days),
            "calendar_date": pd.date_range("2024-01-01", periods=n_days),
            "hospital_day": np.arange(1, n_days + 1),
            "crcl_ml_min": [crcl] * n_days,
            "rrt_cvvhd": np.zeros(n_days, dtype=np.int8),
            "rrt_avvh": np.zeros(n_days, dtype=np.int8),
            "rrt_cvvh": np.zeros(n_days, dtype=np.int8),
            "rrt_scuf": np.zeros(n_days, dtype=np.int8),
            "rrt_ihd": np.zeros(n_days, dtype=np.int8),
            "rrt_other": np.zeros(n_days, dtype=np.int8),
            "cvvhd_final_day": np.zeros(n_days, dtype=np.int8),
        }
        for antibiotic in self.antibiotics:
            data[antibiotic] = np.zeros(n_days, dtype=np.int8)
        for day, drugs in enumerate(admins):
            for drug in drugs:
                data[drug][day] = 1
        if mode != "none":
            data[f"rrt_{mode}"][0] = 1
        if final_cvvhd:
            data["cvvhd_final_day"][0] = 1
        return pd.DataFrame(data)

    def test_inclusive_carry_forward_and_expire(self):
        result = run_dasc_regimens(
            self._daily_for_regimen([["levofloxacin"], [], []], crcl=40),
            self.reference,
        )
        self.assertEqual(result["daily_asc"].tolist(), [12, 12, 0])
        self.assertEqual(result["carryforward__levofloxacin"].tolist(), [0, 1, 0])

        dot = calculate_daily_dot(
            self._daily_for_regimen([["levofloxacin"], [], []], crcl=40),
            result,
            self.reference,
        )
        self.assertEqual(dot.loc[0, "levofloxacin"], 1)  # Actual administration only.
        self.assertEqual(dot.loc[0, "PD"], 3)
        self.assertEqual(dot.loc[0, "ANTIBIOTIC_FREE"], 1)

    def test_readministration_resets_window(self):
        result = run_dasc_regimens(
            self._daily_for_regimen(
                [["levofloxacin"], ["levofloxacin"], []], crcl=40
            ),
            self.reference,
        )
        # Day 1 CrCl 40 gives two days. Make day 2 CrCl 80, resetting to one.
        daily = self._daily_for_regimen(
            [["levofloxacin"], ["levofloxacin"], []], crcl=40
        )
        daily.loc[1, "crcl_ml_min"] = 80
        result = run_dasc_regimens(daily, self.reference)
        self.assertEqual(result["daily_asc"].tolist(), [12, 12, 0])

    def test_switch_suppresses_nonexempt_prior_drug(self):
        result = run_dasc_regimens(
            self._daily_for_regimen(
                [["meropenem"], ["meropenem", "cefepime"], ["cefepime"]]
            ),
            self.reference,
        )
        self.assertEqual(result["raw_dasc"].tolist(), [12, 20, 8])
        self.assertEqual(result["daily_asc"].tolist(), [12, 8, 8])
        self.assertEqual(result.loc[1, "suppressed_by_switch"], "meropenem")
        self.assertEqual(result.loc[2, "effective_regimen"], "cefepime")

    def test_location_filter_does_not_recompute_or_alter_dasc(self):
        daily = self._daily_for_regimen(
            [["meropenem"], ["meropenem", "cefepime"], ["cefepime"]]
        )
        daily["n_locations"] = np.array([1, 2, 1], dtype=np.int16)
        daily["location_1"] = ["icu", "ward", "icu"]
        daily["location_2"] = pd.Series([pd.NA, "icu", pd.NA], dtype="string")
        full = run_dasc_regimens(daily, self.reference)
        selected = filter_daily_by_location(full, ["ward"])
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected.iloc[0]["daily_asc"], full.iloc[1]["daily_asc"])
        self.assertEqual(
            selected.iloc[0]["suppressed_by_switch"],
            full.iloc[1]["suppressed_by_switch"],
        )
        # ICU occurs on all three dates (including location_2 on day 2); adding
        # ward still returns only the same three unique encounter/date rows.
        self.assertEqual(len(filter_daily_by_location(full, ["icu"])), 3)
        self.assertEqual(len(filter_daily_by_location(full, ["icu", "ward"])), 3)

    def test_prior_drug_administered_tomorrow_is_retained(self):
        result = run_dasc_regimens(
            self._daily_for_regimen(
                [["meropenem"], ["meropenem", "cefepime"], ["meropenem", "cefepime"]]
            ),
            self.reference,
        )
        self.assertEqual(result["daily_asc"].tolist(), [12, 20, 20])
        self.assertEqual(result.loc[1, "suppressed_by_switch"], "")

    def test_readministration_clears_suppression(self):
        result = run_dasc_regimens(
            self._daily_for_regimen(
                [
                    ["meropenem"],
                    ["meropenem", "cefepime"],
                    ["cefepime"],
                    ["meropenem"],
                ]
            ),
            self.reference,
        )
        self.assertEqual(result.loc[1, "effective__meropenem"], 0)
        self.assertEqual(result.loc[2, "effective__meropenem"], 0)
        self.assertEqual(result.loc[3, "effective__meropenem"], 1)
        self.assertEqual(result.loc[3, "effective_regimen"], "meropenem")

    def test_exempt_prior_drug_is_retained(self):
        result = run_dasc_regimens(
            self._daily_for_regimen(
                [["vancomycin"], ["vancomycin", "cefepime"], ["cefepime"]]
            ),
            self.reference,
        )
        self.assertEqual(result["daily_asc"].tolist(), [5, 13, 8])
        self.assertEqual(result.loc[1, "suppressed_by_switch"], "")

    def test_final_day_has_no_sustained_switch_confirmation(self):
        result = run_dasc_regimens(
            self._daily_for_regimen(
                [["meropenem"], ["meropenem", "cefepime"]]
            ),
            self.reference,
        )
        self.assertEqual(result["daily_asc"].tolist(), [12, 20])
        self.assertEqual(result.loc[1, "suppressed_by_switch"], "")

    def test_rrt_selection(self):
        continuing = run_dasc_regimens(
            self._daily_for_regimen([["levofloxacin"], []], crcl=40, mode="cvvhd"),
            self.reference,
        )
        final = run_dasc_regimens(
            self._daily_for_regimen(
                [["levofloxacin"], []], crcl=40, mode="cvvhd", final_cvvhd=True
            ),
            self.reference,
        )
        avvh = run_dasc_regimens(
            self._daily_for_regimen([["levofloxacin"], []], crcl=40, mode="avvh"),
            self.reference,
        )
        self.assertEqual(continuing["daily_asc"].tolist(), [12, 0])
        self.assertEqual(final["daily_asc"].tolist(), [12, 12])
        self.assertEqual(avvh["daily_asc"].tolist(), [12, 12])

    def test_scuf_ihd_and_mixed_mode_precedence(self):
        scuf = run_dasc_regimens(
            self._daily_for_regimen([["cefadroxil"], []], crcl=5, mode="scuf"),
            self.reference,
        )
        ihd = run_dasc_regimens(
            self._daily_for_regimen([["cefadroxil"], []], crcl=5, mode="ihd"),
            self.reference,
        )
        self.assertEqual(scuf["daily_asc"].tolist(), [3, 0])  # Lowest CrCl band.
        self.assertEqual(ihd["daily_asc"].tolist(), [3, 3])  # Anephric/HD.

        mixed = self._daily_for_regimen(
            [["cefadroxil"], []], crcl=5, mode="cvvhd", final_cvvhd=True
        )
        mixed.loc[0, "rrt_avvh"] = 1
        mixed_result = run_dasc_regimens(mixed, self.reference)
        # The decision tree evaluates run-final CVVHD before AVVH.
        self.assertEqual(mixed_result["daily_asc"].tolist(), [3, 0])

    def test_p1_combination_deescalation_reference_example(self):
        admins = [
            ["meropenem", "vancomycin"],
            ["cefepime", "meropenem", "vancomycin"],
            ["cefepime"],
            ["cefepime", "ceftriaxone", "linezolid", "metronidazole", "vancomycin"],
            ["ceftriaxone", "linezolid", "metronidazole"],
            ["ceftriaxone", "linezolid", "metronidazole"],
            ["ceftriaxone", "linezolid", "metronidazole"],
            ["ceftriaxone", "linezolid", "meropenem", "metronidazole"],
            ["linezolid", "meropenem"],
            ["linezolid", "meropenem"],
            ["linezolid", "meropenem"],
            [],
        ]
        daily = self._daily_for_regimen(admins)
        daily["crcl_ml_min"] = [
            13.9, 11.0, 10.7, 9.9, 9.8, 9.4, 8.7, 8.0, 14.3, 14.3, 28.6, 28.6
        ]
        result = run_dasc_regimens(daily, self.reference)
        self.assertEqual(
            result["daily_asc"].tolist(),
            [17, 13, 13, 19, 19, 14, 14, 18, 18, 18, 18, 0],
        )
        self.assertEqual(
            result["raw_dasc"].tolist(),
            [17, 25, 8, 27, 14, 14, 14, 26, 18, 18, 18, 0],
        )

    def test_p2_monotherapy_narrowing_reference_example(self):
        admins = [
            ["piperacillin_tazobactam"],
            ["piperacillin_tazobactam"],
            ["piperacillin_tazobactam"],
            ["ampicillin_sulbactam", "piperacillin_tazobactam"],
            ["ampicillin_sulbactam"],
            ["ampicillin_sulbactam"],
            ["ampicillin_sulbactam"],
            ["ampicillin_sulbactam"],
            ["ampicillin_sulbactam"],
            ["ampicillin_sulbactam"],
            ["ampicillin_sulbactam"],
            ["ampicillin_sulbactam"],
        ]
        daily = self._daily_for_regimen(admins)
        daily["crcl_ml_min"] = [
            56.1, 47.4, 47.4, 46.7, 56.1, 55.2, 55.2, 54.3, 50.2, 57.0, 45.5, 50.2
        ]
        result = run_dasc_regimens(daily, self.reference)
        self.assertEqual(result["daily_asc"].tolist(), [11, 11, 11] + [8] * 9)
        self.assertEqual(
            result["raw_dasc"].tolist(), [11, 11, 11, 19] + [8] * 8
        )
        self.assertEqual(result.loc[3, "suppressed_by_switch"], "piperacillin_tazobactam")

    def test_p3b_extended_interval_reference_example(self):
        admins = [
            ["piperacillin_tazobactam", "vancomycin"],
            ["piperacillin_tazobactam", "vancomycin"],
            ["piperacillin_tazobactam"],
            ["vancomycin"],
            ["levofloxacin"],
            ["vancomycin"],
            [],
            ["vancomycin"],
            [],
            ["vancomycin"],
            [],
        ]
        daily = self._daily_for_regimen(admins)
        daily["crcl_ml_min"] = [
            12.5, 12.8, 13.2, 12.5, 13.1, 13.6, 14.5, 14.9, 16.8, 18.8, 22.8
        ]
        result = run_dasc_regimens(daily, self.reference)
        self.assertEqual(
            result["daily_asc"].tolist(),
            [16, 16, 16, 5, 17, 17, 5, 5, 5, 5, 5],
        )
        self.assertEqual(
            result["raw_dasc"].tolist(), [16, 16, 11, 5, 12, 5, 0, 5, 0, 5, 0]
        )
        self.assertEqual(result.loc[5, "carryforward__levofloxacin"], 1)
        self.assertEqual(result.loc[6, "effective__levofloxacin"], 0)

    def test_p4_repeated_crrt_runs_reference_example(self):
        admins = [
            ["piperacillin_tazobactam", "vancomycin"],
            ["piperacillin_tazobactam"],
            ["piperacillin_tazobactam"],
            ["piperacillin_tazobactam"],
            ["ceftriaxone", "piperacillin_tazobactam"],
            ["ceftriaxone"],
            ["ceftriaxone"],
            ["ceftriaxone"],
            ["ceftriaxone"],
            ["levofloxacin"],
            [],
            ["levofloxacin"],
            [],
            ["levofloxacin"],
            [],
            ["piperacillin_tazobactam"],
            ["piperacillin_tazobactam"],
            ["piperacillin_tazobactam"],
            ["piperacillin_tazobactam"],
            [],
        ]
        daily = self._daily_for_regimen(admins)
        daily["crcl_ml_min"] = [
            11.0, 24.3, 39.0, 49.0, 50.1, 67.3, 27.7, 23.9, 30.7, 40.8,
            33.0, 23.9, 18.3, 24.1, 18.7, 16.7, 22.4, 36.8, 38.3, 38.3,
        ]
        cvvhd_days = {1, 2, 3, 4, 5, 6, 8, 9, 10, 16, 17, 18, 19}
        final_cvvhd_days = {6, 10, 19}
        daily.loc[[12], "rrt_avvh"] = 1  # Hospital day 13.
        for day in cvvhd_days:
            daily.loc[day - 1, "rrt_cvvhd"] = 1
        for day in final_cvvhd_days:
            daily.loc[day - 1, "cvvhd_final_day"] = 1

        result = run_dasc_regimens(daily, self.reference)
        self.assertEqual(
            result["daily_asc"].tolist(),
            [16, 11, 11, 11, 6, 6, 6, 6, 6, 12, 12, 12, 12, 12, 12, 11, 11, 11, 11, 0],
        )
        self.assertEqual(
            result["raw_dasc"].tolist(),
            [16, 11, 11, 11, 17, 6, 6, 6, 6, 12, 0, 12, 0, 12, 0, 11, 11, 11, 11, 0],
        )

    def test_unknown_renal_state_is_explicit_one_day_fallback(self):
        for mode, crcl in [("cvvh", 40), ("none", np.nan)]:
            daily = self._daily_for_regimen([["levofloxacin"], []], crcl=crcl, mode=mode)
            result = run_dasc_regimens(daily, self.reference)
            self.assertEqual(result["daily_asc"].tolist(), [12, 0])
            self.assertEqual(result.loc[0, "n_cfd_fallback_administrations"], 1)


if __name__ == "__main__":
    unittest.main()
