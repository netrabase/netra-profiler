"""
The NetraBase Data and Schema Diff Engine.

This module performs O(1) threshold-based comparisons between two NetraProfile JSON contracts.
It detects structural schema changes, volume shifts, and statistical drift without requiring
access to the underlying raw data.
"""

import datetime
import time
from typing import Any, TypeGuard

from netra_profiler import __version__
from netra_profiler.config import DiffConfig
from netra_profiler.types import (
    ColumnMetrics,
    DiffAlert,
    DiffReport,
    NetraProfile,
)

DELTA_MESSAGE_THRESHOLD = 5.0


def _is_real_number(value: Any) -> TypeGuard[int | float]:
    """Returns True for int/float values, explicitly excluding booleans."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _format_shift_message(
    label: str,
    reference_value: int | float,
    target_value: int | float,
    delta: float,
) -> str:
    """Formats a shift message, using multipliers only when both values are positive."""
    if delta == float("inf"):
        return f"{label} shifted from 0 to {target_value}."

    if delta >= DELTA_MESSAGE_THRESHOLD and reference_value > 0 and target_value > 0:
        multiplier = target_value / reference_value
        return f"{label} spiked by {multiplier:.1f}x (from {reference_value} to {target_value})."

    direction = "increased" if target_value > reference_value else "decreased"
    return f"{label} {direction} by {delta:.1%} (from {reference_value} to {target_value})."


class DiffEngine:
    """
    Executes rule-based threshold diffing between a Reference Profile and a Target Profile.
    """

    def __init__(
        self,
        reference_profile: NetraProfile,
        target_profile: NetraProfile,
        config: DiffConfig | None = None,
    ):
        """
        Initializes the DiffEngine with two finalized profiles.

        Args:
            reference_profile: The baseline Profile (e.g., Yesterday's data).
            target_profile: The new Profile to be evaluated (e.g., Today's data).
            config: The threshold configurations.
        """

        self.reference = reference_profile
        self.target = target_profile
        self.config = config or DiffConfig()

        self.reference_columns: dict[str, ColumnMetrics] = self.reference.get("columns", {})
        self.target_columns: dict[str, ColumnMetrics] = self.target.get("columns", {})

        self.alerts: list[DiffAlert] = []
        self.diff_warnings: list[str] = []

    def run(self) -> DiffReport:
        """
        Executes the three-layer diffing architecture.

        Returns:
            A strictly typed `DiffReport` containing all detected anomalies and metadata.
        """

        self.alerts = []
        self.diff_warnings = []

        start_epoch = datetime.datetime.now(datetime.UTC).timestamp()
        start_perf = time.perf_counter()

        # Pre-flight: Check for low-memory mode mismatches or approximate metrics
        self._check_execution_modes()

        # Layer 1: Structural Integrity
        self._check_schema_changes()

        # Layer 2 & 3: Volume, Completeness, and Magnitude
        self._check_dataset_volume()
        self._check_column_metrics()

        end_epoch = datetime.datetime.now(datetime.UTC).timestamp()
        engine_time_seconds = round(time.perf_counter() - start_perf, 4)

        # Construct the final DiffReport
        report: DiffReport = {
            "reference_dataset": self.reference.get("dataset", {}),
            "target_dataset": self.target.get("dataset", {}),
            "alerts": self.alerts,
            "_meta": {
                "created_at": datetime.datetime.now(datetime.UTC).isoformat(),
                "execution_start_epoch": start_epoch,
                "execution_end_epoch": end_epoch,
                "engine_time_seconds": engine_time_seconds,
                "profiler_version": __version__,
                "config_source": "Loaded via CLI/API",
                "diff_warnings": self.diff_warnings,
                "config_warnings": [],
                "pipeline_context": None,  # Will be injected by the CLI orchestrator
            },
        }

        return report

    def _calculate_delta_percentage(self, reference_value: Any, target_value: Any) -> float | None:
        """
        Safely calculates the absolute percentage difference between two scalars.
        """

        if not _is_real_number(reference_value) or not _is_real_number(target_value):
            return None

        # If both are exactly 0, there is 0% shift
        if reference_value == 0 and target_value == 0:
            return 0.0

        if reference_value == 0:
            return float("inf")

        return abs(target_value - reference_value) / abs(reference_value)

    def _check_execution_modes(self) -> None:
        """Records a warning when comparing profiles generated with `--low-memory`."""

        reference_meta: dict[str, Any] = dict(self.reference.get("_meta", {}))
        target_meta: dict[str, Any] = dict(self.target.get("_meta", {}))

        reference_low_memory = bool(reference_meta.get("is_low_memory_run", False))
        target_low_memory = bool(target_meta.get("is_low_memory_run", False))

        if reference_low_memory != target_low_memory:
            self.diff_warnings.append(
                "Mode mismatch: one profile was generated with `--low-memory`. "
                "CARDINALITY_SHIFT compares exact vs. HyperLogLog estimates, and "
                "MEDIAN_SHIFT (p50) checks are skipped."
            )
        elif reference_low_memory and target_low_memory:
            self.diff_warnings.append(
                "Both profiles were generated with `--low-memory`. "
                "CARDINALITY_SHIFT compares HyperLogLog estimates, and "
                "MEDIAN_SHIFT (p50) checks are skipped."
            )

    def _check_schema_changes(self) -> None:
        """
        Detects dropped columns, added columns, and data type mutations.
        """

        schema_level = self.config.get_rule("schema_change_level")
        type_level = self.config.get_rule("type_change_level")

        reference_keys = set(self.reference_columns.keys())
        target_keys = set(self.target_columns.keys())

        # 1. Dropped Columns
        if schema_level:
            dropped_columns = sorted(reference_keys - target_keys)
            for column_name in dropped_columns:
                self.alerts.append(
                    {
                        "column_name": column_name,
                        "diff_type": "COLUMN_DROPPED",
                        "level": schema_level,
                        "metric": "schema",
                        "reference_value": "PRESENT",
                        "target_value": "MISSING",
                        "delta_percentage": None,
                        "message": f"Column '{column_name}' is missing in the target dataset.",
                    }
                )

        # 2. Added Columns
        if schema_level:
            added_columns = sorted(target_keys - reference_keys)
            for column_name in added_columns:
                self.alerts.append(
                    {
                        "column_name": column_name,
                        "diff_type": "COLUMN_ADDED",
                        "level": schema_level,
                        "metric": "schema",
                        "reference_value": "MISSING",
                        "target_value": "PRESENT",
                        "delta_percentage": None,
                        "message": f"New column '{column_name}' was found in the target dataset.",
                    }
                )

        # 3. Data Type Mutations
        if type_level:
            common_columns = sorted(reference_keys.intersection(target_keys))
            for column_name in common_columns:
                reference_type = self.reference_columns[column_name].get("data_type")
                target_type = self.target_columns[column_name].get("data_type")

                if reference_type != target_type:
                    self.alerts.append(
                        {
                            "column_name": column_name,
                            "diff_type": "TYPE_CHANGED",
                            "level": type_level,
                            "metric": "data_type",
                            "reference_value": reference_type,
                            "target_value": target_type,
                            "delta_percentage": None,
                            "message": f"Data type changed from {reference_type} to {target_type}.",
                        }
                    )

    def _check_dataset_volume(self) -> None:
        """Evaluates global row count shifts."""
        threshold = self.config.get_rule("row_count_shift_pct")
        if threshold in (False, None):
            return

        reference_rows = self.reference.get("dataset", {}).get("row_count", 0)
        target_rows = self.target.get("dataset", {}).get("row_count", 0)

        delta = self._calculate_delta_percentage(reference_rows, target_rows)

        if delta is not None and delta > threshold:
            message = _format_shift_message("Total row count", reference_rows, target_rows, delta)
            self.alerts.append(
                {
                    "column_name": "TABLE",
                    "diff_type": "VOLUME_SHIFT",
                    "level": "WARNING",
                    "metric": "row_count",
                    "reference_value": reference_rows,
                    "target_value": target_rows,
                    "delta_percentage": "Infinity" if delta == float("inf") else delta,
                    "message": message,
                }
            )

    def _check_column_metrics(self) -> None:
        """
        Evaluates completeness and scalar magnitude shifts for all columns
        that exist in both datasets.
        """

        common_columns = sorted(
            set(self.reference_columns.keys()).intersection(self.target_columns.keys())
        )

        # We define the exact dictionary keys we want to test, and their corresponding config rules
        metric_checks = [
            ("null_count", "null_count_shift_pct", "COMPLETENESS_SHIFT"),
            ("n_unique", "n_unique_shift_pct", "CARDINALITY_SHIFT"),
            ("mean", "mean_shift_pct", "MEAN_SHIFT"),
            ("min", "min_shift_pct", "MIN_SHIFT"),
            ("max", "max_shift_pct", "MAX_SHIFT"),
            ("p50", "p50_shift_pct", "MEDIAN_SHIFT"),
            ("std", "std_shift_pct", "VARIANCE_SHIFT"),
            ("mean_length", "mean_length_shift_pct", "STRING_LENGTH_SHIFT"),
        ]

        for column_name in common_columns:
            reference_metrics = self.reference_columns[column_name]
            target_metrics = self.target_columns[column_name]

            for metric_key, rule_name, diff_type in metric_checks:
                threshold = self.config.get_rule(rule_name, column_name)
                if threshold in (False, None):
                    continue

                reference_value = reference_metrics.get(metric_key)
                target_value = target_metrics.get(metric_key)

                # Explicitly guarantee these are numbers before executing math
                if not _is_real_number(reference_value) or not _is_real_number(target_value):
                    continue

                delta = self._calculate_delta_percentage(reference_value, target_value)

                if delta is not None and delta > threshold:
                    metric_name = metric_key.replace("_", " ").title()
                    message = _format_shift_message(
                        metric_name, reference_value, target_value, delta
                    )
                    self.alerts.append(
                        {
                            "column_name": column_name,
                            "diff_type": diff_type,
                            "level": "WARNING",
                            "metric": metric_key,
                            "reference_value": reference_value,
                            "target_value": target_value,
                            "delta_percentage": "Infinity" if delta == float("inf") else delta,
                            "message": message,
                        }
                    )
