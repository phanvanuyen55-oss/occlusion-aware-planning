"""Inspect the schema and category labels of a SIND trajectory CSV."""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


DEFAULT_CSV_PATH = Path("data/sind/Veh_smoothed_tracks.csv")
DEFAULT_REPORT_PATH = Path("outputs/sind_schema_report.md")
MISSING_MARKERS = {"", "na", "n/a", "nan", "none", "null"}
MAX_TRACKED_UNIQUE_VALUES = 100
MAX_AUTOMATIC_CATEGORY_VALUES = 50

EBIKE_RELATED_LABELS = (
    "e-bike",
    "ebike",
    "E-Bike",
    "bicycle",
    "cyclist",
    "rider",
    "non_motor",
    "two_wheeler",
)


def _normalize_name(value: str) -> str:
    """Normalize a field name or category label for semantic matching."""
    return re.sub(r"[^a-z0-9]+", "", value.lower())


NORMALIZED_EBIKE_RELATED_LABELS = {_normalize_name(label) for label in EBIKE_RELATED_LABELS}


def _split_name(value: str) -> set[str]:
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", value)
    return {token for token in re.split(r"[^a-zA-Z0-9]+", expanded.lower()) if token}


def _is_missing(value: str) -> bool:
    return value.strip().lower() in MISSING_MARKERS


def _value_dtype(value: str) -> str:
    normalized = value.strip().lower()
    if normalized in {"true", "false"}:
        return "bool"
    try:
        int(value)
    except ValueError:
        try:
            float(value)
        except ValueError:
            return "string"
        return "float64"
    return "int64"


def _merge_dtype(current: str, incoming: str) -> str:
    if current == "empty":
        return incoming
    if current == incoming:
        return current
    if {current, incoming} <= {"int64", "float64"}:
        return "float64"
    return "string"


@dataclass
class ColumnStats:
    name: str
    inferred_dtype: str = "empty"
    missing_count: int = 0
    non_missing_count: int = 0
    unique_counts: Counter[str] = field(default_factory=Counter)
    unique_overflow: bool = False
    ebike_related_counts: Counter[str] = field(default_factory=Counter)

    def observe(self, raw_value: str) -> None:
        if _is_missing(raw_value):
            self.missing_count += 1
            return

        value = raw_value.strip()
        self.non_missing_count += 1
        self.inferred_dtype = _merge_dtype(self.inferred_dtype, _value_dtype(value))
        if _normalize_name(value) in NORMALIZED_EBIKE_RELATED_LABELS:
            self.ebike_related_counts[value] += 1
        if self.unique_overflow:
            return
        self.unique_counts[value] += 1
        if len(self.unique_counts) > MAX_TRACKED_UNIQUE_VALUES:
            self.unique_counts.clear()
            self.unique_overflow = True

    @property
    def unique_summary(self) -> str:
        if self.unique_overflow:
            return f">{MAX_TRACKED_UNIQUE_VALUES}"
        return str(len(self.unique_counts))


@dataclass
class InspectionResult:
    source_path: Path
    columns: list[ColumnStats]
    row_count: int
    malformed_row_count: int


def inspect_csv(csv_path: Path) -> InspectionResult:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.reader(csv_file)
        try:
            fieldnames = next(reader)
        except StopIteration as exc:
            raise ValueError(f"CSV is empty: {csv_path}") from exc

        fieldnames = [name.strip() for name in fieldnames]
        if not fieldnames or any(not name for name in fieldnames):
            raise ValueError("CSV header contains an empty column name.")
        duplicate_names = [name for name, count in Counter(fieldnames).items() if count > 1]
        if duplicate_names:
            raise ValueError(f"CSV header contains duplicate column names: {duplicate_names}")

        columns = [ColumnStats(name=name) for name in fieldnames]
        row_count = 0
        malformed_row_count = 0
        for row in reader:
            row_count += 1
            if len(row) != len(columns):
                malformed_row_count += 1
            for index, column in enumerate(columns):
                column.observe(row[index] if index < len(row) else "")

    return InspectionResult(
        source_path=csv_path.resolve(),
        columns=columns,
        row_count=row_count,
        malformed_row_count=malformed_row_count,
    )


def _field_matches(
    columns: Iterable[ColumnStats],
    compact_names: set[str],
    tokens: set[str],
    reason: str,
) -> list[tuple[ColumnStats, str]]:
    matches = []
    for column in columns:
        normalized = _normalize_name(column.name)
        name_tokens = _split_name(column.name)
        if normalized in compact_names or name_tokens & tokens:
            matches.append((column, reason))
    return matches


def infer_candidate_fields(
    columns: list[ColumnStats],
) -> dict[str, list[tuple[ColumnStats, str]]]:
    """Infer candidate fields from the actual CSV header and observed dtypes."""
    track_candidates = _field_matches(
        columns,
        {
            "track",
            "trackid",
            "trajectoryid",
            "trajid",
            "objectid",
            "agentid",
            "vehicleid",
        },
        {"track", "trajectory", "traj"},
        "name suggests a trajectory or track identifier",
    )
    if not track_candidates:
        track_candidates = _field_matches(
            columns,
            {"id"},
            {"id"},
            "generic identifier-like name",
        )

    frame_time_candidates = _field_matches(
        columns,
        {
            "frame",
            "frameid",
            "framenumber",
            "timestamp",
            "timestampms",
            "time",
            "timems",
            "timestep",
        },
        {"frame", "timestamp", "time", "timestep"},
        "name suggests frame order or time",
    )

    x_candidates = _coordinate_matches(columns, axis="x")
    y_candidates = _coordinate_matches(columns, axis="y")

    velocity_candidates = _field_matches(
        columns,
        {
            "vx",
            "vy",
            "velocityx",
            "velocityy",
            "xvelocity",
            "yvelocity",
            "speed",
            "speedms",
            "vlon",
            "vlat",
        },
        {"speed", "velocity", "vx", "vy", "vlon", "vlat"},
        "name suggests a velocity component or scalar speed",
    )

    class_candidates = _field_matches(
        columns,
        {
            "type",
            "agenttype",
            "objecttype",
            "vehicletype",
            "class",
            "agentclass",
            "objectclass",
            "category",
            "label",
        },
        {"type", "class", "category", "label"},
        "name suggests an object type or agent class",
    )

    return {
        "Track ID": track_candidates,
        "Frame / time": frame_time_candidates,
        "X coordinate": x_candidates,
        "Y coordinate": y_candidates,
        "Velocity / speed": velocity_candidates,
        "Object type / agent class": class_candidates,
    }


def _coordinate_matches(
    columns: Iterable[ColumnStats], axis: str
) -> list[tuple[ColumnStats, str]]:
    compact_names = {
        axis,
        f"pos{axis}",
        f"position{axis}",
        f"center{axis}",
        f"centroid{axis}",
        f"location{axis}",
        f"world{axis}",
    }
    matches = []
    for column in columns:
        if _normalize_name(column.name) in compact_names:
            matches.append((column, f"name suggests a {axis.upper()} position coordinate"))
    return matches


def infer_category_fields(
    columns: list[ColumnStats],
    class_candidates: list[tuple[ColumnStats, str]],
) -> list[ColumnStats]:
    class_candidate_names = {column.name for column, _ in class_candidates}
    categories = []
    for column in columns:
        is_class_candidate = column.name in class_candidate_names
        is_low_cardinality_string = (
            column.inferred_dtype == "string"
            and not column.unique_overflow
            and len(column.unique_counts) <= MAX_AUTOMATIC_CATEGORY_VALUES
        )
        if is_class_candidate or is_low_cardinality_string:
            categories.append(column)
    return categories


def _escape_markdown(value: object) -> str:
    return str(value).replace("|", r"\|").replace("\n", " ")


def _markdown_table(headers: list[str], rows: Iterable[Iterable[object]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(_escape_markdown(value) for value in row) + " |"
        for row in rows
    )
    return lines


def render_report(result: InspectionResult) -> str:
    candidates = infer_candidate_fields(result.columns)
    category_fields = infer_category_fields(
        result.columns, candidates["Object type / agent class"]
    )

    lines = [
        "# SIND CSV Schema Report",
        "",
        f"- Source CSV: `{result.source_path}`",
        f"- Rows: `{result.row_count}`",
        f"- Columns: `{len(result.columns)}`",
        f"- Rows with a different number of fields than the header: `{result.malformed_row_count}`",
        "",
        "## Column Names",
        "",
    ]
    lines.extend(f"{index}. `{column.name}`" for index, column in enumerate(result.columns, 1))
    lines.extend(
        [
            "",
            "## Column Schema And Missing Values",
            "",
            (
                "Missing values include blank cells and these case-insensitive markers: "
                "`na`, `n/a`, `nan`, `none`, `null`."
            ),
            "",
        ]
    )
    lines.extend(
        _markdown_table(
            ["Column", "Inferred dtype", "Missing values", "Missing rate", "Unique values"],
            (
                (
                    f"`{column.name}`",
                    f"`{column.inferred_dtype}`",
                    column.missing_count,
                    (
                        f"{(column.missing_count / result.row_count * 100):.4f}%"
                        if result.row_count
                        else "n/a"
                    ),
                    column.unique_summary,
                )
                for column in result.columns
            ),
        )
    )

    lines.extend(["", "## Inferred Candidate Fields", ""])
    for label, matches in candidates.items():
        lines.extend([f"### {label}", ""])
        if matches:
            lines.extend(
                _markdown_table(
                    ["Column", "Inferred dtype", "Reason"],
                    (
                        (f"`{column.name}`", f"`{column.inferred_dtype}`", reason)
                        for column, reason in matches
                    ),
                )
            )
        else:
            lines.append("No candidate found from the actual CSV header.")
        lines.append("")

    lines.extend(["## Category Fields And Unique Values", ""])
    if not category_fields:
        lines.append("No likely categorical field was inferred from the actual CSV schema.")
    for column in category_fields:
        lines.extend([f"### `{column.name}`", ""])
        if column.unique_overflow:
            lines.append(
                f"More than {MAX_TRACKED_UNIQUE_VALUES} unique values were observed; "
                "the value list is intentionally omitted."
            )
        elif column.unique_counts:
            lines.extend(
                _markdown_table(
                    ["Value", "Count"],
                    (
                        (f"`{value}`", count)
                        for value, count in sorted(column.unique_counts.items())
                    ),
                )
            )
        else:
            lines.append("No non-missing values were observed.")
        lines.append("")

    related_labels = {}
    for label in EBIKE_RELATED_LABELS:
        related_labels.setdefault(_normalize_name(label), label)
    ebike_matches = []
    for column in category_fields:
        for value, count in column.ebike_related_counts.items():
            normalized_value = _normalize_name(value)
            if normalized_value in related_labels:
                ebike_matches.append((column.name, value, related_labels[normalized_value], count))

    lines.extend(["## E-bike Related Category Check", ""])
    lines.append(
        "Checked case-insensitively against normalized forms of: "
        + ", ".join(f"`{label}`" for label in EBIKE_RELATED_LABELS)
        + "."
    )
    lines.append("")
    if ebike_matches:
        lines.append("E-bike-related category values were found:")
        lines.append("")
        lines.extend(
            _markdown_table(
                ["Category field", "Observed value", "Matched related label", "Count"],
                (
                    (f"`{field}`", f"`{value}`", f"`{label}`", count)
                    for field, value, label, count in ebike_matches
                ),
            )
        )
    else:
        lines.append(
            "No e-bike-related category value was found in the inferred categorical fields. "
            "This means none of the observed category values matched the configured related "
            "labels; inspect the category tables above before selecting a fallback class."
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect a SIND trajectory CSV and generate a Markdown schema report."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV_PATH,
        help=f"Input CSV path (default: {DEFAULT_CSV_PATH})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help=f"Markdown report path (default: {DEFAULT_REPORT_PATH})",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.csv.is_file():
        raise FileNotFoundError(f"CSV file does not exist: {args.csv}")

    result = inspect_csv(args.csv)
    report = render_report(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")

    print(f"Inspected CSV: {result.source_path}")
    print(f"Rows: {result.row_count}")
    print(f"Columns: {len(result.columns)}")
    print(f"Report saved to: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
