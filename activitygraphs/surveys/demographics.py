"""Demographic columns shared by the surveys, so that a category gets the same code in every dataset.

Each survey maps its own codes onto the categories declared here and returns ``DEMOGRAPHICS_SCHEMA``.
"""

from collections.abc import Sequence

import polars as pl

from activitygraphs.schema import ColumnKind, ColumnSpec, TensorSchema

AGE_BANDS = ("0-17", "18-24", "25-34", "35-44", "45-54", "55-64", "65-74", "75+")
EMPLOYMENT_STATUSES = ("full_time", "part_time", "self_employed", "not_employed")
STUDENT_STATUSES = ("full_time", "part_time", "not_student")
BOOLEAN_CATEGORIES = ("false", "true")
INCOME_QUARTILES = ("q1", "q2", "q3", "q4")
VEHICLE_BANDS = ("0", "1", "2", "3+")

DEMOGRAPHICS_SCHEMA = TensorSchema(
    "user_attributes",
    (
        ColumnSpec("age_band", ColumnKind.CATEGORICAL, AGE_BANDS),
        ColumnSpec("employment_status", ColumnKind.CATEGORICAL, EMPLOYMENT_STATUSES),
        ColumnSpec("student_status", ColumnKind.CATEGORICAL, STUDENT_STATUSES),
        ColumnSpec("can_drive", ColumnKind.CATEGORICAL, BOOLEAN_CATEGORIES),
        ColumnSpec("has_transit_pass", ColumnKind.CATEGORICAL, BOOLEAN_CATEGORIES),
        ColumnSpec("hh_num_adults", ColumnKind.CONTINUOUS),
        ColumnSpec("hh_num_children", ColumnKind.CONTINUOUS),
        ColumnSpec("hh_num_vehicles", ColumnKind.CATEGORICAL, VEHICLE_BANDS),
        ColumnSpec("income_quartile", ColumnKind.CATEGORICAL, INCOME_QUARTILES),
    ),
)


OWN_ANCHOR_KINDS = ("work", "study")
"""The kinds of anchor of a person, a place the person is tied to beyond home."""

HOUSEHOLD_ANCHOR_KINDS = tuple(f"household_{kind}" for kind in OWN_ANCHOR_KINDS)
"""The kinds of anchor of the other members of a person's household, one per kind of ``OWN_ANCHOR_KINDS``."""

ANCHOR_KINDS = (*OWN_ANCHOR_KINDS, *HOUSEHOLD_ANCHOR_KINDS)
"""Every kind of anchor, in the column order of the anchor tensors."""

WORK_STATUSES = ("fixed", "hybrid", "at_home", "no_fixed", "outside", "not_employed")
STUDY_STATUSES = ("fixed", "no_fixed", "outside", "not_student")

ANCHOR_STATUS_SCHEMA = TensorSchema(
    "anchor_status",
    (
        ColumnSpec("work_status", ColumnKind.CATEGORICAL, WORK_STATUSES),
        ColumnSpec("study_status", ColumnKind.CATEGORICAL, STUDY_STATUSES),
    ),
)
"""Schema of the anchor statuses, one column per kind of ``OWN_ANCHOR_KINDS``.

A status says whether the person has an anchor of that kind and where it is: ``fixed`` and ``hybrid`` have an anchor
zone, the other statuses have none. ``outside`` is an anchor outside the zones of the study area.
"""


WORKER_STATUSES = ("full_time", "part_time", "self_employed")
"""The employment statuses of ``EMPLOYMENT_STATUSES`` that count a person as a worker of the household."""

ENROLLED_STATUSES = ("full_time", "part_time")
"""The student statuses of ``STUDENT_STATUSES`` that count a person as a student of the household."""

HOUSEHOLD_SCHEMA = TensorSchema(
    "household",
    (
        ColumnSpec("hh_num_workers", ColumnKind.CONTINUOUS),
        ColumnSpec("hh_num_students", ColumnKind.CONTINUOUS),
    ),
)
"""Schema of the household composition, beside the adult and child counts of ``DEMOGRAPHICS_SCHEMA``."""


def anchor_kind_idx(kinds: Sequence[str]) -> list[int]:
    """Return the column of each kind of ``kinds`` in the anchor tensors, following ``ANCHOR_KINDS``."""
    return [ANCHOR_KINDS.index(kind) for kind in kinds]


def household_counts(persons_df: pl.DataFrame) -> pl.DataFrame:
    """Return the number of workers and of students of each household, following ``HOUSEHOLD_SCHEMA``.

    Each person of ``persons_df`` counts toward the household of that person. A person with a missing status counts as
    neither a worker nor a student.

    Args:
        persons_df: One row per person, with the ``hh_id``, ``employment_status`` and ``student_status`` of the person.

    Returns:
        One row per ``hh_id``, with ``hh_num_workers`` and ``hh_num_students``.
    """
    is_worker = pl.col("employment_status").is_in(WORKER_STATUSES).fill_null(False)
    is_student = pl.col("student_status").is_in(ENROLLED_STATUSES).fill_null(False)

    return persons_df.group_by("hh_id").agg(
        hh_num_workers=is_worker.sum().cast(pl.UInt32),
        hh_num_students=is_student.sum().cast(pl.UInt32),
    )


def vehicle_band(counts: pl.Expr) -> pl.Expr:
    """Return the band of ``VEHICLE_BANDS`` that holds each household vehicle count, null where the count is null."""
    top_count = len(VEHICLE_BANDS) - 1
    is_top_band = counts >= top_count

    return pl.when(is_top_band).then(pl.lit(VEHICLE_BANDS[-1])).otherwise(counts.cast(pl.String))


def quantile_bands(codes: pl.Series, ordered_codes: Sequence[int], quantile_labels: Sequence[str]) -> dict[int, str]:
    """Map each band of an ordinal banded variable to the quantile band that contains the middle row of the band.

    Args:
        codes: Band code of each row, e.g. the income band of each household of a survey. Rows with codes that are not
          in ``ordered_codes``, such as refusals/missing, are left out of the quantiles.
        ordered_codes: Valid band codes, in increasing order of the banded variable.
        quantile_labels: Quantile band labels, in increasing order. The number of labels determines the
          quantiles (4 for quartiles).

    Returns:
        Dict from each code of ``ordered_codes`` to one of ``quantile_labels``.

    Raises:
        ValueError: No row of ``codes`` has a code in ``ordered_codes``.
    """
    valid_codes = codes.filter(codes.is_in(ordered_codes))
    if valid_codes.is_empty():
        raise ValueError(f"No row of `{codes.name}` has a code in {list(ordered_codes)}.")
    code_counts_df = valid_codes.value_counts()
    band_codes, band_counts = code_counts_df[codes.name].to_list(), code_counts_df["count"].to_list()

    counts_per_code = dict(zip(band_codes, band_counts, strict=True))

    band_to_quantile = {}
    counts_below = 0
    for code in ordered_codes:
        count_in_band = counts_per_code.get(code, 0)
        middle_share = (counts_below + count_in_band / 2) / valid_codes.len()

        label_idx = min(int(middle_share * len(quantile_labels)), len(quantile_labels) - 1)
        band_to_quantile[code] = quantile_labels[label_idx]

        counts_below += count_in_band

    return band_to_quantile
