"""Typed column metadata for the dataset tensors: specs for columns, tensors, and dataset."""

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from enum import StrEnum
from pathlib import Path
from typing import Any, Self

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

log = logging.getLogger(__name__)


class EdgeKind(StrEnum):
    """Kind of the edges between two zones."""

    CONTIGUITY = "contiguity"
    RAIL = "rail"

    @property
    def group(self) -> str:
        """Name of the tensor group of the edges of this kind."""
        return f"{self}_edges"


class ColumnKind(StrEnum):
    """Specifies the kind of data in a tensor column, for downstream processing/scaling."""

    CONTINUOUS = "continuous"
    COUNT = "count"
    BINARY = "binary"
    CATEGORICAL = "categorical"


@dataclass(frozen=True)
class ColumnSpec:
    """Specifies a tensor column: name, kind and, for a categorical column, the categories.

    Attributes:
        name: Column name in the source frame.
        kind: Kind of data held by the column.
        categories: Categories (string values) of a categorical column. ``categories[i]`` is encoded as ``i + 1``,
          missing or unknown values are encoded as 0. Empty for other kinds of column.

    Raises:
        ValueError: A categorical column has no or repeated categories, or a column of another kind has categories.
    """

    name: str
    kind: ColumnKind
    categories: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate the categories against the kind."""
        if self.kind == ColumnKind.CATEGORICAL:
            if not self.categories:
                raise ValueError(f"Categorical column `{self.name}` has no categories.")
            if len(set(self.categories)) != len(self.categories):
                raise ValueError(f"Categorical column `{self.name}` repeats a category: {self.categories}.")
        elif self.categories:
            raise ValueError(f"Column `{self.name}` of kind {self.kind} cannot have categories.")

    @property
    def cardinality(self) -> int:
        """Number of codes of a categorical column, including the missing-or-unknown code 0.

        Raises:
            ValueError: The column is not categorical.
        """
        if self.kind != ColumnKind.CATEGORICAL:
            raise ValueError(f"Column `{self.name}` of kind {self.kind} has no cardinality.")

        return len(self.categories) + 1

    def to_dict(self) -> dict[str, Any]:
        """Return the spec as a JSON-serialisable dict."""
        return {"name": self.name, "kind": str(self.kind), "categories": list(self.categories)}

    @classmethod
    def from_dict(cls, spec: dict[str, Any]) -> Self:
        """Return the spec written by ``to_dict``."""
        return cls(spec["name"], ColumnKind(spec["kind"]), tuple(spec["categories"]))


@dataclass(frozen=True)
class TensorSchema:
    """Column specs of a tensor group (locations, user_attributes, ...), in order of tensor columns.

    Attributes:
        group: Name of the tensor group, i.e. one of the fields of ``DatasetSchema``.
        columns: list of specs, for each tensor column, in column order.

    Raises:
        ValueError: Two columns share a name.
    """

    group: str
    columns: tuple[ColumnSpec, ...]

    def __post_init__(self) -> None:
        """Check that the column names are unique."""
        column_names = [column.name for column in self.columns]
        repeated_names = sorted({name for name in column_names if column_names.count(name) > 1})
        if repeated_names:
            raise ValueError(f"Group `{self.group}` repeats columns {repeated_names}.")

    @property
    def names(self) -> list[str]:
        """Column names, in column order."""
        return [column.name for column in self.columns]

    @property
    def width(self) -> int:
        """Schema width, i.e. number of columns."""
        return len(self.columns)

    @property
    def numeric(self) -> "TensorSchema":
        """Schema of the numeric columns, i.e. every column that is not categorical, in column order."""
        columns = tuple(column for column in self.columns if column.kind != ColumnKind.CATEGORICAL)
        return TensorSchema(self.group, columns)

    @property
    def categorical(self) -> "TensorSchema":
        """Schema of the categorical columns, in column order."""
        columns = tuple(column for column in self.columns if column.kind == ColumnKind.CATEGORICAL)
        return TensorSchema(self.group, columns)

    def index_of(self, name: str) -> int:
        """Return the column index of ``name``.

        Raises:
            KeyError: The group has no column ``name``.
        """
        for idx, column in enumerate(self.columns):
            if column.name == name:
                return idx

        raise KeyError(f"Group `{self.group}` has no column `{name}`; its columns are {self.names}.")

    def indices(self, *kinds: ColumnKind) -> list[int]:
        """Return the indices of the columns of any of ``kinds``, in column order."""
        return [idx for idx, column in enumerate(self.columns) if column.kind in kinds]

    def to_dict(self) -> dict[str, Any]:
        """Return the schema as a JSON-serialisable dict."""
        return {"group": self.group, "columns": [column.to_dict() for column in self.columns]}

    @classmethod
    def from_dict(cls, schema: dict[str, Any]) -> Self:
        """Return the schema written by ``to_dict``."""
        return cls(schema["group"], tuple(ColumnSpec.from_dict(column) for column in schema["columns"]))


@dataclass(frozen=True)
class DatasetSchema:
    """Schema of the tensors of a survey, one schema per tensor group.

    Attributes:
        locations: Location node features.
        access: Accessibility features of the location nodes.
        edges: Features of the edges between zones, one schema per edge kind.
        user_nodes: Per-user node features.
        user_attributes: Per-user attributes.
        anchor_status: Per-user status of each kind of anchor.
        household: Per-user composition of the household.
        distances: Per-user distance from home of every node.
        travel_times: Travel time and reachability by each mode between every pair of nodes.
        targets: Per-user visit labels.

    Raises:
        ValueError: The edge schemas do not cover every ``EdgeKind``, or a schema's ``group`` is not the field or the
            edge kind it is stored under.
    """

    locations: TensorSchema
    access: TensorSchema
    edges: dict[EdgeKind, TensorSchema]
    user_nodes: TensorSchema
    user_attributes: TensorSchema
    anchor_status: TensorSchema
    household: TensorSchema
    distances: TensorSchema
    travel_times: TensorSchema
    targets: TensorSchema

    def __post_init__(self) -> None:
        """Check that the edge schemas cover every edge kind, and that each schema is labelled with its group."""
        if set(self.edges) != set(EdgeKind):
            raise ValueError(f"The edge schemas cover {sorted(self.edges)}, not every kind of {list(EdgeKind)}.")

        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, TensorSchema) and value.group != field.name:
                raise ValueError(f"The `{field.name}` schema is labelled with group `{value.group}`.")

        for kind, schema in self.edges.items():
            if schema.group != kind.group:
                raise ValueError(f"The `{kind}` edge schema is labelled with group `{schema.group}`.")

    @property
    def groups(self) -> tuple[TensorSchema, ...]:
        """Return the schema of every tensor group, in field order, with the edge schemas in ``EdgeKind`` order."""
        groups = []
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, TensorSchema):
                groups.append(value)
            else:
                groups.extend(self.edges[kind] for kind in EdgeKind)

        return tuple(groups)

    @property
    def feature_groups(self) -> tuple[TensorSchema, ...]:
        """Return the schema of every feature group, i.e. every group but ``targets``, in field order."""
        return tuple(schema for schema in self.groups if schema is not self.targets)

    def to_dict(self) -> dict[str, Any]:
        """Return the schemas as a JSON-serialisable dict, keyed by group."""
        return {schema.group: schema.to_dict() for schema in self.groups}

    def save(self, path: Path) -> None:
        """Write the schemas to ``path`` as JSON."""
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def read(cls, path: Path) -> Self:
        """Read the schemas written by ``save``."""
        schemas = json.loads(path.read_text())
        edges = {kind: TensorSchema.from_dict(schemas[kind.group]) for kind in EdgeKind}
        other_groups = {
            field.name: TensorSchema.from_dict(schemas[field.name]) for field in fields(cls) if field.name != "edges"
        }

        return cls(edges=edges, **other_groups)


def infer_schema(
    group: str, frame: pd.DataFrame, columns: Sequence[str], overrides: Mapping[str, ColumnKind]
) -> TensorSchema:
    """Return the schema of ``columns`` of ``frame``, and infers the kind of each column not in ``overrides``.

    Column kinds are inferred as follows:
          - binary if it is boolean or numeric with values in {0, 1},
          - categorical if it holds strings or a pandas categorical,
          - continuous otherwise.
    The categories of a categorical column are the distinct, non-missing values, as sorted strings.

    Each inferred kind is logged as a warning.

    Args:
        group: Name of the tensor group.
        frame: Frame holding the columns.
        columns: Columns of the tensor, in tensor column order.
        overrides: Column kinds that will be overridden.

    Returns:
        The schema of ``columns``.

    Raises:
        KeyError: An override names a column outside ``columns``.
        ValueError: A binary column holds values other than 0 and 1, or a count column holds negative values.
    """
    unknown_cols = sorted(set(overrides) - set(columns))
    if unknown_cols:
        raise KeyError(
            f"Overrides for group `{group}` name columns {unknown_cols}, which are not among {list(columns)}."
        )

    specs = []
    for name in columns:
        series = frame[name]
        if name in overrides:
            kind = overrides[name]
        else:
            kind = _infer_kind(series)
            log.warning("Inferred `%s.%s` (dtype %s) as %s.", group, name, series.dtype, kind)
        specs.append(_column_spec(name, kind, series))

    return TensorSchema(group, tuple(specs))


def _infer_kind(series: pd.Series) -> ColumnKind:
    """Return the kind of ``series`` inferred from the column dtype and values."""
    if is_bool_dtype(series):
        return ColumnKind.BINARY
    if is_numeric_dtype(series):
        values = series.dropna()
        if len(values) > 0 and values.isin([0, 1]).all():
            return ColumnKind.BINARY
        return ColumnKind.CONTINUOUS

    return ColumnKind.CATEGORICAL


def _column_spec(name: str, kind: ColumnKind, series: pd.Series) -> ColumnSpec:
    """Return the spec of column ``name`` of kind ``kind``, checking its values against the kind."""
    values = series.dropna()
    if kind == ColumnKind.BINARY and not values.isin([0, 1]).all():
        raise ValueError(f"Binary column `{name}` holds values other than 0 and 1.")
    if kind == ColumnKind.COUNT and (values < 0).any():
        raise ValueError(f"Count column `{name}` holds negative values.")
    if kind == ColumnKind.CATEGORICAL:
        return ColumnSpec(name, kind, tuple(sorted(values.astype(str).unique())))

    return ColumnSpec(name, kind)
