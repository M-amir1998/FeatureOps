"""NEGATIVE CONTROLS - deliberately leaky feature joins for experiments only.

These functions reproduce common training/serving mistakes so that the
leakage audit and parity checks can be shown to catch them. Their output
must never be used for a model that is promoted; release gates require a
passing leakage audit.
"""

from __future__ import annotations

import datetime as dt

import pyarrow as pa

from featureops.contracts.schema import TS_TYPE
from featureops.offline.historical import CutoffPolicy, HistoricalRetriever
from featureops.registry.features import RegisteredFeatureSet


def latest_values_features(
    retriever: HistoricalRetriever,
    spine: pa.Table,
    reg: RegisteredFeatureSet,
    snapshot_id: str,
    now: dt.datetime,
) -> pa.Table:
    """Bug: join *current* feature values (as of ``now``) onto historical observations.

    This is what happens when a training set is built by joining today's
    feature table to past labels. Features then contain activity from the
    label window itself.
    """
    n = spine.num_rows
    leaky = spine.set_column(
        spine.column_names.index("prediction_time"),
        "prediction_time",
        pa.array([now] * n, TS_TYPE),
    )
    if "cutoff_time" in leaky.column_names:
        leaky = leaky.drop_columns(["cutoff_time"])
    out = retriever.get_historical_features(
        leaky, reg, {reg.definition.source: snapshot_id}, CutoffPolicy("as_revised")
    ).table
    # the buggy pipeline keeps the original observation times on the rows
    for col in ("prediction_time", "cutoff_time"):
        src = spine.column(col) if col in spine.column_names else spine.column("prediction_time")
        out = out.set_column(out.column_names.index(col), col, src)
    return out


def label_window_features(
    retriever: HistoricalRetriever,
    spine: pa.Table,
    reg: RegisteredFeatureSet,
    snapshot_id: str,
    horizon: dt.timedelta,
) -> pa.Table:
    """Bug: features computed at the *end of the label window* (t + horizon).

    Typical cause: joining a daily feature table on the label date instead of
    the prediction timestamp. Aggregates then include the very events the
    label is defined on.
    """
    shifted = spine.set_column(
        spine.column_names.index("prediction_time"),
        "prediction_time",
        pa.array([t + horizon for t in spine.column("prediction_time").to_pylist()], TS_TYPE),
    )
    if "cutoff_time" in shifted.column_names:
        shifted = shifted.drop_columns(["cutoff_time"])
    out = retriever.get_historical_features(
        shifted, reg, {reg.definition.source: snapshot_id}, CutoffPolicy("as_known")
    ).table
    for col in ("prediction_time", "cutoff_time"):
        src = spine.column(col) if col in spine.column_names else spine.column("prediction_time")
        out = out.set_column(out.column_names.index(col), col, src)
    return out
