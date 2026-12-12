"""Point-in-time leakage audit over historical retrieval output.

Uses the per-row provenance columns emitted by retrieval:

* ``_<fs>__latest_event_time <= prediction_time`` (no future events)
* ``_<fs>__max_available_at <= cutoff_time`` (nothing unknown at cutoff)

These checks verify the *recorded* provenance of contributing events. They
are complemented by oracle re-checks and future-append mutation tests; none
of them can prove correctness for arbitrary upstream timestamp quality.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa
import pyarrow.compute as pc


def audit_point_in_time(table: pa.Table, feature_set_names: list[str]) -> dict[str, Any]:
    report: dict[str, Any] = {"rows": table.num_rows, "feature_sets": {}, "passed": True}
    pt, ct = table.column("prediction_time"), table.column("cutoff_time")
    for name in feature_set_names:
        lt = table.column(f"_{name}__latest_event_time")
        ma = table.column(f"_{name}__max_available_at")
        future = int(
            pc.sum(pc.cast(pc.fill_null(pc.greater(lt, pt), False), pa.int64())).as_py() or 0
        )
        unavailable = int(
            pc.sum(pc.cast(pc.fill_null(pc.greater(ma, ct), False), pa.int64())).as_py() or 0
        )
        no_history = int(pc.sum(pc.cast(pc.is_null(lt), pa.int64())).as_py() or 0)
        ok = future == 0 and unavailable == 0
        report["feature_sets"][name] = {
            "rows_with_future_events": future,
            "rows_with_unavailable_events": unavailable,
            "rows_without_history": no_history,
            "passed": ok,
        }
        report["passed"] = report["passed"] and ok
    return report
