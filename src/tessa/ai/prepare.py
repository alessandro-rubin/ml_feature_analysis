"""The steps every exploration starts with, run before the model is asked anything.

Opening a session, describing the data and its channels, building the events, and
characterizing a first table leave little to decide, yet cost a model one turn each,
about six in all. :func:`prepare` takes them over and reports the results as text for
the first message. Plain text rather than made-up tool calls: it works for every provider.
"""

from __future__ import annotations

import json
from typing import Any

from tessa.ai import tools, tracing

__all__ = ["prepare"]

TABLE = "baseline"


def prepare(data_root: str, labels_path: str | None) -> str:
    """Run the fixed first steps and describe what they found.

    Without labels, the recordings are cut into windows of the suggested length, and the
    plain means are checked for deviations. What drives what is left to the model.

    A step that fails ends the setup, and the text says where, so the model can
    carry on from there. A table too wide with the stock features is built from the
    raw channels alone.
    """
    session_id: str | None = None
    results: list[str] = []

    def step(tool: str, /, **arguments: Any) -> dict[str, Any]:
        if session_id is not None:
            arguments["session_id"] = session_id
        payload = tools.call_tool(tool, arguments)
        # The hints on what to call next are about steps that are done here.
        shown = {k: v for k, v in payload.items() if k not in ("session_id", "next")}
        results.append(f"{tool}: {json.dumps(shown, default=str)}")
        return payload

    def run() -> bool:
        nonlocal session_id
        created = step("create_session", data_root=data_root, labels_path=labels_path)
        session_id = created.get("session_id")
        if "error" in created:
            return False
        if not labels_path:
            return run_unlabelled()
        for name in ("describe_data", "build_events", "profile_channels", "seed_builtin_features"):
            # A look at the channels helps, but nothing after it depends on it.
            if "error" in step(name) and name != "profile_channels":
                return False
        table = step("materialize", table_name=TABLE, feature_names="__all__")
        if table.get("error", {}).get("type") == "BudgetError":
            table = step("materialize", table_name=TABLE)
        return "error" not in table and "error" not in step("characterize_classes", table=TABLE)

    def run_unlabelled() -> bool:
        described = step("describe_data")
        every = described.get("suggested_window", "1d")
        if "error" in described or "error" in step("build_events", every=every):
            return False
        step("profile_channels")
        if "error" in step("materialize", table_name=TABLE, aggregators=["mean"]):
            return False
        step("run_analysis", name="deviations")
        return "error" not in step("get_result", name="deviations", frame="findings", top_n=8)

    with tracing.observe("prepare-baseline", as_type="chain") as obs:
        complete = run()
        obs.update(output=results)

    session = f" Your session_id is {session_id}." if session_id else ""
    if complete and not labels_path:
        head = f"Steps 1 and 2 of the playbook are done; do not repeat them.{session}"
        tail = (
            f'The table "{TABLE}" holds the plain mean of every channel, and the findings above '
            "are what it shows before load and weather are taken out. Continue with step 3."
        )
    elif complete:
        head = f"Steps 1 to 6 of the playbook are done; do not repeat them.{session}"
        tail = f'The active table is "{TABLE}". Continue with step 7.'
    else:
        head = f"The setup was started for you but did not finish.{session}"
        tail = "Carry on from the step that failed."
    return "\n\n".join([head + " Results:", *results, tail])
