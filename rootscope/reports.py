"""Portable Markdown and CSV report helpers for ROOTSCOPE experiments."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from pathlib import PurePath
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd


def build_markdown_report(
    *,
    title: str,
    provenance: str,
    observation_count: int,
    independent_group_count: int | None,
    methods: list[str],
    configuration: dict[str, Any],
    results: dict[str, Any],
    limitations: list[str],
    reproducibility: dict[str, Any] | None = None,
    visualizations: list[str] | None = None,
) -> str:
    """Build a reproducible report that carries source status into the export."""
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    config_lines = [f"- **{key}:** {value}" for key, value in configuration.items()]
    result_lines = [f"- **{key}:** {value}" for key, value in results.items()]
    reproducibility_lines = [
        f"- **{key}:** {value}"
        for key, value in (reproducibility or {}).items()
    ]
    visualization_lines = [
        f"- [{name}]({name})" for name in (visualizations or [])
    ]
    group_count_text = (
        str(independent_group_count)
        if independent_group_count is not None
        else "Not applicable"
    )
    evidence_notice = (
        "> This report contains synthetic validation data. These results are "
        "software checks, not biological evidence; do not interpret them as crop "
        "performance or agronomic recommendations."
        if "synthetic" in provenance.casefold()
        else "> Input provenance has not been independently verified. Do not treat "
        "these results as validated biological evidence, crop performance, or "
        "agronomic recommendations."
    )
    return "\n".join(
        [
            f"# {title}",
            "",
            f"- **Generated (UTC):** {generated_at}",
            f"- **Data provenance:** {provenance}",
            f"- **Observations:** {observation_count}",
            f"- **Independent groups:** {group_count_text}",
            "",
            evidence_notice,
            "",
            "## Methods",
            *[f"- {method}" for method in methods],
            "",
            "## Configuration",
            *(config_lines or ["- No additional configuration recorded."]),
            "",
            "## Results",
            *(result_lines or ["- No quantitative results recorded."]),
            "",
            "## Limitations",
            *[f"- {limitation}" for limitation in limitations],
            "",
            "## Visualizations",
            *(
                visualization_lines
                or ["- No visualization assets were attached to this report."]
            ),
            "",
            "## Reproducibility",
            *(reproducibility_lines or ["- No additional environment details recorded."]),
            "",
        ]
    )


def dataframe_csv_bytes(frame: pd.DataFrame) -> bytes:
    """Serialize a result table as UTF-8 CSV without an accidental index column."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame.")
    return frame.to_csv(index=False).encode("utf-8")


def build_report_archive(
    markdown: str,
    csv_data: bytes,
    visualizations: dict[str, bytes],
) -> bytes:
    """Package a Markdown report, CSV results, and named image assets."""
    if not isinstance(markdown, str):
        raise TypeError("markdown must be text.")
    if not isinstance(csv_data, bytes):
        raise TypeError("csv_data must be bytes.")
    if any(
        not isinstance(name, str)
        or not name
        or PurePath(name).name != name
        or name in {".", ".."}
        for name in visualizations
    ):
        raise ValueError("Visualization filenames must be non-empty strings.")
    if any(not isinstance(data, bytes) for data in visualizations.values()):
        raise TypeError("Visualization contents must be bytes.")

    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("report.md", markdown)
        archive.writestr("results.csv", csv_data)
        for name, data in visualizations.items():
            archive.writestr(f"visualizations/{name}", data)
    return buffer.getvalue()
