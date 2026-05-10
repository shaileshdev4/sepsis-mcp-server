from typing import Annotated

from mcp.server.fastmcp import Context
from pydantic import Field


async def detect_sepsis(
    patient_data: Annotated[str, Field(description="JSON string with patient data and vitals trends.")],
    vitals_analysis: Annotated[str | None, Field(description="Optional output from MonitorVitalsPattern.")] = None,
    ctx: Context = None,
) -> str:
    return ""
