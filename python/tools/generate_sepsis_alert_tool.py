from typing import Annotated

from mcp.server.fastmcp import Context
from pydantic import Field


async def generate_sepsis_alert(
    patient_data: Annotated[str, Field(description="JSON string with patient data and sepsis indicators.")],
    sepsis_assessment: Annotated[str, Field(description="Structured sepsis risk output from DetectSepsis.")],
    ctx: Context = None,
) -> str:
    return ""
