from typing import Annotated

from mcp.server.fastmcp import Context
from pydantic import Field


async def calculate_sofa_score(
    patient_data: Annotated[str, Field(description="JSON string containing labs and vitals needed for SOFA/qSOFA.")],
    ctx: Context = None,
) -> str:
    return ""
