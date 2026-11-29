from pydantic import BaseModel, ConfigDict

from src.domain.replay import ReplayLog, ReplaySnapshot


class ReplayRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    snapshot: ReplaySnapshot
    logs: list[ReplayLog]
