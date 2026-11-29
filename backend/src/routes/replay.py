from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse

from src.domain.replay.collector import ReplayRangeError
from src.schemas.replay import ReplayRequest
from src.security.access import Actor, can_write
from src.services.replay import reconcile_replay


router = APIRouter(prefix="/api/replay", tags=["replay"])


@router.post("")
def replay(body: ReplayRequest, current: Actor = Depends(can_write)):
    """同步归集补传批次并在收齐时做一次锁快照重放核验。

    缺号返回 ``awaiting`` 与待补编号；同号内容冲突返回 409 并整批退回；
    收齐后返回采用的动作顺序，或最早无解的毫秒。
    """

    try:
        result = reconcile_replay(body.snapshot, body.logs)
    except ReplayRangeError as error:
        raise HTTPException(422, str(error)) from error
    status_code = 409 if result["status"] == "rejected" else 200
    return JSONResponse(status_code=status_code, content=result)
