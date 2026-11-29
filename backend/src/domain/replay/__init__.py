"""字幕现场动作流的补传归集与锁快照重放核验。

现场会乱序补传授锁（GRANT）和回滚（ROLLBACK）记录，按预先报送的末号
从第一号查缺。模块只依赖纯 Python 与 pydantic，不读取生产锁表。
"""

from .collector import ReplayCollector, ReconcileResult, ingest
from .models import (
    ReplayAction,
    ReplayHolding,
    ReplayLog,
    ReplayRender,
    ReplaySnapshot,
)
from .replay import ReplayOutcome, replay

__all__ = [
    "ReplayAction",
    "ReplayCollector",
    "ReplayHolding",
    "ReplayLog",
    "ReplayOutcome",
    "ReplayRender",
    "ReplaySnapshot",
    "ReconcileResult",
    "ingest",
    "replay",
]
