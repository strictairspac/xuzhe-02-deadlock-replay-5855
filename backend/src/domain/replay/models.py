"""重放核验的输入模型与静态校验。

编号约定：动作按 ``seq`` 报送，预先报送 ``last_seq``，核验只接受从 1 号到
``last_seq`` 连续无缺的序列。同号同内容重试是幂等的，同号内容冲突则整批退回。
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..inputs import Code, LockMode

ActionKind = Literal["GRANT", "ROLLBACK"]


class StrictRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ReplayRender(StrictRecord):
    """重放开始时仍在场的字幕事务（回滚后即离场）。"""

    transaction: Code
    started_ms: int = Field(ge=0, le=86_400_000)
    protected_priority: int = Field(ge=0, le=9)
    rendered_frames: int = Field(ge=0, le=1_000_000)


class ReplayHolding(StrictRecord):
    """原锁快照中已经授予的锁。"""

    transaction: Code
    resource: Code
    mode: LockMode


class ReplayAction(StrictRecord):
    """一条授锁或回滚记录。

    ``ts_ms`` 是动作在现场发生的毫秒时间戳，重放按它排序；同毫秒的动作
    之间没有先后保证，允许换序。``GRANT`` 必须带 resource/mode，
    ``ROLLBACK`` 不允许携带资源，回滚会释放该事务持有的全部锁。
    """

    seq: int = Field(ge=1, le=1_000_000)
    ts_ms: int = Field(ge=0, le=86_400_000)
    kind: ActionKind
    transaction: Code
    resource: Code | None = None
    mode: LockMode | None = None

    @model_validator(mode="after")
    def _check_shape(self) -> "ReplayAction":
        if self.kind == "GRANT":
            if self.resource is None or self.mode is None:
                raise ValueError("GRANT 动作必须携带 resource 与 mode")
        elif self.resource is not None or self.mode is not None:
            raise ValueError("ROLLBACK 动作不允许携带 resource 或 mode")
        return self

    def content_key(self) -> dict:
        """同号重试时用于比对内容的规范化形态（编号不参与比对）。"""
        return {
            "ts_ms": self.ts_ms,
            "kind": self.kind,
            "transaction": self.transaction,
            "resource": self.resource,
            "mode": self.mode,
        }


class ReplaySnapshot(StrictRecord):
    """原锁快照：重放的初始状态。"""

    renders: list[ReplayRender] = Field(min_length=1, max_length=64)
    holdings: list[ReplayHolding] = Field(max_length=256)

    @model_validator(mode="after")
    def _check_snapshot(self) -> "ReplaySnapshot":
        renders = {row.transaction for row in self.renders}
        if len(renders) != len(self.renders):
            raise ValueError("每个字幕事务只能登记一次")
        granted: dict[str, dict[str, LockMode]] = {}
        for holding in self.holdings:
            if holding.transaction not in renders:
                raise ValueError("持锁事务必须在 renders 中登记")
            holders = granted.setdefault(holding.resource, {})
            if holding.transaction in holders:
                raise ValueError("同一事务对同一资源重复持锁")
            if holders and (holding.mode == "X" or "X" in holders.values()):
                raise ValueError("快照中同一资源存在不兼容的已授予锁")
            holders[holding.transaction] = holding.mode
        return self


class ReplayLog(StrictRecord):
    """一次补传批次：预先报送的末号加上本批携带的动作记录。"""

    last_seq: int = Field(ge=1, le=1_000_000)
    actions: list[ReplayAction] = Field(min_length=1, max_length=1_000_000)

    @model_validator(mode="after")
    def _check_ranges(self) -> "ReplayLog":
        for action in self.actions:
            if action.seq > self.last_seq:
                raise ValueError("动作编号不能超过预先报送的末号")
        return self
