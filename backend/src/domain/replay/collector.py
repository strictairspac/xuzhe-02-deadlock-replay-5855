"""乱序补传的归集器：查缺、幂等重试、冲突整批退回、核验只触发一次。

调用方式有两种：

* :func:`ingest` 一次性吃进若干补传批次，适合离线核验；
* :class:`ReplayCollector` 逐批 :meth:`~ReplayCollector.submit`，模拟两批并发
  补齐的场景，收齐后只做一次重放核验。
"""

from dataclasses import dataclass, field

from .models import ReplayAction, ReplayLog, ReplaySnapshot
from .replay import ReplayOutcome, replay


class ReplayConflict(ValueError):
    """同号内容冲突，整批退回（本批一条都不入库）。"""


class ReplayRangeError(ValueError):
    """动作编号超出预先报送的末号等静态范围问题。"""


@dataclass
class ReconcileResult:
    """一次归集/核验的结果。

    ``status`` 取值：

    * ``awaiting``：仍有缺号，``missing`` 给出待补编号，不触发核验；
    * ``rejected``：本批因同号内容冲突被整批退回，``conflict_seq`` 标注首冲号；
    * ``verified``：1..last_seq 收齐，恰好完成一次核验，结果在 ``outcome``。
    """

    status: str
    last_seq: int
    received: dict[int, ReplayAction] = field(default_factory=dict)
    missing: list[int] = field(default_factory=list)
    conflict_seq: int | None = None
    outcome: ReplayOutcome | None = None
    verification_count: int = 0

    @property
    def is_complete(self) -> bool:
        return self.status == "verified"


def _missing_numbers(last_seq: int, received: dict[int, ReplayAction]) -> list[int]:
    present = set(received)
    return [seq for seq in range(1, last_seq + 1) if seq not in present]


def ingest(logs: list[ReplayLog], snapshot: ReplaySnapshot) -> ReconcileResult:
    """把若干补传批次归集到一起并在收齐时核验。

    批次按给定顺序处理；任意一批发生同号内容冲突都会抛 :class:`ReplayConflict`，
    且该批整体不入库（前面批次已入库的记录保留）。两批并发补齐、最后一批
    凑齐末号的场景下，核验也只会执行一次。
    """

    collector = ReplayCollector(logs[0].last_seq if logs else 0, snapshot)
    for log in logs:
        collector.submit(log)
    return collector.snapshot_result()


class ReplayCollector:
    """有状态的补传归集器，核验惰性且仅在收齐那一刻执行一次。"""

    def __init__(self, last_seq: int, snapshot: ReplaySnapshot):
        if last_seq < 1:
            raise ReplayRangeError("末号必须从 1 开始")
        self.last_seq = last_seq
        self.snapshot = snapshot
        self._received: dict[int, ReplayAction] = {}
        self._verification_count = 0
        self._outcome: ReplayOutcome | None = None

    @property
    def verification_count(self) -> int:
        return self._verification_count

    def submit(self, log: ReplayLog) -> ReconcileResult:
        """接收一个补传批次；冲突时整批退回并返回 ``rejected`` 结果。"""

        if log.last_seq != self.last_seq:
            raise ReplayRangeError(
                f"末号不一致：期望 {self.last_seq}，收到 {log.last_seq}"
            )
        staged: dict[int, ReplayAction] = {}
        for action in log.actions:
            if action.seq > self.last_seq:
                raise ReplayRangeError(f"动作 {action.seq} 超出末号 {self.last_seq}")
            existing = self._received.get(action.seq)
            if existing is not None and existing.content_key() != action.content_key():
                return ReconcileResult(
                    status="rejected",
                    last_seq=self.last_seq,
                    received=dict(self._received),
                    missing=_missing_numbers(self.last_seq, self._received),
                    conflict_seq=action.seq,
                    verification_count=self._verification_count,
                )
            staged[action.seq] = action
        # 整批校验通过后才合并，保证“整批退回”不留下半批数据。
        self._received.update(staged)
        return self.snapshot_result()

    def snapshot_result(self) -> ReconcileResult:
        missing = _missing_numbers(self.last_seq, self._received)
        if missing:
            return ReconcileResult(
                status="awaiting",
                last_seq=self.last_seq,
                received=dict(self._received),
                missing=missing,
                verification_count=self._verification_count,
            )
        if self._outcome is None:
            self._outcome = replay(self.snapshot, list(self._received.values()))
            self._verification_count += 1
        return ReconcileResult(
            status="verified",
            last_seq=self.last_seq,
            received=dict(self._received),
            missing=[],
            outcome=self._outcome,
            verification_count=self._verification_count,
        )
