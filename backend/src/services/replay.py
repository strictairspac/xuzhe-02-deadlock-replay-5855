"""补传归集与重放核验的应用服务（无状态，不落库）。"""

from src.domain.replay import ReplayCollector, ReplayLog, ReplaySnapshot
from src.domain.replay.collector import ReplayRangeError


def reconcile_replay(snapshot: ReplaySnapshot, logs: list[ReplayLog]) -> dict:
    """归集若干补传批次，收齐则执行一次重放核验。

    批次内同号冲突时整批退回（不抛异常，交由调用方按 409 返回）；
    末号不一致等静态问题抛 :class:`ReplayRangeError`。
    """

    if not logs:
        raise ReplayRangeError("至少需要一个补传批次")
    collector = ReplayCollector(logs[0].last_seq, snapshot)
    last = None
    for log in logs:
        last = collector.submit(log)
        if last.status == "rejected":
            break
    result = last
    body = {
        "status": result.status,
        "last_seq": result.last_seq,
        "missing": result.missing,
        "verification_count": collector.verification_count,
    }
    if result.conflict_seq is not None:
        body["conflict_seq"] = result.conflict_seq
    if result.outcome is not None:
        body["outcome"] = result.outcome.to_dict()
    return body
