import pytest
from pydantic import ValidationError

from src.domain.replay import (
    ReplayAction,
    ReplayCollector,
    ReplayHolding,
    ReplayLog,
    ReplayRender,
    ReplaySnapshot,
    ingest,
)


def render(tx, started=100, priority=3, frames=10):
    return ReplayRender(
        transaction=tx, started_ms=started, protected_priority=priority, rendered_frames=frames
    )


def grant(seq, ts, tx, resource, mode):
    return ReplayAction(
        seq=seq, ts_ms=ts, kind="GRANT", transaction=tx, resource=resource, mode=mode
    )


def rollback(seq, ts, tx):
    return ReplayAction(seq=seq, ts_ms=ts, kind="ROLLBACK", transaction=tx)


def snapshot(renders, holdings):
    return ReplaySnapshot(renders=renders, holdings=holdings)


def holding(tx, resource, mode):
    return ReplayHolding(transaction=tx, resource=resource, mode=mode)


# ---------- 模型静态校验 ----------------------------------------------------

def test_grant_requires_resource_and_mode():
    with pytest.raises(ValidationError):
        ReplayAction(seq=1, ts_ms=10, kind="GRANT", transaction="T1")


def test_rollback_rejects_resource_fields():
    with pytest.raises(ValidationError):
        ReplayAction(
            seq=1, ts_ms=10, kind="ROLLBACK", transaction="T1", resource="R1", mode="X"
        )


def test_snapshot_rejects_incompatible_holdings():
    with pytest.raises(ValidationError):
        snapshot(
            [render("T1"), render("T2")],
            [holding("T1", "R1", "X"), holding("T2", "R1", "S")],
        )


def test_snapshot_rejects_unknown_holder():
    with pytest.raises(ValidationError):
        snapshot([render("T1")], [holding("GHOST", "R1", "S")])


def test_seq_cannot_exceed_last_seq():
    with pytest.raises(ValidationError):
        ReplayLog(last_seq=2, actions=[grant(3, 10, "T1", "R1", "S")])


# ---------- 查缺与幂等/冲突 -------------------------------------------------

def test_missing_numbers_are_reported_from_one():
    snap = snapshot([render("T1")], [])
    collector = ReplayCollector(4, snap)
    result = collector.submit(ReplayLog(last_seq=4, actions=[grant(2, 10, "T1", "R1", "S")]))
    assert result.status == "awaiting"
    assert result.missing == [1, 3, 4]
    assert collector.verification_count == 0


def test_same_seq_same_content_retry_adds_no_new_action():
    snap = snapshot([render("T1")], [])
    collector = ReplayCollector(3, snap)
    action = grant(1, 10, "T1", "R1", "S")
    collector.submit(ReplayLog(last_seq=3, actions=[action]))
    result = collector.submit(ReplayLog(last_seq=3, actions=[action.model_copy(deep=True)]))
    assert result.status == "awaiting"
    assert sorted(result.received) == [1]
    assert result.missing == [2, 3]


def test_same_seq_conflicting_content_rejects_whole_batch():
    snap = snapshot([render("T1"), render("T2")], [])
    collector = ReplayCollector(3, snap)
    collector.submit(ReplayLog(last_seq=3, actions=[grant(1, 10, "T1", "R1", "S")]))
    conflict_batch = ReplayLog(
        last_seq=3,
        actions=[
            grant(1, 10, "T1", "R1", "X"),  # 同号内容冲突
            grant(2, 20, "T2", "R2", "S"),  # 整批退回，这条也不能入库
        ],
    )
    result = collector.submit(conflict_batch)
    assert result.status == "rejected"
    assert result.conflict_seq == 1
    assert sorted(result.received) == [1]
    assert result.missing == [2, 3]


def test_two_concurrent_batches_complete_with_single_verification():
    snap = snapshot([render("T1")], [])
    collector = ReplayCollector(3, snap)
    first = collector.submit(
        ReplayLog(last_seq=3, actions=[grant(1, 10, "T1", "R1", "S")])
    )
    second = collector.submit(
        ReplayLog(
            last_seq=3,
            actions=[
                grant(2, 20, "T1", "R2", "S"),
                grant(3, 30, "T1", "R3", "X"),
            ],
        )
    )
    assert first.status == "awaiting"
    assert second.status == "verified"
    assert collector.verification_count == 1
    # 收齐后再补一次同号重试，不重新核验
    again = collector.submit(
        ReplayLog(last_seq=3, actions=[grant(3, 30, "T1", "R3", "X")])
    )
    assert again.status == "verified"
    assert collector.verification_count == 1


def test_ingest_helper_runs_once_for_split_delivery():
    snap = snapshot([render("T1")], [])
    logs = [
        ReplayLog(last_seq=2, actions=[grant(2, 20, "T1", "R2", "X")]),
        ReplayLog(last_seq=2, actions=[grant(1, 10, "T1", "R1", "S")]),
    ]
    result = ingest(logs, snap)
    assert result.status == "verified"
    assert result.verification_count == 1
