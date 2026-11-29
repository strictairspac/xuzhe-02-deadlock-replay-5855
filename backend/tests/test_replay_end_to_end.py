"""端到端：把题目描述的完整交班剧本串起来。"""

import random

from src.domain.replay import ReplayCollector, ReplayLog

from test_replay_collector import grant, holding, render, rollback, snapshot


def test_full_handover_scenario():
    # 二连环 + 一个排队者，末号 5。
    snap = snapshot(
        [render("T1"), render("T2"), render("T3")],
        [holding("T1", "R1", "X"), holding("T2", "R2", "X")],
    )
    actions = {
        1: grant(1, 100, "T1", "R2", "S"),
        2: grant(2, 101, "T2", "R1", "S"),
        3: grant(3, 102, "T3", "R1", "S"),
        4: rollback(4, 200, "T1"),
        5: grant(5, 210, "T2", "R3", "X"),
    }

    collector = ReplayCollector(last_seq=5, snapshot=snap)

    # 第一批乱序补传 5、2，缺 1、3、4 → 待补，不核验
    first = collector.submit(ReplayLog(last_seq=5, actions=[actions[5], actions[2]]))
    assert first.status == "awaiting"
    assert first.missing == [1, 3, 4]
    assert collector.verification_count == 0

    # 同号同内容重试 5，不新增动作，仍待补
    retry = collector.submit(ReplayLog(last_seq=5, actions=[actions[5]]))
    assert retry.status == "awaiting"
    assert sorted(retry.received) == [2, 5]

    # 同号内容冲突（5 号被改成别的模式），整批退回：附带的 1 号也不入库
    conflict = actions[5].model_copy(update={"mode": "S"})
    rejected = collector.submit(
        ReplayLog(last_seq=5, actions=[conflict, actions[1]])
    )
    assert rejected.status == "rejected"
    assert rejected.conflict_seq == 5
    assert sorted(rejected.received) == [2, 5]

    # 两批“并发”补齐：一批送 1、3，另一批送 4，凑齐末号
    batch_a = collector.submit(ReplayLog(last_seq=5, actions=[actions[1], actions[3]]))
    assert batch_a.status == "awaiting" and batch_a.missing == [4]
    batch_b = collector.submit(ReplayLog(last_seq=5, actions=[actions[4]]))
    assert batch_b.status == "verified"
    assert collector.verification_count == 1

    outcome = batch_b.outcome
    assert outcome.status == "schedulable"
    # 采用顺序按毫秒重放：100/101/102 的请求先入队，200 回滚后泵授，210 新授锁
    effective = [(entry["seq"], entry["effective_ms"]) for entry in outcome.adopted_order]
    assert effective == sorted(effective, key=lambda item: item[1])
    rollback_entry = next(e for e in outcome.adopted_order if e["kind"] == "ROLLBACK")
    assert rollback_entry["seq"] == 4
    # 收齐后再补任何同号重试，不触发第二次核验
    collector.submit(ReplayLog(last_seq=5, actions=[actions[2]]))
    assert collector.verification_count == 1


def test_replay_is_independent_of_delivery_order():
    snap = snapshot(
        [render("T1"), render("T2")],
        [holding("T1", "R1", "X"), holding("T2", "R2", "X")],
    )
    actions = [
        grant(1, 100, "T1", "R2", "S"),
        grant(2, 101, "T2", "R1", "S"),
        rollback(3, 200, "T1"),
        grant(4, 210, "T2", "R3", "X"),
    ]
    reference = None
    rng = random.Random(20261129)
    for _ in range(8):
        shuffled = actions[:]
        rng.shuffle(shuffled)
        collector = ReplayCollector(4, snap)
        result = collector.submit(ReplayLog(last_seq=4, actions=shuffled))
        assert result.status == "verified"
        outcome = result.outcome
        assert outcome.status == "schedulable"
        summary = [
            (entry["seq"], entry["effective_ms"], entry["kind"])
            for entry in outcome.adopted_order
        ]
        if reference is None:
            reference = summary
        else:
            assert summary == reference
