import pytest

from src.domain.replay import (
    ReplayAction,
    ReplayLog,
    ReplaySnapshot,
    replay,
)
from src.domain.replay.collector import ingest

from test_replay_collector import grant, holding, render, rollback, snapshot


def full(snap: ReplaySnapshot, actions: list[ReplayAction]):
    last = max(action.seq for action in actions)
    return ingest([ReplayLog(last_seq=last, actions=actions)], snap).outcome


# ---------- 时间重放与采用顺序 ----------------------------------------------

def test_replay_orders_by_timestamp_ignoring_delivery_seq():
    # 报送顺序乱序（2 号先于 1 号），重放按 ts_ms 采用
    snap = snapshot([render("T1")], [])
    outcome = full(
        snap,
        [
            grant(2, 20, "T1", "R2", "S"),
            grant(1, 10, "T1", "R1", "S"),
        ],
    )
    assert outcome.status == "schedulable"
    assert [entry["seq"] for entry in outcome.adopted_order] == [1, 2]
    assert [entry["effective_ms"] for entry in outcome.adopted_order] == [10, 20]


def test_same_ms_actions_may_reorder_to_find_feasible_sequence():
    # T1 持 R1 的 X 锁，T2 持 R2 的 X 锁，互等成环。
    # 120ms 同时到达：seq=3 给 T2 授 R3 的 S（新资源），seq=4 回滚 T1。
    # 两种先后都合法，引擎不得强制按 seq 定序；回滚后 T2 在 R1 的排队请求被泵入。
    snap = snapshot(
        [render("T1"), render("T2")],
        [holding("T1", "R1", "X"), holding("T2", "R2", "X")],
    )
    actions = [
        grant(1, 100, "T1", "R2", "S"),   # T1 等 T2 的 R2
        grant(2, 110, "T2", "R1", "S"),   # T2 等 T1 的 R1，成环
        grant(3, 120, "T2", "R3", "S"),   # 新资源，无冲突
        rollback(4, 120, "T1"),
    ]
    outcome = full(snap, actions)
    assert outcome.status == "schedulable"
    seqs_120 = {entry["seq"] for entry in outcome.adopted_order if entry["effective_ms"] == 120}
    assert {3, 4} <= seqs_120
    rolled = outcome.rolled_back[0]
    assert rolled["transaction"] == "T1"
    assert rolled["deadlock_component"] == ["T1", "T2"]
    assert rolled["released_resources"] == ["R1"]
    # 回滚 T1 后，seq=2 的排队请求在 120ms 被泵入
    t2_r1 = next(
        entry for entry in outcome.adopted_order
        if entry["transaction"] == "T2" and entry["resource"] == "R1"
    )
    assert t2_r1["effective_ms"] == 120 and t2_r1["ts_ms"] == 110
    # 同一批动作以相反报送顺序喂入，结论一致，证明同毫秒不绑定 seq
    reversed_outcome = full(snap, list(reversed(actions)))
    assert reversed_outcome.status == "schedulable"
    assert reversed_outcome.final_holdings == outcome.final_holdings


def test_same_ms_double_rollback_has_no_feasible_permutation():
    # 二连环的两个成员在同一毫秒都被要求回滚：无论先回滚谁，
    # 另一个在环被打破后就不再处于死锁环，所有排列均无解。
    snap = snapshot(
        [render("T1"), render("T2")],
        [holding("T1", "R1", "X"), holding("T2", "R2", "X")],
    )
    actions = [
        grant(1, 100, "T1", "R2", "S"),
        grant(2, 101, "T2", "R1", "S"),
        rollback(3, 200, "T1"),
        rollback(4, 200, "T2"),
    ]
    outcome = full(snap, actions)
    assert outcome.status == "unschedulable"
    assert outcome.earliest_unschedulable_ms == 200
    assert "不在任何死锁环" in outcome.reason


def test_grant_respects_holding_compatibility():
    snap = snapshot(
        [render("T1"), render("T2")],
        [holding("T1", "R1", "S"), holding("T2", "R1", "S")],
    )
    outcome = full(snap, [grant(1, 50, "T1", "R1", "X")])
    assert outcome.status == "unschedulable"
    assert outcome.earliest_unschedulable_ms == 50
    assert "其他共享持锁者" in outcome.reason


def test_s_to_x_upgrade_allowed_when_sole_holder():
    snap = snapshot([render("T1")], [holding("T1", "R1", "S")])
    outcome = full(snap, [grant(1, 50, "T1", "R1", "X")])
    assert outcome.status == "schedulable"
    assert outcome.final_holdings == [
        {"resource": "R1", "transaction": "T1", "mode": "X"}
    ]


def test_queue_rule_blocks_behind_conflicting_earlier_request():
    # T1 持 R1 的 X 锁。T2 的 S 请求先排队（10ms，被 T1 挡住），
    # T3 的 X 请求后到（20ms）。即使之后 T1 释放了 R1，
    # T3 也必须排在 T2 后面；T2 拿到 S 后 T3 的 X 永远无法排空。
    snap = snapshot(
        [render("T1"), render("T2"), render("T3")],
        [holding("T1", "R1", "X")],
    )
    outcome = full(
        snap,
        [
            grant(1, 10, "T2", "R1", "S"),
            grant(2, 20, "T3", "R1", "X"),
            rollback(3, 30, "T1"),
        ],
    )
    # T1 此刻只被等待、自身不等待，不在死锁环里，回滚非法 → 30ms 无解；
    # 同时即便允许释放，T3 也会被前方 T2 的 S 挡住，排队规则得到体现。
    assert outcome.status == "unschedulable"
    assert outcome.earliest_unschedulable_ms == 30
    assert "不在任何死锁环" in outcome.reason


def test_queue_ordering_pumps_waiters_in_arrival_order():
    # 二连环用 S 请求构成（互相 S 等待对方的 X），回滚 T1 后 R1 上空，
    # 两个 S 等待者 T2、T3 按排队次序在同一毫秒先后获锁。
    snap = snapshot(
        [render("T1"), render("T2"), render("T3")],
        [holding("T1", "R1", "X"), holding("T2", "R2", "X")],
    )
    outcome = full(
        snap,
        [
            grant(1, 100, "T1", "R2", "S"),
            grant(2, 101, "T2", "R1", "S"),   # 成环
            grant(3, 102, "T3", "R1", "S"),   # 排在 T2 后面
            rollback(4, 200, "T1"),
        ],
    )
    assert outcome.status == "schedulable"
    r1_grants = [
        entry for entry in outcome.adopted_order
        if entry.get("resource") == "R1" and entry["kind"] == "GRANT"
    ]
    assert [entry["transaction"] for entry in r1_grants] == ["T2", "T3"]
    assert all(entry["effective_ms"] == 200 for entry in r1_grants)


def test_compatible_share_requests_grant_together_via_pump():
    # 三个 S 请求在同一毫秒内允许换序：首个入队即可授，随后泵队列依次授出。
    snap = snapshot([render("T1"), render("T2"), render("T3")], [])
    outcome = full(
        snap,
        [
            grant(1, 10, "T1", "R1", "S"),
            grant(2, 10, "T2", "R1", "S"),
            grant(3, 10, "T3", "R1", "S"),
        ],
    )
    assert outcome.status == "schedulable"
    assert [entry["transaction"] for entry in outcome.adopted_order] == ["T1", "T2", "T3"]
    assert all(entry["effective_ms"] == 10 for entry in outcome.adopted_order)


# ---------- 回滚必须仍在死锁环里 --------------------------------------------

def test_rollback_without_deadlock_is_rejected():
    snap = snapshot([render("T1"), render("T2")], [holding("T1", "R1", "X")])
    outcome = full(
        snap,
        [
            grant(1, 10, "T2", "R1", "S"),  # 单向等待，无环
            rollback(2, 20, "T1"),
        ],
    )
    assert outcome.status == "unschedulable"
    assert outcome.earliest_unschedulable_ms == 20
    assert "不在任何死锁环" in outcome.reason


def test_rollback_breaks_cycle_and_pumps_queue():
    # 二连环：T1 持 R1 等 R2，T2 持 R2 等 R1。回滚环成员 T1 后，
    # T2 的挂起请求在同一毫秒被泵入，环被彻底排空。
    snap = snapshot(
        [render("T1"), render("T2")],
        [
            holding("T1", "R1", "X"),
            holding("T2", "R2", "X"),
        ],
    )
    actions = [
        grant(1, 100, "T1", "R2", "X"),
        grant(2, 101, "T2", "R1", "X"),
        rollback(3, 200, "T1"),
    ]
    outcome = full(snap, actions)
    assert outcome.status == "schedulable"
    rolled = outcome.rolled_back[0]
    assert rolled["transaction"] == "T1"
    assert rolled["deadlock_component"] == ["T1", "T2"]
    assert rolled["released_resources"] == ["R1"]
    assert rolled["dropped_request"] == {"resource": "R2", "mode": "X", "seq": 1}
    t2 = next(
        entry for entry in outcome.adopted_order
        if entry["transaction"] == "T2" and entry["kind"] == "GRANT"
    )
    assert t2["effective_ms"] == 200 and t2["ts_ms"] == 101
    assert "T1" not in outcome.active_transactions
    assert outcome.pending_requests == []


def test_three_cycle_single_rollback_leaves_unresolvable_chain():
    # 三环：T1 持 R1 等 R2，T2 持 R2 等 R3，T3 持 R3 等 R1。
    # 回滚 T3 只打破环，T1→T2 的等待链仍在，没有第二个死锁环可回滚，
    # 最终残留待补，最早无解毫秒取最早挂起请求的毫秒。
    snap = snapshot(
        [render("T1"), render("T2"), render("T3")],
        [
            holding("T1", "R1", "X"),
            holding("T2", "R2", "X"),
            holding("T3", "R3", "X"),
        ],
    )
    actions = [
        grant(1, 100, "T1", "R2", "X"),
        grant(2, 101, "T2", "R3", "X"),
        grant(3, 102, "T3", "R1", "X"),
        rollback(4, 200, "T3"),
    ]
    outcome = full(snap, actions)
    assert outcome.status == "unschedulable"
    assert outcome.earliest_unschedulable_ms == 100
    assert outcome.rolled_back[0]["transaction"] == "T3"
    assert "无法排空" in outcome.reason


def test_double_rollback_of_same_transaction_impossible():
    snap = snapshot(
        [render("T1"), render("T2")],
        [holding("T1", "R1", "X"), holding("T2", "R2", "X")],
    )
    actions = [
        grant(1, 100, "T1", "R2", "S"),
        grant(2, 101, "T2", "R1", "S"),
        rollback(3, 110, "T1"),
        rollback(4, 120, "T1"),
    ]
    outcome = full(snap, actions)
    assert outcome.status == "unschedulable"
    assert outcome.earliest_unschedulable_ms == 120
    assert "已回滚" in outcome.reason


def test_grant_after_rollback_of_same_transaction_rejected():
    snap = snapshot(
        [render("T1"), render("T2")],
        [holding("T1", "R1", "X"), holding("T2", "R2", "X")],
    )
    actions = [
        grant(1, 100, "T1", "R2", "S"),
        grant(2, 101, "T2", "R1", "S"),
        rollback(3, 110, "T1"),
        grant(4, 120, "T1", "R3", "S"),
    ]
    outcome = full(snap, actions)
    assert outcome.status == "unschedulable"
    assert outcome.earliest_unschedulable_ms == 120
    assert "已回滚" in outcome.reason


# ---------- 最早无解毫秒 -----------------------------------------------------

def test_earlier_ms_solvable_later_ms_not_reports_later_ms():
    snap = snapshot([render("T1"), render("T2")], [holding("T1", "R1", "X")])
    outcome = full(
        snap,
        [
            grant(1, 10, "T2", "R2", "S"),    # 可行
            grant(2, 50, "T2", "R1", "X"),    # 与 T1 的 X 冲突，一直无法排空
        ],
    )
    assert outcome.status == "unschedulable"
    assert outcome.earliest_unschedulable_ms == 50


def test_direct_replay_accepts_complete_action_list():
    snap = snapshot([render("T1")], [])
    actions = [grant(2, 20, "T1", "R2", "S"), grant(1, 10, "T1", "R1", "X")]
    outcome = replay(snap, actions)
    assert outcome.status == "schedulable"
    assert [entry["seq"] for entry in outcome.adopted_order] == [1, 2]
    serializable = outcome.to_dict()
    assert serializable["status"] == "schedulable"


def test_arrival_order_kept_when_same_ms_grants_queue_behind_lock():
    # 同毫秒两个针对同一 X 锁资源的 S 请求，按 seq 体现的到达次序排队；
    # 回滚释放后必须按该次序泵授，且两种排列都要能找到解（不被记忆化误剪枝）。
    snap = snapshot(
        [render("T1"), render("T2"), render("T3"), render("T4")],
        [holding("T1", "R1", "X"), holding("T2", "R2", "X")],
    )
    base = [
        grant(1, 100, "T1", "R2", "S"),
        grant(2, 101, "T2", "R1", "S"),  # 成环，T2 挂起在 R1
        grant(3, 150, "T3", "R1", "S"),  # 同毫秒也排在 R1
        grant(4, 150, "T4", "R3", "S"),  # 另一资源，无冲突
        rollback(5, 200, "T1"),
    ]
    for ordering in (base, list(reversed(base))):
        outcome = full(snap, ordering)
        assert outcome.status == "schedulable"
        r1 = [
            entry for entry in outcome.adopted_order
            if entry.get("resource") == "R1" and entry["kind"] == "GRANT"
        ]
        assert [entry["transaction"] for entry in r1] == ["T2", "T3"]
