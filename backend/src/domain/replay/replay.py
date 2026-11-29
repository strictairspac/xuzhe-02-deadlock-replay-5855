"""按时间重放收齐的授锁/回滚动作。

规则落地：

* 动作按 ``ts_ms`` 升序处理；同一毫秒内的动作允许换序，用回溯搜索可行排列。
* 授锁必须同时满足持锁规则（S/S 兼容，X 与任何锁互斥，仅允许 S→X 升级）
  和排队规则（资源队列前方不得有冲突的更早请求）。
* 回滚只允许作用于“此刻仍在死锁环里”的事务；回滚释放其全部锁与挂起请求，
  随后按排队次序推动后续授锁。
* 任何毫秒都找不到可行排列时，返回最早无解的毫秒；全部动作处理完仍有请求
  无法排空时，以最早挂起请求的毫秒作为无解毫秒。
"""

from dataclasses import dataclass, field
from itertools import count

from .models import ReplayAction, ReplaySnapshot


def _conflict(left: str, right: str) -> bool:
    return left == "X" or right == "X"


@dataclass
class _Request:
    seq: int
    ts_ms: int
    transaction: str
    resource: str
    mode: str


class _State:
    def __init__(self, snapshot: ReplaySnapshot):
        self.holders: dict[str, dict[str, str]] = {}
        self.queue: dict[str, list[str]] = {}
        self.pending: dict[str, _Request] = {}
        self.active: set[str] = set()
        for render in snapshot.renders:
            self.active.add(render.transaction)
        for holding in snapshot.holdings:
            self.holders.setdefault(holding.resource, {})[holding.transaction] = holding.mode

    def clone(self) -> "_State":
        other = _State.__new__(_State)
        other.holders = {resource: dict(holders) for resource, holders in self.holders.items()}
        other.queue = {resource: list(order) for resource, order in self.queue.items()}
        other.pending = dict(self.pending)
        other.active = set(self.active)
        return other

    # ---- 等待图与死锁环 -------------------------------------------------

    def wait_graph(self) -> dict[str, set[str]]:
        graph: dict[str, set[str]] = {tx: set() for tx in self.pending}
        for tx, request in self.pending.items():
            for holder, mode in self.holders.get(request.resource, {}).items():
                if holder != tx and _conflict(mode, request.mode):
                    graph[tx].add(holder)
            for earlier in self.queue.get(request.resource, []):
                if earlier == tx:
                    break
                queued = self.pending[earlier]
                if _conflict(queued.mode, request.mode):
                    graph[tx].add(earlier)
        return graph

    def deadlock_members(self) -> set[str]:
        """Tarjan 强连通分量：大小大于 1 的 SCC 或自环才算死锁环。"""

        graph = self.wait_graph()
        indices: dict[str, int] = {}
        low_link: dict[str, int] = {}
        stack: list[str] = []
        on_stack: set[str] = set()
        dead: set[str] = set()
        counter = count()

        def visit(node: str) -> None:
            indices[node] = low_link[node] = next(counter)
            stack.append(node)
            on_stack.add(node)
            for neighbour in sorted(graph.get(node, ())):
                if neighbour not in indices:
                    visit(neighbour)
                    low_link[node] = min(low_link[node], low_link[neighbour])
                elif neighbour in on_stack:
                    low_link[node] = min(low_link[node], indices[neighbour])
            if low_link[node] == indices[node]:
                component = []
                while True:
                    entry = stack.pop()
                    on_stack.remove(entry)
                    component.append(entry)
                    if entry == node:
                        break
                if len(component) > 1 or node in graph.get(node, ()):
                    dead.update(component)

        for node in sorted(graph):
            if node not in indices:
                visit(node)
        return dead

    def component_of(self, transaction: str) -> list[str]:
        graph = self.wait_graph()
        seen = {transaction}
        stack = [transaction]
        while stack:
            node = stack.pop()
            for neighbour in graph.get(node, ()):
                if neighbour not in seen:
                    seen.add(neighbour)
                    stack.append(neighbour)
        return sorted(seen)

    # ---- 授锁规则 -------------------------------------------------------

    def grant_blockers(self, request: _Request) -> list[str]:
        reasons: list[str] = []
        holders = self.holders.get(request.resource, {})
        own = holders.get(request.transaction)
        if own is not None:
            if (own, request.mode) != ("S", "X"):
                reasons.append("仅允许 S→X 升级，重复授锁被拒")
            elif len(holders) > 1:
                reasons.append("共享锁升级时仍有其他持锁者")
        for holder, mode in holders.items():
            if holder != request.transaction and _conflict(mode, request.mode):
                reasons.append(f"持锁冲突：{holder} 以 {mode} 持有 {request.resource}")
        for earlier in self.queue.get(request.resource, []):
            if earlier == request.transaction:
                break
            queued = self.pending.get(earlier)
            if queued is None:
                continue  # 已在本次泵授中获锁并离开队列
            if _conflict(queued.mode, request.mode):
                reasons.append(f"排队冲突：{earlier} 的请求排在前方")
        return reasons

    def can_grant(self, request: _Request) -> bool:
        return not self.grant_blockers(request)

    def enqueue(self, request: _Request) -> None:
        self.pending[request.transaction] = request
        self.queue.setdefault(request.resource, []).append(request.transaction)

    def grant(self, transaction: str) -> _Request:
        request = self.pending.pop(transaction)
        self.queue[request.resource].remove(transaction)
        self.holders.setdefault(request.resource, {})[transaction] = request.mode
        return request

    def pump(self, adopted: list[dict], effective_ms: int) -> None:
        """按排队次序反复授予所有当前可授的挂起请求。"""

        progressed = True
        while progressed:
            progressed = False
            for resource, order in list(self.queue.items()):
                for tx in list(order):
                    request = self.pending.get(tx)
                    if request is None:
                        continue
                    if self.can_grant(request):
                        granted = self.grant(tx)
                        adopted.append(_entry(granted, effective_ms, "GRANT"))
                        progressed = True

    def rollback(self, transaction: str) -> tuple[list[str], _Request | None]:
        released = sorted(
            resource
            for resource, holders in self.holders.items()
            if holders.pop(transaction, None) is not None
        )
        queued = self.pending.pop(transaction, None)
        if queued is not None:
            self.queue[queued.resource].remove(transaction)
        self.active.discard(transaction)
        return released, queued


def _entry(request: _Request, effective_ms: int, kind: str, **extra) -> dict:
    entry = {
        "seq": request.seq,
        "ts_ms": request.ts_ms,
        "effective_ms": effective_ms,
        "kind": kind,
        "transaction": request.transaction,
        "resource": request.resource,
        "mode": request.mode,
    }
    entry.update(extra)
    return entry


@dataclass
class ReplayOutcome:
    status: str
    adopted_order: list[dict] = field(default_factory=list)
    earliest_unschedulable_ms: int | None = None
    reason: str | None = None
    rolled_back: list[dict] = field(default_factory=list)
    final_holdings: list[dict] = field(default_factory=list)
    active_transactions: list[str] = field(default_factory=list)
    pending_requests: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "earliest_unschedulable_ms": self.earliest_unschedulable_ms,
            "reason": self.reason,
            "adopted_order": self.adopted_order,
            "rolled_back": self.rolled_back,
            "final_holdings": self.final_holdings,
            "active_transactions": self.active_transactions,
            "pending_requests": self.pending_requests,
        }


def _as_request(action: ReplayAction) -> _Request:
    return _Request(
        seq=action.seq,
        ts_ms=action.ts_ms,
        transaction=action.transaction,
        resource=action.resource or "",
        mode=action.mode or "",
    )


def _static_grant_error(state: _State, action: ReplayAction) -> str | None:
    if action.transaction not in state.active:
        return f"事务 {action.transaction} 已回滚或未登记，不能再授锁"
    if action.transaction in state.pending:
        return f"事务 {action.transaction} 已有挂起请求，不能重复排队"
    holders = state.holders.get(action.resource or "", {})
    own = holders.get(action.transaction)
    if own is not None and (own, action.mode) != ("S", "X"):
        return f"事务 {action.transaction} 已持有 {action.resource}，仅允许 S→X 升级"
    if own == "S" and action.mode == "X" and len(holders) > 1:
        return f"事务 {action.transaction} 升级 X 时 {action.resource} 仍有其他共享持锁者"
    return None


def replay(snapshot: ReplaySnapshot, actions: list[ReplayAction]) -> ReplayOutcome:
    """对收齐的动作序列做时间重放，返回采用顺序或最早无解毫秒。"""

    state = _State(snapshot)
    adopted: list[dict] = []
    rolled_back: list[dict] = []
    by_ms: dict[int, list[ReplayAction]] = {}
    for action in actions:
        by_ms.setdefault(action.ts_ms, []).append(action)

    for ts_ms in sorted(by_ms):
        group = sorted(by_ms[ts_ms], key=lambda item: item.seq)
        solved, group_adopted, group_rollbacks, reason = _solve_ms(state, group, ts_ms)
        if solved is None:
            return ReplayOutcome(
                status="unschedulable",
                adopted_order=adopted,
                earliest_unschedulable_ms=ts_ms,
                reason=reason,
                rolled_back=rolled_back,
            )
        state = solved
        adopted.extend(group_adopted)
        rolled_back.extend(group_rollbacks)

    if state.pending:
        stuck = min(state.pending.values(), key=lambda item: (item.ts_ms, item.seq))
        return ReplayOutcome(
            status="unschedulable",
            adopted_order=adopted,
            earliest_unschedulable_ms=stuck.ts_ms,
            reason=(
                f"动作全部处理完仍有 {len(state.pending)} 条请求无法排空，"
                f"最早阻塞：{stuck.transaction} 等待 {stuck.resource}"
            ),
            rolled_back=rolled_back,
        )

    return ReplayOutcome(
        status="schedulable",
        adopted_order=adopted,
        rolled_back=rolled_back,
        final_holdings=[
            {"resource": resource, "transaction": tx, "mode": mode}
            for resource, holders in sorted(state.holders.items())
            for tx, mode in sorted(holders.items())
        ],
        active_transactions=sorted(state.active),
        pending_requests=[],
    )


def _solve_ms(
    entering: _State, group: list[ReplayAction], ts_ms: int
) -> tuple[_State | None, list[dict], list[dict], str | None]:
    failures: set[tuple] = set()
    first_reason: list[str] = []

    def dfs(
        current: _State, remaining: tuple[ReplayAction, ...],
        local_adopted: list[dict], local_rollbacks: list[dict],
    ) -> tuple[_State | None, list[dict], list[dict]]:
        if not remaining:
            current.pump(local_adopted, ts_ms)
            return current, local_adopted, local_rollbacks

        signature = (
            tuple(
                sorted(
                    (resource, tx, mode)
                    for resource, holders in current.holders.items()
                    for tx, mode in holders.items()
                )
            ),
            tuple(
                sorted(
                    (tx, req.resource, req.mode, req.ts_ms, req.seq)
                    for tx, req in current.pending.items()
                )
            ),
            # 排队次序会影响 grant_blockers，必须纳入指纹，避免错误剪枝。
            tuple(
                (resource, tuple(order))
                for resource, order in sorted(current.queue.items())
            ),
            tuple(sorted(current.active)),
            tuple(item.seq for item in remaining),
        )
        if signature in failures:
            return None, [], []

        node_errors: list[str] = []
        for action in remaining:
            next_state = current.clone()
            next_adopted = list(local_adopted)
            next_rollbacks = list(local_rollbacks)
            error = _apply_one(next_state, action, ts_ms, next_adopted, next_rollbacks)
            if error is not None:
                node_errors.append(f"seq={action.seq}: {error}")
                continue
            rest = tuple(item for item in remaining if item.seq != action.seq)
            solved, solved_adopted, solved_rollbacks = dfs(
                next_state, rest, next_adopted, next_rollbacks
            )
            if solved is not None:
                return solved, solved_adopted, solved_rollbacks

        failures.add(signature)
        if not first_reason and node_errors:
            first_reason.append("; ".join(node_errors))
        return None, [], []

    solved, solved_adopted, solved_rollbacks = dfs(entering.clone(), tuple(group), [], [])
    if solved is None:
        reason = first_reason[0] if first_reason else "该毫秒内所有动作排列均不可行"
        return None, [], [], reason
    return solved, solved_adopted, solved_rollbacks, None


def _apply_one(
    state: _State, action: ReplayAction, ts_ms: int,
    adopted: list[dict], rollbacks: list[dict],
) -> str | None:
    if action.kind == "GRANT":
        error = _static_grant_error(state, action)
        if error is not None:
            return error
        request = _as_request(action)
        state.enqueue(request)
        if state.can_grant(request):
            state.grant(action.transaction)
            adopted.append(_entry(request, ts_ms, "GRANT"))
            state.pump(adopted, ts_ms)
        return None

    if action.transaction not in state.active:
        return f"事务 {action.transaction} 已回滚或未登记，不能重复回滚"
    dead = state.deadlock_members()
    if action.transaction not in dead:
        return f"事务 {action.transaction} 此刻不在任何死锁环里，禁止回滚"
    component = state.component_of(action.transaction)
    released, queued = state.rollback(action.transaction)
    rollbacks.append({
        "seq": action.seq,
        "ts_ms": ts_ms,
        "kind": "ROLLBACK",
        "transaction": action.transaction,
        "deadlock_component": component,
        "released_resources": released,
        "dropped_request": (
            {"resource": queued.resource, "mode": queued.mode, "seq": queued.seq}
            if queued is not None else None
        ),
    })
    adopted.append({
        "seq": action.seq,
        "ts_ms": ts_ms,
        "effective_ms": ts_ms,
        "kind": "ROLLBACK",
        "transaction": action.transaction,
    })
    state.pump(adopted, ts_ms)
    return None
