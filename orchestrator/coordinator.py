import logging
import time
from datetime import datetime
from typing import Any, Optional

from agents.base import BaseAgent, AgentRole
from models.schemas import Handoff, PipelineResult, TaskStatus

log = logging.getLogger(__name__)


class CircuitBreaker:
    """Prevents cascading failures when an agent keeps failing."""

    def __init__(self, fail_limit: int = 3, window_sec: int = 300, cooldown_sec: int = 60):
        self.fail_limit = fail_limit
        self.window_sec = window_sec
        self.cooldown_sec = cooldown_sec
        self._failures: dict[str, list[float]] = {}
        self._open_until: dict[str, float] = {}

    def record_failure(self, agent: str):
        now = time.monotonic()
        bucket = self._failures.setdefault(agent, [])
        # prune stale
        self._failures[agent] = [t for t in bucket if now - t < self.window_sec]
        self._failures[agent].append(now)
        if len(self._failures[agent]) >= self.fail_limit:
            self._open_until[agent] = now + self.cooldown_sec
            log.critical(f"CIRCUIT OPEN: {agent} ({len(self._failures[agent])} fails in {self.window_sec}s)")

    def record_success(self, agent: str):
        self._failures.pop(agent, None)
        self._open_until.pop(agent, None)

    def is_open(self, agent: str) -> bool:
        deadline = self._open_until.get(agent)
        if deadline is None:
            return False
        if time.monotonic() > deadline:
            del self._open_until[agent]
            return False  # half-open: allow one try
        return True


class Coordinator:
    def __init__(self):
        self.agents: dict[AgentRole, BaseAgent] = {}
        self.breaker = CircuitBreaker()
        self._log: list[dict[str, Any]] = []

    def register(self, agent: BaseAgent):
        self.agents[agent.role] = agent
        log.info(f"registered agent: {agent.role.value}")

    async def run_pipeline(self, ctx: dict[str, Any],
                           start: AgentRole = AgentRole.RESEARCH,
                           pipeline_id: Optional[str] = None) -> PipelineResult:
        started = datetime.utcnow()
        t0 = time.monotonic()

        current = start
        current_ctx = ctx
        chain: list[Handoff] = []
        agents_run: list[str] = []
        status = TaskStatus.COMPLETED
        esc_info = None

        log.info(f"pipeline start: {pipeline_id or 'auto'} entry={start.value}")

        while current and current in self.agents:
            agent = self.agents[current]

            if self.breaker.is_open(current.value):
                log.error(f"circuit open for {current.value} - escalating")
                status = TaskStatus.ESCALATED
                esc_info = {"reason": "circuit_breaker", "agent": current.value}
                break

            handoff = await agent.run(current_ctx, parent_id=pipeline_id)
            chain.append(handoff)
            agents_run.append(current.value)

            # circuit breaker bookkeeping
            if handoff.needs_review and handoff.escalation:
                self.breaker.record_failure(current.value)
            else:
                self.breaker.record_success(current.value)

            self._log.append({
                "agent": current.value, "confidence": handoff.confidence,
                "escalated": handoff.needs_review, "ms": handoff.exec_ms,
                "ts": handoff.ts.isoformat(),
            })

            if agent.can_delegate(handoff):
                log.info(f"delegate: {current.value} -> {handoff.dst.value} (conf={handoff.confidence:.3f})")
                current = handoff.dst
                current_ctx = handoff.ctx
            else:
                if handoff.needs_review:
                    status = TaskStatus.ESCALATED
                    esc_info = {
                        "reason": handoff.escalation.value if handoff.escalation else "unknown",
                        "agent": current.value,
                        "confidence": handoff.confidence,
                    }
                    log.warning(f"pipeline escalated at {current.value}")
                else:
                    log.info(f"pipeline completed at {current.value}")
                break

        total_ms = int((time.monotonic() - t0) * 1000)
        ended = datetime.utcnow()

        final_output = None
        if chain:
            final_output = chain[-1].ctx.get("output")

        result = PipelineResult(
            id=pipeline_id or (chain[0].id if chain else "empty"),
            status=status, agents_run=agents_run, total_ms=total_ms,
            chain=chain, output=final_output, escalation_info=esc_info,
            started=started, ended=ended,
        )

        log.info(f"pipeline done: status={status.value} agents={len(agents_run)} time={total_ms}ms")
        return result

    @property
    def summary(self) -> dict:
        if not self._log:
            return {"runs": 0}
        confs = [e["confidence"] for e in self._log]
        return {
            "runs": len(self._log),
            "avg_confidence": round(sum(confs) / len(confs), 4),
            "escalations": sum(1 for e in self._log if e["escalated"]),
            "total_ms": sum(e["ms"] for e in self._log),
        }
