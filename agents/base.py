import asyncio
import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Optional

from models.schemas import AgentRole, EscalationReason, GateResult, Handoff

log = logging.getLogger(__name__)

RETRY_BASE = 0.5
RETRY_CAP = 15.0


class AgentError(Exception):
    def __init__(self, role: AgentRole, msg: str):
        self.role = role
        super().__init__(f"[{role.value}] {msg}")


class BaseAgent(ABC):
    def __init__(self, role: AgentRole, next_agent: Optional[AgentRole] = None,
                 threshold: float = 0.7, max_retries: int = 2):
        self.role = role
        self.next_agent = next_agent
        self.threshold = threshold
        self.max_retries = max_retries
        self._runs = 0
        self._total_ms = 0

    @abstractmethod
    async def execute(self, ctx: dict[str, Any]) -> dict[str, Any]:
        ...

    @abstractmethod
    async def validate(self, output: dict[str, Any]) -> GateResult:
        ...

    async def run(self, ctx: dict[str, Any], parent_id: Optional[str] = None) -> Handoff:
        t0 = time.monotonic()
        last_err = None

        for attempt in range(self.max_retries + 1):
            try:
                if attempt > 0:
                    delay = min(RETRY_BASE * (2 ** (attempt - 1)), RETRY_CAP)
                    log.warning(f"[{self.role.value}] retry {attempt}/{self.max_retries} in {delay:.1f}s")
                    await asyncio.sleep(delay)

                log.info(f"[{self.role.value}] executing (attempt {attempt + 1})")
                output = await self.execute(ctx)
                break
            except AgentError:
                raise
            except Exception as e:
                last_err = e
                log.error(f"[{self.role.value}] failed attempt {attempt + 1}: {e}")
                if attempt == self.max_retries:
                    ms = int((time.monotonic() - t0) * 1000)
                    return Handoff(
                        src=self.role, dst=self.role,
                        ctx={"input": ctx, "output": None, "error": str(last_err)},
                        confidence=0.0, needs_review=True,
                        escalation=EscalationReason.AGENT_ERROR,
                        exec_ms=ms, retries=attempt + 1, parent_id=parent_id,
                    )

        gate = await self.validate(output)
        ms = int((time.monotonic() - t0) * 1000)
        self._runs += 1
        self._total_ms += ms

        needs_review = not gate.passed or gate.escalate or gate.score < self.threshold
        esc = None
        if needs_review:
            if gate.escalate:
                esc = EscalationReason.COMPLIANCE
            elif not gate.passed:
                esc = EscalationReason.GATE_FAILURE
            else:
                esc = EscalationReason.LOW_CONFIDENCE
            log.warning(f"[{self.role.value}] escalating: {esc.value}, failed={[str(c) for c in gate.failed_checks]}")

        log.info(f"[{self.role.value}] gate={'PASS' if gate.passed else 'FAIL'} score={gate.score:.3f} time={ms}ms")

        return Handoff(
            src=self.role, dst=self.next_agent or self.role,
            ctx={"input": ctx, "output": output, "gate": gate.model_dump()},
            confidence=gate.score, needs_review=needs_review,
            escalation=esc, exec_ms=ms, retries=0, parent_id=parent_id,
        )

    def can_delegate(self, h: Handoff) -> bool:
        return not h.needs_review and h.confidence >= self.threshold and self.next_agent is not None

    @property
    def stats(self) -> dict:
        avg = self._total_ms / self._runs if self._runs else 0
        return {"agent": self.role.value, "runs": self._runs, "avg_ms": round(avg)}
