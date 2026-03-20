import hashlib
import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


class AgentRole(str, Enum):
    RESEARCH = "research"
    ANALYSIS = "analysis"
    OUTREACH = "outreach"
    CONTENT = "content"


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    ESCALATED = "escalated"


class EscalationReason(str, Enum):
    LOW_CONFIDENCE = "low_confidence"
    GATE_FAILURE = "gate_failure"
    COMPLIANCE = "compliance"
    AGENT_ERROR = "agent_error"
    TIMEOUT = "timeout"


class QualityCheck(BaseModel):
    name: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    details: str = ""
    exec_ms: int = 0


class GateResult(BaseModel):
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    checks: list[QualityCheck]
    escalate: bool = False
    reasons: list[str] = Field(default_factory=list)

    @property
    def failed_checks(self) -> list[QualityCheck]:
        return [c for c in self.checks if not c.passed]


class Handoff(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    src: AgentRole
    dst: AgentRole
    ctx: dict[str, Any]
    confidence: float = Field(ge=0.0, le=1.0)
    needs_review: bool = False
    escalation: Optional[EscalationReason] = None
    exec_ms: int = 0
    retries: int = 0
    parent_id: Optional[str] = None
    ts: datetime = Field(default_factory=datetime.utcnow)

    @field_validator("confidence")
    @classmethod
    def round_it(cls, v):
        return round(v, 4)

    @property
    def idem_key(self) -> str:
        raw = f"{self.src}:{self.dst}:{self.parent_id}:{self.retries}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]


class PipelineResult(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: TaskStatus
    agents_run: list[str]
    total_ms: int
    chain: list[Handoff]
    output: Optional[dict[str, Any]] = None
    escalation_info: Optional[dict[str, Any]] = None
    started: datetime
    ended: datetime


class ResearchData(BaseModel):
    company: str
    ticker: Optional[str] = None
    sector: str = "unknown"
    market_cap: Optional[str] = None
    revenue_ttm: Optional[str] = None
    news: list[str] = Field(default_factory=list)
    signals: list[str] = Field(default_factory=list)
    sec_filings: list[dict[str, str]] = Field(default_factory=list)
    competitors: list[str] = Field(default_factory=list)
    confidence: float = 0.5


class AnalysisData(BaseModel):
    company: str
    risk_score: float = Field(ge=0.0, le=10.0)
    opp_score: float = Field(ge=0.0, le=10.0)
    bant: dict[str, bool] = Field(default_factory=lambda: {
        "budget": False, "authority": False, "need": False, "timeline": False
    })
    recommendation: str = "watch"
    evidence: list[str] = Field(default_factory=list)
    confidence: float = 0.5


class OutreachData(BaseModel):
    lead_name: str
    company: str
    subject: str
    body: str
    channel: str = "email"
    tone_score: float = 0.5
    personalization_score: float = 0.5
    confidence: float = 0.5
