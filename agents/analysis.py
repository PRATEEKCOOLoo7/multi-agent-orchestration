import json
import logging
import os
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from agents.base import BaseAgent, AgentRole
from models.schemas import AnalysisData, GateResult, QualityCheck

log = logging.getLogger(__name__)

SYSTEM_MSG = """You are a financial analysis agent that scores companies and generates investment recommendations.

Given research data about a company, evaluate and output valid JSON ONLY:
{
  "company": "string",
  "risk_score": 0.0-10.0,
  "opp_score": 0.0-10.0,
  "bant": {"budget": bool, "authority": bool, "need": bool, "timeline": bool},
  "recommendation": "buy|hold|sell|watch",
  "evidence": ["reason1", "reason2", ...],
  "confidence": 0.0-1.0
}

Scoring guidelines:
- risk_score: 0=no risk, 10=extremely risky. Consider volatility, debt, competition, regulatory.
- opp_score: 0=no opportunity, 10=exceptional. Consider growth, moat, market size, momentum.
- BANT: assess from a B2B sales perspective if applicable.
- evidence: minimum 3 supporting reasons for your recommendation.
- Be quantitative where data supports it."""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_MSG),
    ("human", "Analyze this research:\n{research_data}"),
])


class AnalysisAgent(BaseAgent):
    def __init__(self, model: str = "gpt-4o", use_fallback: bool = False):
        super().__init__(role=AgentRole.ANALYSIS, next_agent=AgentRole.OUTREACH)
        self.use_fallback = use_fallback
        if not use_fallback:
            self.llm = ChatOpenAI(
                model=model, api_key=os.getenv("OPENAI_API_KEY", ""),
                temperature=0.05, max_tokens=800,
            )
            self.chain = PROMPT | self.llm

    async def execute(self, ctx: dict[str, Any]) -> dict[str, Any]:
        research = ctx.get("output", ctx)
        company = research.get("company", "Unknown")
        log.info(f"[analysis] scoring: {company}")

        if self.use_fallback:
            signals = research.get("signals", [])
            news = research.get("news", [])
            # Simple heuristic scoring based on signal count
            opp = min(10.0, 4.0 + len(signals) * 1.5)
            risk = max(0.0, 6.0 - len(news) * 0.5)
            return AnalysisData(
                company=company, risk_score=round(risk, 1), opp_score=round(opp, 1),
                bant={"budget": len(signals) > 1, "authority": True, "need": len(news) > 2, "timeline": False},
                recommendation="buy" if opp > 7 else "watch" if opp > 4 else "hold",
                evidence=[
                    f"Detected {len(signals)} positive market signals",
                    f"{len(news)} recent news items indicate active market presence",
                    f"Risk assessment: {risk:.1f}/10 based on available data",
                ],
                confidence=0.72,
            ).model_dump()

        try:
            resp = await self.chain.ainvoke({
                "research_data": json.dumps(research, default=str)[:3000],
            })
            raw = resp.content.strip()
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]
            result = json.loads(raw)
        except (json.JSONDecodeError, Exception) as e:
            log.warning(f"[analysis] parse/call error, using heuristic: {e}")
            return AnalysisData(
                company=company, risk_score=5.0, opp_score=5.0,
                recommendation="watch",
                evidence=["Insufficient data for confident analysis"],
                confidence=0.35,
            ).model_dump()

        result.setdefault("company", company)
        return result

    async def validate(self, output: dict[str, Any]) -> GateResult:
        checks = []

        risk = output.get("risk_score", -1)
        risk_ok = 0 <= risk <= 10
        checks.append(QualityCheck(
            name="risk_range", passed=risk_ok, score=1.0 if risk_ok else 0.0,
            details="" if risk_ok else f"Risk score out of range: {risk}",
        ))

        opp = output.get("opp_score", -1)
        opp_ok = 0 <= opp <= 10
        checks.append(QualityCheck(
            name="opp_range", passed=opp_ok, score=1.0 if opp_ok else 0.0,
            details="" if opp_ok else f"Opportunity score out of range: {opp}",
        ))

        evidence = output.get("evidence", [])
        ev_ok = len(evidence) >= 2
        checks.append(QualityCheck(
            name="has_evidence", passed=ev_ok,
            score=min(len(evidence) / 3, 1.0),
            details="" if ev_ok else f"Only {len(evidence)} evidence items (need 2+)",
        ))

        rec = output.get("recommendation", "")
        rec_ok = rec in {"buy", "hold", "sell", "watch"}
        checks.append(QualityCheck(
            name="valid_recommendation", passed=rec_ok,
            score=1.0 if rec_ok else 0.0,
            details="" if rec_ok else f"Invalid recommendation: {rec}",
        ))

        # Cross-check: high risk + high opp with little evidence is suspicious
        consistent = True
        if risk > 7 and opp > 7 and len(evidence) < 3:
            consistent = False
        checks.append(QualityCheck(
            name="score_consistency", passed=consistent,
            score=1.0 if consistent else 0.3,
            details="" if consistent else "High risk + high opp with insufficient evidence",
        ))

        total = sum(c.score for c in checks) / len(checks)
        return GateResult(
            passed=all(c.passed for c in checks), score=round(total, 4),
            checks=checks, escalate=not consistent,
            reasons=[c.details for c in checks if not c.passed],
        )
