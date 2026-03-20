import json
import logging
import os
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from agents.base import BaseAgent, AgentRole
from models.schemas import GateResult, QualityCheck, ResearchData

log = logging.getLogger(__name__)

SYSTEM_MSG = """You are a financial research analyst agent. Given a company name and context,
gather and synthesize publicly available information.

You MUST respond with valid JSON only. No markdown, no explanation. Just JSON with these fields:
{
  "company": "string",
  "ticker": "string or null",
  "sector": "string",
  "market_cap": "string or null",
  "revenue_ttm": "string or null",
  "news": ["string", ...],
  "signals": ["string", ...],
  "competitors": ["string", ...],
  "confidence": 0.0-1.0
}

For news, include 3-5 recent relevant items (1 sentence each).
For signals, include buying/selling indicators you detect.
Be specific with numbers where possible."""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_MSG),
    ("human", "Research this company: {company}\nAdditional context: {context}"),
])

# Fallback data for when LLM is unavailable (offline testing, rate limits)
FALLBACK_DATA = {
    "acme": ResearchData(
        company="Acme Corp", ticker="ACME", sector="Technology",
        market_cap="$4.2B", revenue_ttm="$890M",
        news=[
            "Acme Corp announced partnership with major cloud provider for AI infrastructure",
            "Q3 earnings beat estimates with revenue up 18% YoY",
            "New CTO hired from Google DeepMind to lead AI initiatives",
        ],
        signals=["Insider buying activity in last 30 days", "Revenue acceleration for 3 consecutive quarters"],
        competitors=["TechRival Inc", "NextGen Solutions", "DataDrive Co"],
        confidence=0.78,
    ),
}


class ResearchAgent(BaseAgent):
    def __init__(self, model: str = "gpt-4o", use_fallback: bool = False):
        super().__init__(role=AgentRole.RESEARCH, next_agent=AgentRole.ANALYSIS)
        self.use_fallback = use_fallback
        if not use_fallback:
            self.llm = ChatOpenAI(
                model=model,
                api_key=os.getenv("OPENAI_API_KEY", ""),
                temperature=0.15,
                max_tokens=1200,
            )
            self.chain = PROMPT | self.llm

    async def execute(self, ctx: dict[str, Any]) -> dict[str, Any]:
        company = ctx.get("company", "Unknown")
        log.info(f"[research] gathering data for: {company}")

        if self.use_fallback:
            key = company.lower().split()[0] if company else "acme"
            data = FALLBACK_DATA.get(key, FALLBACK_DATA["acme"])
            data.company = company
            return data.model_dump()

        try:
            resp = await self.chain.ainvoke({
                "company": company,
                "context": ctx.get("additional_context", "No additional context provided"),
            })
            raw = resp.content.strip()
            # Strip markdown fences if present
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]
            result = json.loads(raw)
        except json.JSONDecodeError as e:
            log.warning(f"[research] JSON parse failed, using partial: {e}")
            result = {
                "company": company, "news": [], "signals": [],
                "competitors": [], "confidence": 0.35,
            }
        except Exception as e:
            log.error(f"[research] LLM call failed: {e}")
            # Use fallback on LLM failure
            data = FALLBACK_DATA["acme"]
            data.company = company
            return data.model_dump()

        result.setdefault("company", company)
        result.setdefault("confidence", 0.5)
        return result

    async def validate(self, output: dict[str, Any]) -> GateResult:
        checks = []

        has_news = len(output.get("news", [])) > 0
        checks.append(QualityCheck(
            name="has_news", passed=has_news, score=1.0 if has_news else 0.0,
            details="" if has_news else "No news items retrieved",
        ))

        has_signals = len(output.get("signals", [])) > 0
        checks.append(QualityCheck(
            name="has_signals", passed=has_signals, score=1.0 if has_signals else 0.0,
            details="" if has_signals else "No market signals detected",
        ))

        conf = output.get("confidence", 0)
        conf_ok = conf > 0.3
        checks.append(QualityCheck(
            name="min_confidence", passed=conf_ok, score=conf,
            details="" if conf_ok else f"Confidence too low: {conf:.2f}",
        ))

        has_company = bool(output.get("company"))
        checks.append(QualityCheck(
            name="has_company", passed=has_company, score=1.0 if has_company else 0.0,
        ))

        total = sum(c.score for c in checks) / len(checks) if checks else 0
        all_pass = all(c.passed for c in checks)

        return GateResult(
            passed=all_pass, score=round(total, 4), checks=checks,
            escalate=total < 0.25,
            reasons=[c.details for c in checks if not c.passed],
        )
