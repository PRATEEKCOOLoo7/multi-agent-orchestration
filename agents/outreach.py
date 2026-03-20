import json
import logging
import os
import re
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from agents.base import BaseAgent, AgentRole
from models.schemas import GateResult, OutreachData, QualityCheck

log = logging.getLogger(__name__)

SYSTEM_MSG = """You are a personalized B2B outreach agent. Craft outreach based on analysis data.

Rules:
- Reference specific data points from the analysis (never generic filler)
- Match tone to the lead's seniority and industry
- Subject line under 50 chars
- Body under 150 words
- Include a clear, low-friction CTA (e.g., 15-min call, not "buy now")
- NEVER include: guaranteed returns, risk-free claims, or aggressive sales language

Output valid JSON only:
{
  "lead_name": "string",
  "company": "string",
  "subject": "string",
  "body": "string",
  "channel": "email",
  "tone_score": 0.0-1.0,
  "personalization_score": 0.0-1.0,
  "confidence": 0.0-1.0
}"""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_MSG),
    ("human", "Analysis:\n{analysis}\n\nLead:\n{lead_info}"),
])

GENERIC_PHRASES = [
    "i hope this finds you well", "i wanted to reach out",
    "i came across your profile", "just following up",
    "touching base", "per our conversation",
]

PROHIBITED_CLAIMS = [
    "guaranteed return", "risk-free", "risk free",
    "you will make money", "100% safe", "can't lose",
    "no risk", "guaranteed profit", "act now",
    "limited time offer", "don't miss out",
]


class OutreachAgent(BaseAgent):
    def __init__(self, model: str = "gpt-4o", use_fallback: bool = False):
        super().__init__(role=AgentRole.OUTREACH, next_agent=AgentRole.CONTENT)
        self.use_fallback = use_fallback
        if not use_fallback:
            self.llm = ChatOpenAI(
                model=model, api_key=os.getenv("OPENAI_API_KEY", ""),
                temperature=0.65, max_tokens=600,
            )
            self.chain = PROMPT | self.llm

    async def execute(self, ctx: dict[str, Any]) -> dict[str, Any]:
        analysis = ctx.get("output", ctx)
        company = analysis.get("company", "Target Co")
        lead = ctx.get("lead_info", {
            "name": "Decision Maker", "title": "VP of Finance",
            "company": company, "industry": "technology",
        })
        log.info(f"[outreach] crafting message for: {lead.get('name')} at {company}")

        if self.use_fallback:
            rec = analysis.get("recommendation", "watch")
            evidence = analysis.get("evidence", [])
            ev_text = evidence[0] if evidence else "strong market position"

            return OutreachData(
                lead_name=lead.get("name", "there"),
                company=company,
                subject=f"{company}'s growth trajectory",
                body=(
                    f"Hi {lead.get('name', 'there')},\n\n"
                    f"I noticed {company}'s recent momentum — {ev_text.lower()}. "
                    f"We've been helping companies in {lead.get('industry', 'your space')} "
                    f"leverage AI-driven analytics for pipeline management.\n\n"
                    f"Based on your {lead.get('title', 'role')}, I think you'd find our "
                    f"approach to {rec} signals particularly relevant.\n\n"
                    f"Would you have 15 minutes this week for a quick call?\n\n"
                    f"Best,\nPrateek"
                ),
                channel="email",
                tone_score=0.82,
                personalization_score=0.75,
                confidence=0.76,
            ).model_dump()

        try:
            resp = await self.chain.ainvoke({
                "analysis": json.dumps(analysis, default=str)[:2000],
                "lead_info": json.dumps(lead),
            })
            raw = resp.content.strip()
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]
            result = json.loads(raw)
        except Exception as e:
            log.warning(f"[outreach] error, using fallback: {e}")
            return OutreachData(
                lead_name=lead.get("name", "there"), company=company,
                subject=f"Quick question about {company}",
                body=f"Hi {lead.get('name', 'there')}, I'd love to discuss how we can help {company}. 15 minutes this week?",
                confidence=0.4,
            ).model_dump()

        result.setdefault("lead_name", lead.get("name", ""))
        result.setdefault("company", company)
        return result

    async def validate(self, output: dict[str, Any]) -> GateResult:
        checks = []
        body = output.get("body", "")
        subj = output.get("subject", "")
        body_lower = body.lower()

        # Subject length
        subj_ok = 0 < len(subj) <= 50
        checks.append(QualityCheck(
            name="subject_length", passed=subj_ok,
            score=1.0 if subj_ok else 0.3,
            details="" if subj_ok else f"Subject is {len(subj)} chars (max 50)",
        ))

        # Body word count
        word_count = len(body.split())
        body_ok = 20 <= word_count <= 160
        checks.append(QualityCheck(
            name="body_length", passed=body_ok,
            score=1.0 if body_ok else 0.4,
            details="" if body_ok else f"Body is {word_count} words (target 20-150)",
        ))

        # Generic phrase detection
        generic_found = [p for p in GENERIC_PHRASES if p in body_lower]
        not_generic = len(generic_found) == 0
        checks.append(QualityCheck(
            name="not_generic", passed=not_generic,
            score=1.0 if not_generic else 0.2,
            details="" if not_generic else f"Generic phrases: {generic_found}",
        ))

        # Compliance - prohibited claims
        violations = [p for p in PROHIBITED_CLAIMS if p in body_lower]
        compliant = len(violations) == 0
        checks.append(QualityCheck(
            name="compliance", passed=compliant,
            score=1.0 if compliant else 0.0,
            details="" if compliant else f"Prohibited: {violations}",
        ))

        # CTA detection
        cta_words = ["schedule", "book", "chat", "call", "meet", "15 minutes",
                      "quick call", "let me know", "interested", "this week"]
        has_cta = any(w in body_lower for w in cta_words)
        checks.append(QualityCheck(
            name="has_cta", passed=has_cta,
            score=1.0 if has_cta else 0.3,
            details="" if has_cta else "No clear call-to-action found",
        ))

        # Personalization (references company or lead name)
        lead_name = output.get("lead_name", "").lower()
        company = output.get("company", "").lower()
        personalized = (lead_name and lead_name in body_lower) or (company and company in body_lower)
        checks.append(QualityCheck(
            name="personalized", passed=personalized,
            score=1.0 if personalized else 0.2,
            details="" if personalized else "Message doesn't reference lead name or company",
        ))

        total = sum(c.score for c in checks) / len(checks)
        return GateResult(
            passed=all(c.passed for c in checks), score=round(total, 4),
            checks=checks, escalate=not compliant,
            reasons=[c.details for c in checks if not c.passed],
        )
