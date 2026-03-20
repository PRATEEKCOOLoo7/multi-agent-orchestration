import asyncio
import logging
import sys

from agents.research import ResearchAgent
from agents.analysis import AnalysisAgent
from agents.outreach import OutreachAgent
from agents.base import AgentRole
from orchestrator.coordinator import Coordinator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("main")

# Sample prospect data — representing real CRM-sourced leads
PROSPECTS = [
    {
        "company": "Meridian Financial Group",
        "additional_context": (
            "Mid-market wealth management firm, $2.1B AUM, recently announced "
            "digital transformation initiative. Looking to automate client "
            "reporting and portfolio rebalancing. CTO hired from Fidelity 6 months ago."
        ),
        "lead_info": {
            "name": "Rachel Torres",
            "title": "Chief Technology Officer",
            "company": "Meridian Financial Group",
            "industry": "wealth management",
        },
    },
    {
        "company": "Apex Venture Partners",
        "additional_context": (
            "Series B VC firm, $450M fund. Invested in 3 AI startups in last quarter. "
            "Managing partner spoke at AI summit about AI-native due diligence tools."
        ),
        "lead_info": {
            "name": "David Kim",
            "title": "Managing Partner",
            "company": "Apex Venture Partners",
            "industry": "venture capital",
        },
    },
]


async def run_single(prospect: dict, use_fallback: bool = True):
    coord = Coordinator()
    coord.register(ResearchAgent(use_fallback=use_fallback))
    coord.register(AnalysisAgent(use_fallback=use_fallback))
    coord.register(OutreachAgent(use_fallback=use_fallback))

    result = await coord.run_pipeline(prospect)

    print(f"\n{'='*60}")
    print(f"  Pipeline: {prospect['company']}")
    print(f"  Status: {result.status.value}")
    print(f"  Agents: {' → '.join(result.agents_run)}")
    print(f"  Time: {result.total_ms}ms")
    print(f"{'='*60}")

    for i, h in enumerate(result.chain):
        status = "✓" if not h.needs_review else "⚠"
        print(f"\n  [{status}] {h.src.value.upper()} (confidence: {h.confidence:.3f})")

        output = h.ctx.get("output", {})
        if not output:
            continue

        if h.src == AgentRole.RESEARCH:
            news = output.get("news", [])
            signals = output.get("signals", [])
            print(f"      News: {len(news)} items")
            for n in news[:2]:
                print(f"        - {n[:70]}...")
            print(f"      Signals: {', '.join(signals[:3]) if signals else 'none'}")

        elif h.src == AgentRole.ANALYSIS:
            print(f"      Risk: {output.get('risk_score', 'N/A')}/10")
            print(f"      Opportunity: {output.get('opp_score', 'N/A')}/10")
            print(f"      Recommendation: {output.get('recommendation', 'N/A')}")
            ev = output.get("evidence", [])
            for e in ev[:2]:
                print(f"        - {e[:70]}")

        elif h.src == AgentRole.OUTREACH:
            print(f"      To: {output.get('lead_name', 'N/A')}")
            print(f"      Subject: {output.get('subject', 'N/A')}")
            body = output.get("body", "")
            preview = body[:120].replace("\n", " ")
            print(f"      Body: {preview}...")

    if result.escalation_info:
        print(f"\n  ⚠ ESCALATION: {result.escalation_info}")

    print(f"\n  Summary: {coord.summary}")
    return result


async def main():
    use_fallback = "--live" not in sys.argv
    if use_fallback:
        print("\nRunning with fallback data (no LLM calls)")
        print("Use --live flag to make real API calls\n")
    else:
        print("\nRunning with live LLM calls\n")

    for prospect in PROSPECTS:
        await run_single(prospect, use_fallback=use_fallback)

    print("\n" + "="*60)
    print("  All pipelines complete.")
    print("="*60 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
