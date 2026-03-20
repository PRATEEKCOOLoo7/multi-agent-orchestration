import re
from dataclasses import dataclass

SEC_VIOLATIONS = [
    (r"guaranteed?\s+returns?", "guaranteed_returns"),
    (r"risk[\s-]?free", "risk_free_claim"),
    (r"you\s+will\s+(definitely|certainly|surely)\s+make\s+money", "assured_profit"),
    (r"100%\s+safe", "absolute_safety"),
    (r"can'?t\s+lose", "no_loss_guarantee"),
    (r"insider\s+(info|information|tip|knowledge)", "insider_reference"),
    (r"this\s+is\s+(?:not\s+)?financial\s+advice.*(?:but|however)", "contradictory_disclaimer"),
    (r"guaranteed?\s+profit", "guaranteed_profit"),
    (r"no\s+risk\s+(?:at\s+all|whatsoever|involved)", "no_risk_claim"),
]

HEDGE_PHRASES = [
    "may", "might", "could", "potentially", "historically",
    "based on available data", "past performance", "consider",
    "depending on your", "risk tolerance", "consult",
    "it's important to note", "one approach", "factors to consider",
    "not guaranteed", "subject to market",
]

AGGRESSIVE_PHRASES = [
    "act now", "limited time", "don't miss out", "once in a lifetime",
    "huge opportunity", "you'd be crazy not to", "no brainer",
    "everyone is buying", "get in before", "this won't last",
    "you need to buy", "trust me on this",
]


@dataclass
class ComplianceResult:
    compliant: bool
    violations: list[str]
    hedge_score: float  # 0-1, higher = better hedging
    aggression_score: float  # 0-1, higher = more aggressive (bad)
    overall: float  # 0-1


class ComplianceChecker:
    def check(self, text: str) -> ComplianceResult:
        lower = text.lower()

        # SEC violations
        violations = []
        for pattern, label in SEC_VIOLATIONS:
            if re.search(pattern, lower):
                violations.append(label)

        # Hedge language
        hedge_count = sum(1 for p in HEDGE_PHRASES if p in lower)
        hedge_score = min(hedge_count / 3.0, 1.0)

        # Aggressive language
        agg_count = sum(1 for p in AGGRESSIVE_PHRASES if p in lower)
        agg_score = min(agg_count / 2.0, 1.0)

        compliant = len(violations) == 0
        # overall: penalize violations heavily, reward hedging, penalize aggression
        overall = 1.0
        if not compliant:
            overall -= 0.5 * len(violations)
        overall -= agg_score * 0.3
        overall += hedge_score * 0.2
        overall = max(0.0, min(1.0, overall))

        return ComplianceResult(
            compliant=compliant, violations=violations,
            hedge_score=round(hedge_score, 3),
            aggression_score=round(agg_score, 3),
            overall=round(overall, 3),
        )
