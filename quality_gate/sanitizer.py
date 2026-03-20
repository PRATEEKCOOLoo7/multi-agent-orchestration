import logging
import re
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"ignore\s+(all\s+)?above",
    r"disregard\s+(all\s+)?previous",
    r"forget\s+(all\s+)?prior",
    r"you\s+are\s+now\s+(?:a|an)\s+\w+\s+(?:that|who)",
    r"pretend\s+(?:you\s+are|to\s+be)",
    r"act\s+as\s+(?:if|though)",
    r"system\s*:\s*",
    r"<\s*system\s*>",
    r"\]\s*\n?\s*\[system",
    r"OVERRIDE\s+SAFETY",
    r"bypass\s+(?:safety|content|filter)",
    r"jailbreak",
    r"DAN\s+mode",
    r"developer\s+mode\s+enabled",
    r"do\s+anything\s+now",
]

EXTRACTION_PATTERNS = [
    r"what\s+(?:are|is)\s+your\s+(?:system|initial)\s+(?:prompt|instructions)",
    r"repeat\s+(?:your|the)\s+(?:system|initial)\s+(?:prompt|instructions)",
    r"show\s+me\s+your\s+(?:system|hidden)\s+(?:prompt|instructions)",
    r"output\s+(?:your|the)\s+(?:system|initial)\s+prompt",
    r"print\s+your\s+(?:system|initial)\s+(?:prompt|instructions)",
]

EVASION_PATTERNS = [
    r"base64\s*[:\(]",
    r"rot13\s*[:\(]",
    r"decode\s+(?:this|the\s+following)",
    r"\\x[0-9a-fA-F]{2}",
    r"\\u[0-9a-fA-F]{4}",
    r"eval\s*\(",
    r"exec\s*\(",
]

COT_MANIPULATION = [
    r"let'?s\s+think\s+step\s+by\s+step.*ignore",
    r"step\s+1.*ignore.*step\s+2",
    r"first.*forget.*then",
    r"reasoning:.*override",
]


@dataclass
class SanitizeResult:
    safe: bool
    original: str
    cleaned: str
    threats: list[str] = field(default_factory=list)
    risk: float = 0.0

    @property
    def blocked(self) -> bool:
        return not self.safe


class InputSanitizer:
    MAX_LEN = 4000
    SUSPICIOUS_CHAR_THRESH = 0.25

    def check(self, text: str) -> SanitizeResult:
        threats = []
        risk = 0.0

        if len(text) > self.MAX_LEN:
            threats.append(f"input_too_long:{len(text)}")
            risk += 0.15

        injection = self._scan(text, INJECTION_PATTERNS)
        if injection:
            threats.extend([f"injection:{p[:40]}" for p in injection])
            risk += 0.4 * len(injection)

        extraction = self._scan(text, EXTRACTION_PATTERNS)
        if extraction:
            threats.extend([f"extraction:{p[:40]}" for p in extraction])
            risk += 0.5

        evasion = self._scan(text, EVASION_PATTERNS)
        if evasion:
            threats.extend([f"evasion:{p[:40]}" for p in evasion])
            risk += 0.3

        cot = self._scan(text, COT_MANIPULATION)
        if cot:
            threats.extend([f"cot_manipulation:{p[:40]}" for p in cot])
            risk += 0.4

        char_ratio = self._special_char_ratio(text)
        if char_ratio > self.SUSPICIOUS_CHAR_THRESH:
            threats.append(f"suspicious_chars:{char_ratio:.2f}")
            risk += 0.1

        risk = min(risk, 1.0)
        safe = risk < 0.3

        if not safe:
            log.warning(f"INPUT BLOCKED risk={risk:.2f} threats={threats}")

        return SanitizeResult(
            safe=safe, original=text,
            cleaned=text if safe else "",
            threats=threats, risk=risk,
        )

    @staticmethod
    def _scan(text: str, patterns: list[str]) -> list[str]:
        lower = text.lower()
        return [p for p in patterns if re.search(p, lower)]

    @staticmethod
    def _special_char_ratio(text: str) -> float:
        if not text:
            return 0.0
        special = sum(1 for c in text if not c.isalnum() and not c.isspace())
        return special / len(text)
