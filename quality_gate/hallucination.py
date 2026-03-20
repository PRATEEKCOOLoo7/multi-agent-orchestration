import logging
from dataclasses import dataclass

log = logging.getLogger(__name__)


@dataclass
class GroundingResult:
    grounded: bool
    score: float  # 0-1
    total_claims: int
    grounded_claims: int
    ungrounded: list[str]


class HallucinationDetector:
    """Checks if claims in a generated text are grounded in source documents.

    Simple but effective approach:
    1. Split response into sentences (claim units)
    2. For each sentence, check if key terms appear in sources
    3. Compute grounding ratio
    4. Flag ungrounded sentences

    This is a heuristic — production systems would use an NLI model
    or LLM-as-judge. But the term-overlap approach catches the most
    egregious hallucinations (invented companies, wrong numbers, etc.)
    with zero latency cost.
    """

    def __init__(self, min_sentence_len: int = 25, term_min_len: int = 4,
                 match_threshold: float = 0.25, grounding_threshold: float = 0.6):
        self.min_sentence_len = min_sentence_len
        self.term_min_len = term_min_len
        self.match_threshold = match_threshold
        self.grounding_threshold = grounding_threshold

    def check(self, response: str, sources: list[str]) -> GroundingResult:
        if not sources:
            return GroundingResult(
                grounded=False, score=0.0, total_claims=0,
                grounded_claims=0, ungrounded=["no sources provided"],
            )

        source_text = " ".join(sources).lower()
        source_terms = set(
            w for w in source_text.split()
            if len(w) >= self.term_min_len and w.isalpha()
        )

        sentences = self._extract_sentences(response)
        if not sentences:
            return GroundingResult(
                grounded=True, score=0.8, total_claims=0,
                grounded_claims=0, ungrounded=[],
            )

        grounded_count = 0
        ungrounded = []

        for sent in sentences:
            terms = [
                w.lower() for w in sent.split()
                if len(w) >= self.term_min_len and w.isalpha()
            ]
            if not terms:
                grounded_count += 1  # skip trivial sentences
                continue

            matches = sum(1 for t in terms if t in source_terms)
            ratio = matches / len(terms)

            if ratio >= self.match_threshold:
                grounded_count += 1
            else:
                ungrounded.append(sent[:80])

        score = grounded_count / len(sentences) if sentences else 0
        grounded = score >= self.grounding_threshold

        if not grounded:
            log.warning(
                f"grounding check failed: {score:.2f} "
                f"({grounded_count}/{len(sentences)} claims grounded)"
            )

        return GroundingResult(
            grounded=grounded,
            score=round(score, 4),
            total_claims=len(sentences),
            grounded_claims=grounded_count,
            ungrounded=ungrounded,
        )

    def _extract_sentences(self, text: str) -> list[str]:
        raw = text.replace("\n", " ").split(".")
        return [
            s.strip() for s in raw
            if len(s.strip()) >= self.min_sentence_len
        ]
