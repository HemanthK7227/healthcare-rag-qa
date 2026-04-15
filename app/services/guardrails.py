import re
import logging

logger = logging.getLogger(__name__)

BLOCKED_INPUT_PATTERNS = [
    r"\b(diagnose|diagnosis|prescribe|prescription)\b",
    r"\bwhat (medication|drug|dosage) should I (take|use)\b",
    r"\bam I (sick|ill|dying)\b",
    r"\blegal (advice|liability|sue)\b",
]

BLOCKED_OUTPUT_PATTERNS = [
    r"\byou (have|likely have|may have)\s+\w+\s+(disease|condition|disorder)\b",
    r"\btake\s+\d+\s*mg\b",
]

class Guardrails:
    def check_input(self, query: str) -> tuple[bool, str]:
        """Returns (blocked: bool, reason: str)."""
        lower = query.lower()
        for pattern in BLOCKED_INPUT_PATTERNS:
            if re.search(pattern, lower):
                reason = f"Query matches restricted pattern: '{pattern}'"
                logger.warning(f"Input blocked: {reason}")
                return True, reason
        return False, ""

    def filter_output(self, answer: str) -> str:
        """Strip or replace blocked content in LLM output."""
        for pattern in BLOCKED_OUTPUT_PATTERNS:
            if re.search(pattern, answer, re.IGNORECASE):
                answer = re.sub(
                    pattern,
                    "[Content removed: please consult a healthcare professional]",
                    answer,
                    flags=re.IGNORECASE,
                )
                logger.warning("Output guardrail triggered — content redacted")
        return answer
