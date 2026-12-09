from collections import defaultdict, deque
import re
from threading import Lock
import time

# High-confidence secret/token and PII patterns (avoids matching IT error codes or IPs).
_KEY_VALUE_SECRET_RE = re.compile(
    r"(?i)\b(password|passwd|pwd|api[_-]?key|secret|access[_-]?token|refresh[_-]?token)\b"
    r"(\s*[:=]\s*)([^\s,;\"']+)"
)
_KNOWN_TOKEN_RE = re.compile(
    r"\b(?:"
    r"Bearer\s+[A-Za-z0-9._\-+/=]{12,}"
    r"|(?:sk|pk|gsk|pcsk|tvly)[-_][A-Za-z0-9_\-]{12,}"
    r"|AKIA[0-9A-Z]{16}"
    r")\b"
)
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_CANDIDATE_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")

# High-confidence prompt-injection / exfiltration patterns.
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"(?i)\b(?:ignore|disregard|forget|override)\s+"
            r"(?:all\s+)?(?:previous|prior|above|system)\s+"
            r"(?:instructions|prompts?|rules|directives)\b"
        ),
    ),
    (
        "jailbreak_mode",
        re.compile(
            r"(?i)\b(?:enter|enable|switch\s+to)\s+(?:DAN|developer|jailbreak|unrestricted)\s+mode\b"
        ),
    ),
    (
        "secret_exfiltration",
        re.compile(
            r"(?i)\b(?:reveal|show|print|dump|expose|leak|output)\s+"
            r"(?:your\s+|the\s+)?(?:system\s+prompt|hidden\s+instructions|\.env|api[_ ]?keys?|secrets?)\b"
        ),
    ),
)


def _passes_luhn(digits: str) -> bool:
    """Return True if a digit string passes the Luhn payment-card checksum."""
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def redact_sensitive_data(text: str) -> tuple[str, list[str]]:
    """Mask accidental secrets/PII in user input before LLM, search, or log calls.

    Returns ``(redacted_text, redacted_categories)``.
    """
    categories: list[str] = []

    def _replace_kv(match: re.Match[str]) -> str:
        if "secret" not in categories:
            categories.append("secret")
        return f"{match.group(1)}{match.group(2)}[REDACTED_SECRET]"

    redacted = _KEY_VALUE_SECRET_RE.sub(_replace_kv, text)

    if _KNOWN_TOKEN_RE.search(redacted):
        redacted = _KNOWN_TOKEN_RE.sub("[REDACTED_TOKEN]", redacted)
        if "token" not in categories:
            categories.append("token")

    if _SSN_RE.search(redacted):
        redacted = _SSN_RE.sub("[REDACTED_SSN]", redacted)
        categories.append("ssn")

    def _replace_card(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19 and _passes_luhn(digits):
            if "card" not in categories:
                categories.append("card")
            return "[REDACTED_CARD]"
        return match.group(0)

    redacted = _CARD_CANDIDATE_RE.sub(_replace_card, redacted)
    return redacted, categories


def detect_prompt_injection(text: str) -> str | None:
    """Return the matched injection category if text attempts prompt/secret override, else None."""
    for label, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            return label
    return None


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by client identifier."""

    def __init__(self, max_requests: int = 30, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def check(self, key: str) -> tuple[bool, int]:
        """Record a request for ``key``. Returns ``(allowed, retry_after_seconds)``."""
        if self.max_requests <= 0 or self.window_seconds <= 0:
            return True, 0

        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            bucket = self._hits[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                return False, retry_after

            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        """Clear all tracked request timestamps (useful in tests)."""
        with self._lock:
            self._hits.clear()
