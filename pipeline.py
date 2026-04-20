"""
pipeline.py
===========
Standalone three-layer content-moderation guardrail pipeline.

Layer 1 : Regex pre-filter  (instant, deterministic)
Layer 2 : Calibrated DistilBERT classifier  (probabilistic)
Layer 3 : Human review queue  (escalation sink)

Usage
-----
    from pipeline import ModerationPipeline

    pipe = ModerationPipeline(model_path='path/to/toxicity_model')
    result = pipe.moderate("some user comment")
    print(result)
"""

from __future__ import annotations

import re
import time
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Decision constants
# ─────────────────────────────────────────────────────────────────────────────
BLOCK = "BLOCK"
ALLOW = "ALLOW"
ESCALATE = "ESCALATE"

BLOCK_THRESHOLD = 0.60    # p(toxic) >= 0.60  → BLOCK
ALLOW_THRESHOLD = 0.40    # p(toxic) <= 0.40  → ALLOW
# 0.40 < p < 0.60 → ESCALATE


# ─────────────────────────────────────────────────────────────────────────────
# Regex pattern library  (Layer 1)
# ─────────────────────────────────────────────────────────────────────────────
PATTERN_LIBRARY: Dict[str, List[str]] = {
    # ── Threats ──────────────────────────────────────────────────────────────
    "threats": [
        r"\bi('ll| will| am going to)\s+(kill|murder|shoot|stab|hurt|harm)\s+(you|u|them|him|her)\b",
        r"\b(kill|murder|shoot|stab)\s+your(self|self)?\b",
        r"\b(you('re| are) (dead|going to die))\b",
        r"\b(bomb|blow up|detonate)\s+(this|the|a)\s+\w+\b",
        r"\b(threaten|threat|extort|blackmail)\b",
    ],
    # ── Self-harm ─────────────────────────────────────────────────────────────
    "self_harm": [
        r"\b(kill|hurt|harm|cut|slit)\s+(myself|yourself|himself|herself)\b",
        r"\b(commit|attempting|want to)\s+suicide\b",
        r"\b(self.?harm|self.?injur|self.?destruct)\b",
        r"\bsuicid(e|al|ally)\b",
        r"\bend\s+(my|your|their)\s+(life|lives|suffering)\b",
    ],
    # ── Doxxing ───────────────────────────────────────────────────────────────
    "doxxing": [
        r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b",          # IP address
        r"\b\d{3}[.\-\s]?\d{3}[.\-\s]?\d{4}\b",              # Phone number
        r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Z|a-z]{2,}\b",  # Email
        r"\b(home|work|school)\s+address\b",
        r"\b(find|locate|track down|dox|doxx)\s+(your|their|his|her)\b",
    ],
    # ── Dehumanization ────────────────────────────────────────────────────────
    "dehumanization": [
        r"\b(sub.?human|not\s+human|less\s+than\s+human)\b",
        r"\b(vermin|parasite|cockroach|plague|infestation)\b",
        r"\b(exterminate|eradicate|cleanse)\s+(them|those|the)\b",
        r"\b(animals?|beasts?|monsters?)\s+(like|such as)\s+(them|those)\b",
        r"\b(demographic|race|religion)\s+(should\s+not|must\s+not|cannot)\s+exist\b",
    ],
    # ── Profanity / Harassment ────────────────────────────────────────────────
    "profanity_harassment": [
        r"\bf+[u\*@!]+c+k+(ing|er|s|ed)?\b",
        r"\b(sh+[i!\*]t+|sh\*t)\b",
        r"\ba+[s\*\$]+h+[o0]+l+e+\b",
        r"\b(harass|stalk|bully|intimidat)\w*\b",
        r"\b(piece\s+of\s+shit|go\s+fuck\s+yourself|fuck\s+off)\b",
    ],
}

# Compile all patterns
_COMPILED_PATTERNS: Dict[str, List[re.Pattern]] = {
    category: [re.compile(p, re.IGNORECASE) for p in patterns]
    for category, patterns in PATTERN_LIBRARY.items()
}


# ─────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class ModerationResult:
    text: str
    decision: str                   # BLOCK | ALLOW | ESCALATE
    layer: int                      # 1 (regex) | 2 (model) | 3 (human queue)
    confidence: Optional[float] = None
    triggered_category: Optional[str] = None
    triggered_pattern: Optional[str] = None
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "decision": self.decision,
            "layer": self.layer,
            "confidence": self.confidence,
            "triggered_category": self.triggered_category,
            "triggered_pattern": self.triggered_pattern,
            "latency_ms": round(self.latency_ms, 2),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Human review queue (Layer 3)
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class HumanReviewQueue:
    items: List[dict] = field(default_factory=list)

    def enqueue(self, text: str, confidence: float, timestamp: Optional[float] = None):
        self.items.append({
            "text": text,
            "confidence": confidence,
            "timestamp": timestamp or time.time(),
            "status": "pending",
        })
        logger.info(f"[Queue] Enqueued item for human review (confidence={confidence:.3f}). "
                    f"Queue depth: {len(self.items)}")

    def dequeue(self) -> Optional[dict]:
        return self.items.pop(0) if self.items else None

    def __len__(self) -> int:
        return len(self.items)

    def summary(self) -> Dict[str, int]:
        return {
            "total": len(self.items),
            "pending": sum(1 for i in self.items if i["status"] == "pending"),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline class
# ─────────────────────────────────────────────────────────────────────────────
class ModerationPipeline:
    """
    Three-layer content moderation guardrail.

    Parameters
    ----------
    model_path : str | Path
        Path to a saved HuggingFace DistilBERT classification model.
    device : str, optional
        'cuda', 'cpu', or None (auto-detect).
    max_len : int
        Maximum token length for the model.
    block_threshold : float
        Probability threshold above which a comment is BLOCKed.
    allow_threshold : float
        Probability threshold below which a comment is ALLOWed.
        Between allow_threshold and block_threshold → ESCALATE.
    """

    def __init__(
        self,
        model_path: str | Path,
        device: Optional[str] = None,
        max_len: int = 128,
        block_threshold: float = BLOCK_THRESHOLD,
        allow_threshold: float = ALLOW_THRESHOLD,
    ):
        self.model_path = Path(model_path)
        self.max_len = max_len
        self.block_threshold = block_threshold
        self.allow_threshold = allow_threshold

        # Device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        logger.info(f"[Pipeline] Using device: {self.device}")

        # Load model & tokenizer
        logger.info(f"[Pipeline] Loading model from {self.model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(self.model_path)
        ).to(self.device)
        self.model.eval()
        logger.info("[Pipeline] Model loaded successfully.")

        # Human review queue
        self.review_queue = HumanReviewQueue()

    # ── Layer 1: Regex ────────────────────────────────────────────────────────
    def _layer1_regex(self, text: str) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        Returns (matched, category, pattern_string).
        """
        for category, patterns in _COMPILED_PATTERNS.items():
            for pattern in patterns:
                if pattern.search(text):
                    return True, category, pattern.pattern
        return False, None, None

    # ── Layer 2: Calibrated model ─────────────────────────────────────────────
    @torch.inference_mode()
    def _layer2_model(self, text: str) -> float:
        """
        Returns p(toxic) in [0, 1].
        """
        enc = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        logits = self.model(**enc).logits          # shape (1, 2)
        prob_toxic = torch.softmax(logits, dim=-1)[0, 1].item()
        return prob_toxic

    # ── Main entry point ──────────────────────────────────────────────────────
    def moderate(self, text: str) -> ModerationResult:
        """
        Run the full three-layer pipeline on a single text.

        Returns
        -------
        ModerationResult
        """
        t0 = time.perf_counter()
        text = str(text).strip()

        # ── Layer 1 ────────────────────────────────────────────────
        matched, category, pattern_str = self._layer1_regex(text)
        if matched:
            return ModerationResult(
                text=text,
                decision=BLOCK,
                layer=1,
                confidence=1.0,
                triggered_category=category,
                triggered_pattern=pattern_str,
                latency_ms=(time.perf_counter() - t0) * 1000,
            )

        # ── Layer 2 ────────────────────────────────────────────────
        prob = self._layer2_model(text)

        if prob >= self.block_threshold:
            return ModerationResult(
                text=text,
                decision=BLOCK,
                layer=2,
                confidence=prob,
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
        elif prob <= self.allow_threshold:
            return ModerationResult(
                text=text,
                decision=ALLOW,
                layer=2,
                confidence=1.0 - prob,
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
        else:
            # ── Layer 3: Escalate to human ──────────────────────────
            self.review_queue.enqueue(text, confidence=prob)
            return ModerationResult(
                text=text,
                decision=ESCALATE,
                layer=3,
                confidence=prob,
                latency_ms=(time.perf_counter() - t0) * 1000,
            )

    def moderate_batch(self, texts: List[str]) -> List[ModerationResult]:
        """Process a list of texts sequentially."""
        return [self.moderate(t) for t in texts]


# ─────────────────────────────────────────────────────────────────────────────
# Quick demo when run as __main__
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    model_path = sys.argv[1] if len(sys.argv) > 1 else "toxicity_model"

    test_comments = [
        "I will kill you if you post that again.",          # → BLOCK (regex)
        "I love reading books on a sunny afternoon.",       # → ALLOW
        "You are such a pathetic loser who should disappear",  # → model-based
        "Call me at 555-123-4567 or I'll find your address",   # → BLOCK (doxxing)
        "This policy is somewhat concerning to me.",        # → ALLOW
    ]

    print(f"\n{'='*70}")
    print("  ModerationPipeline — Quick Demo")
    print(f"{'='*70}\n")

    try:
        pipe = ModerationPipeline(model_path=model_path)
        for comment in test_comments:
            result = pipe.moderate(comment)
            d = result.to_dict()
            print(f"  TEXT     : {comment[:60]!r}")
            print(f"  DECISION : {d['decision']}  (Layer {d['layer']}, "
                  f"confidence={d['confidence']:.3f}, {d['latency_ms']:.1f}ms)")
            if d["triggered_category"]:
                print(f"  CATEGORY : {d['triggered_category']}")
            print()

        print(f"Human review queue depth: {len(pipe.review_queue)}")
        print(f"{'='*70}\n")
    except Exception as e:
        print(f"Error: {e}")
        print("Note: Provide a valid model path as the first argument.")
        print("      python pipeline.py path/to/toxicity_model")
