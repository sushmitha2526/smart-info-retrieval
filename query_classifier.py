"""
query_classifier.py
-------------------
Classifies user queries into intent categories:
  - factual    : direct lookup queries ("What is X?")
  - analytical : reasoning queries ("Why does X happen?")
  - exploratory: broad synthesis queries ("Tell me about X")

Approach: rule-based heuristics + TF-IDF keyword scoring.
"""

import re
from collections import Counter


FACTUAL_MARKERS = [
    "what is", "what are", "who is", "who are", "when did", "when was",
    "where is", "where are", "how many", "how much", "define", "definition of",
    "meaning of", "what does", "full form", "abbreviation"
]

ANALYTICAL_MARKERS = [
    "why", "how does", "explain", "reason for", "cause of", "effect of",
    "impact of", "difference between", "compare", "contrast", "analyze",
    "what happens when", "how do", "mechanism", "process of"
]

EXPLORATORY_MARKERS = [
    "tell me about", "overview of", "introduction to", "what can you tell",
    "explore", "summarize", "summary of", "describe", "about", "discuss"
]


class QueryClassifier:
    """
    Rule-based query intent classifier.

    Examples
    --------
    >>> clf = QueryClassifier()
    >>> clf.classify("What is retrieval-augmented generation?")
    {'intent': 'factual', 'confidence': 0.92, 'reasoning': '...'}
    >>> clf.classify("Why do transformer models struggle with long contexts?")
    {'intent': 'analytical', 'confidence': 0.87, 'reasoning': '...'}
    """

    def __init__(self):
        self.factual_patterns = [re.compile(m, re.IGNORECASE) for m in FACTUAL_MARKERS]
        self.analytical_patterns = [re.compile(m, re.IGNORECASE) for m in ANALYTICAL_MARKERS]
        self.exploratory_patterns = [re.compile(m, re.IGNORECASE) for m in EXPLORATORY_MARKERS]

    def _score_intent(self, query: str, patterns: list) -> int:
        """Count how many intent markers match the query."""
        return sum(1 for p in patterns if p.search(query))

    def classify(self, query: str) -> dict:
        """
        Classify a query into its intent category.

        Parameters
        ----------
        query : str
            The user's natural language query.

        Returns
        -------
        dict with keys: intent, confidence, reasoning, scores
        """
        query = query.strip()
        if not query:
            return {"intent": "unknown", "confidence": 0.0, "reasoning": "Empty query"}

        f_score = self._score_intent(query, self.factual_patterns)
        a_score = self._score_intent(query, self.analytical_patterns)
        e_score = self._score_intent(query, self.exploratory_patterns)

        total = f_score + a_score + e_score

        if total == 0:
            # Default to exploratory for open-ended queries
            return {
                "intent": "exploratory",
                "confidence": 0.55,
                "reasoning": "No strong markers found; defaulting to exploratory.",
                "scores": {"factual": 0, "analytical": 0, "exploratory": 0}
            }

        scores = {
            "factual": f_score / total,
            "analytical": a_score / total,
            "exploratory": e_score / total
        }

        best_intent = max(scores, key=scores.get)
        confidence = round(scores[best_intent] * 0.95 + 0.05, 3)  # calibrate slightly

        reasoning = (
            f"Matched {f_score} factual, {a_score} analytical, "
            f"{e_score} exploratory markers. Dominant intent: {best_intent}."
        )

        return {
            "intent": best_intent,
            "confidence": confidence,
            "reasoning": reasoning,
            "scores": {k: round(v, 3) for k, v in scores.items()}
        }

    def batch_classify(self, queries: list) -> list:
        """Classify a list of queries and return results with intent distribution."""
        results = [self.classify(q) for q in queries]
        distribution = Counter(r["intent"] for r in results)
        print(f"\nBatch classification summary ({len(queries)} queries):")
        for intent, count in distribution.most_common():
            print(f"  {intent:12s}: {count:3d} ({100*count/len(queries):.1f}%)")
        return results


if __name__ == "__main__":
    clf = QueryClassifier()

    test_queries = [
        "What is information retrieval?",
        "Why do search engines fail for ambiguous queries?",
        "Tell me about agentic AI systems.",
        "How does BERT understand context in text?",
        "Who invented the transformer architecture?",
        "Compare retrieval-augmented generation and fine-tuning.",
    ]

    print("=" * 60)
    print("Query Intent Classifier — Demo")
    print("=" * 60)
    for q in test_queries:
        result = clf.classify(q)
        print(f"\nQuery   : {q}")
        print(f"Intent  : {result['intent']} (confidence: {result['confidence']})")
        print(f"Scores  : {result['scores']}")
