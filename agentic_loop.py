"""
agentic_loop.py
---------------
Implements a minimal agentic retrieval loop:

  1. Classify query intent
  2. Retrieve candidate answers (simulated)
  3. Score confidence
  4. If confidence < threshold: reformulate query and retry (up to max_iterations)
  5. Synthesize final answer with citations

This demonstrates the core loop of modern AI search agents.
"""

import random
import time
from query_classifier import QueryClassifier


CONFIDENCE_THRESHOLD = 0.72
MAX_ITERATIONS = 3

# Simulated knowledge base (in production: vector DB / web retrieval)
KNOWLEDGE_BASE = {
    "information retrieval": [
        ("IR is the task of finding relevant documents from a large corpus given a query.", 0.91),
        ("Modern IR systems use dense embeddings and approximate nearest-neighbor search.", 0.85),
        ("Evaluation metrics include precision@k, recall, MRR, and NDCG.", 0.80),
    ],
    "agentic ai": [
        ("Agentic AI systems autonomously plan, act, and reflect to accomplish long-horizon tasks.", 0.93),
        ("Key components: perception, reasoning, memory, action, and feedback loops.", 0.88),
        ("ReAct and Reflexion are prominent agentic frameworks combining reasoning and acting.", 0.82),
    ],
    "transformer": [
        ("Transformers use self-attention to model relationships between all tokens in parallel.", 0.95),
        ("Introduced in 'Attention Is All You Need' (Vaswani et al., 2017).", 0.90),
        ("BERT, GPT, and T5 are prominent transformer-based language models.", 0.87),
    ],
    "default": [
        ("This query relates to an active area of AI research.", 0.60),
        ("Further domain-specific retrieval is recommended.", 0.55),
    ]
}


class AgenticRetrievalLoop:
    """
    A minimal agentic loop for information retrieval with iterative refinement.

    Parameters
    ----------
    confidence_threshold : float
        Minimum confidence to accept an answer (default 0.72).
    max_iterations : int
        Maximum retrieval-refinement cycles (default 3).
    """

    def __init__(self, confidence_threshold=CONFIDENCE_THRESHOLD, max_iterations=MAX_ITERATIONS):
        self.clf = QueryClassifier()
        self.threshold = confidence_threshold
        self.max_iterations = max_iterations
        self.iteration_log = []

    def _retrieve(self, query: str, k: int = 3) -> list:
        """Simulate retrieval from a knowledge base."""
        query_lower = query.lower()
        for key in KNOWLEDGE_BASE:
            if key in query_lower:
                candidates = KNOWLEDGE_BASE[key][:k]
                return candidates
        # Partial match fallback
        for key in KNOWLEDGE_BASE:
            if any(word in query_lower for word in key.split()):
                return KNOWLEDGE_BASE[key][:k]
        return KNOWLEDGE_BASE["default"]

    def _score_results(self, results: list) -> float:
        """Aggregate confidence score from retrieved results."""
        if not results:
            return 0.0
        scores = [r[1] for r in results]
        # Weighted average: top result gets 50% weight
        weights = [0.5] + [0.5 / (len(scores) - 1)] * (len(scores) - 1) if len(scores) > 1 else [1.0]
        return round(sum(s * w for s, w in zip(scores, weights)), 3)

    def _reformulate(self, query: str, iteration: int) -> str:
        """Expand or rephrase query for better retrieval."""
        expansions = [
            f"explain {query}",
            f"overview of {query} in AI research",
            f"key concepts in {query}",
        ]
        return expansions[min(iteration - 1, len(expansions) - 1)]

    def _synthesize(self, query: str, results: list, intent: str) -> str:
        """Combine retrieved passages into a coherent answer."""
        passages = [r[0] for r in results]
        answer = f"[{intent.upper()} QUERY ANSWER]\n\n"
        for i, passage in enumerate(passages, 1):
            answer += f"  {i}. {passage}\n"
        return answer

    def run(self, query: str, verbose: bool = True) -> dict:
        """
        Execute the agentic retrieval loop for a query.

        Parameters
        ----------
        query : str
            The user's query.
        verbose : bool
            Print iteration logs.

        Returns
        -------
        dict with: answer, confidence, iterations, intent, reformulations
        """
        self.iteration_log = []
        current_query = query
        reformulations = []
        final_results = None
        final_confidence = 0.0

        # Step 1: Classify intent
        classification = self.clf.classify(query)
        intent = classification["intent"]

        if verbose:
            print(f"\n{'='*60}")
            print(f"AGENTIC RETRIEVAL LOOP")
            print(f"{'='*60}")
            print(f"Original query : {query}")
            print(f"Intent         : {intent} (confidence: {classification['confidence']})")
            print(f"Threshold      : {self.threshold}")
            print()

        # Step 2: Iterative retrieval-refinement loop
        for i in range(1, self.max_iterations + 1):
            results = self._retrieve(current_query)
            confidence = self._score_results(results)

            log_entry = {
                "iteration": i,
                "query": current_query,
                "results_count": len(results),
                "confidence": confidence
            }
            self.iteration_log.append(log_entry)

            if verbose:
                print(f"Iteration {i}: query='{current_query[:50]}...' " if len(current_query) > 50
                      else f"Iteration {i}: query='{current_query}'")
                print(f"           confidence={confidence} | threshold={self.threshold}")

            final_results = results
            final_confidence = confidence

            if confidence >= self.threshold:
                if verbose:
                    print(f"  -> Confidence threshold met. Stopping loop.\n")
                break
            elif i < self.max_iterations:
                current_query = self._reformulate(query, i)
                reformulations.append(current_query)
                if verbose:
                    print(f"  -> Confidence too low. Reformulating to: '{current_query}'\n")
            else:
                if verbose:
                    print(f"  -> Max iterations reached. Using best available results.\n")

        # Step 3: Synthesize answer
        answer = self._synthesize(query, final_results, intent)

        if verbose:
            print(f"FINAL ANSWER (confidence={final_confidence}):")
            print(answer)
            print(f"Reformulations attempted: {len(reformulations)}")
            print(f"Total iterations: {len(self.iteration_log)}")

        return {
            "original_query": query,
            "answer": answer,
            "confidence": final_confidence,
            "intent": intent,
            "iterations": len(self.iteration_log),
            "reformulations": reformulations,
            "converged": final_confidence >= self.threshold,
            "iteration_log": self.iteration_log
        }


def run_demo():
    agent = AgenticRetrievalLoop()

    queries = [
        "What is information retrieval?",
        "Why are agentic AI systems important?",
        "How does a transformer model work?",
        "What is quantum entanglement?",  # out-of-domain: will trigger reformulation
    ]

    print("\n" + "="*60)
    print("AGENTIC RETRIEVAL DEMO — Varikuppala Sushmitha")
    print("Simulating an intelligent information retrieval agent")
    print("="*60)

    results_summary = []
    for q in queries:
        result = agent.run(q, verbose=True)
        results_summary.append({
            "query": q[:50],
            "converged": result["converged"],
            "confidence": result["confidence"],
            "iterations": result["iterations"]
        })
        time.sleep(0.1)

    print("\n" + "="*60)
    print("SUMMARY TABLE")
    print("="*60)
    print(f"{'Query':<52} {'Conv.':<7} {'Conf.':<7} {'Iters'}")
    print("-"*75)
    for r in results_summary:
        conv = "YES" if r["converged"] else "NO"
        print(f"{r['query']:<52} {conv:<7} {r['confidence']:<7} {r['iterations']}")

    converged_pct = 100 * sum(r["converged"] for r in results_summary) / len(results_summary)
    avg_conf = sum(r["confidence"] for r in results_summary) / len(results_summary)
    print(f"\nConvergence rate : {converged_pct:.0f}%")
    print(f"Avg confidence   : {avg_conf:.3f}")


if __name__ == "__main__":
    run_demo()
