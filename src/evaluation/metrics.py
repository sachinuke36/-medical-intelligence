"""
RAGAS-inspired evaluation metrics for RAG systems.

Implements key metrics:
- Faithfulness: Is the answer grounded in the context?
- Answer Relevance: Does the answer address the question?
- Context Relevance: Is the retrieved context relevant?
- Context Precision: Are relevant contexts ranked higher?
- Context Recall: Are all relevant facts retrieved?
"""

from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from enum import Enum
import re

from config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class MetricResult:
    """Result of a metric evaluation."""

    name: str
    score: float  # 0.0 to 1.0
    reasoning: str = ""
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "score": self.score,
            "reasoning": self.reasoning,
            "details": self.details,
        }


class EvaluationMetrics(str, Enum):
    """Available evaluation metrics."""

    FAITHFULNESS = "faithfulness"
    ANSWER_RELEVANCE = "answer_relevance"
    CONTEXT_RELEVANCE = "context_relevance"
    CONTEXT_PRECISION = "context_precision"
    CONTEXT_RECALL = "context_recall"
    CORRECTNESS = "correctness"
    COMPLETENESS = "completeness"


class BaseMetric(ABC):
    """Base class for evaluation metrics."""

    name: str = "base_metric"

    @abstractmethod
    async def evaluate(
        self,
        question: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str] = None,
        llm=None,
    ) -> MetricResult:
        """Evaluate the metric."""
        pass


class FaithfulnessMetric(BaseMetric):
    """
    Measures if the answer is grounded in the provided context.

    Faithfulness = (Claims supported by context) / (Total claims in answer)

    A faithful answer only contains information that can be verified
    from the retrieved context.
    """

    name = "faithfulness"

    async def evaluate(
        self,
        question: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str] = None,
        llm=None,
    ) -> MetricResult:
        """
        Evaluate faithfulness of the answer.

        Args:
            question: User question
            answer: Generated answer
            contexts: Retrieved context passages
            ground_truth: Optional ground truth answer
            llm: LLM for evaluation

        Returns:
            MetricResult with faithfulness score
        """
        if not contexts or not answer:
            return MetricResult(
                name=self.name,
                score=0.0,
                reasoning="No context or answer provided",
            )

        # Extract claims from answer
        claims = self._extract_claims(answer)

        if not claims:
            return MetricResult(
                name=self.name,
                score=1.0,
                reasoning="No factual claims found in answer",
            )

        # Check each claim against context
        combined_context = " ".join(contexts)
        supported_claims = []
        unsupported_claims = []

        for claim in claims:
            if self._is_claim_supported(claim, combined_context, llm):
                supported_claims.append(claim)
            else:
                unsupported_claims.append(claim)

        score = len(supported_claims) / len(claims)

        return MetricResult(
            name=self.name,
            score=score,
            reasoning=f"{len(supported_claims)}/{len(claims)} claims supported by context",
            details={
                "total_claims": len(claims),
                "supported_claims": supported_claims,
                "unsupported_claims": unsupported_claims,
            },
        )

    def _extract_claims(self, text: str) -> List[str]:
        """Extract factual claims from text."""
        # Split into sentences
        sentences = re.split(r'[.!?]+', text)
        claims = []

        # Filter to factual statements
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 20:  # Minimum length for a claim
                # Skip questions and subjective statements
                if not sentence.endswith('?') and not sentence.startswith(('I think', 'Maybe', 'Perhaps')):
                    claims.append(sentence)

        return claims

    def _is_claim_supported(self, claim: str, context: str, llm=None) -> bool:
        """Check if claim is supported by context."""
        # Simple keyword overlap check
        claim_words = set(claim.lower().split())
        context_words = set(context.lower().split())

        # Remove common words
        stop_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
                      'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
                      'should', 'may', 'might', 'must', 'shall', 'can', 'to', 'of', 'in',
                      'for', 'on', 'with', 'at', 'by', 'from', 'as', 'into', 'through',
                      'and', 'or', 'but', 'if', 'then', 'than', 'so', 'that', 'this', 'it'}

        claim_keywords = claim_words - stop_words
        overlap = claim_keywords & context_words

        # Require significant overlap
        if len(claim_keywords) > 0:
            overlap_ratio = len(overlap) / len(claim_keywords)
            return overlap_ratio >= 0.5

        return False


class AnswerRelevanceMetric(BaseMetric):
    """
    Measures if the answer is relevant to the question.

    Checks if the answer addresses what was asked, not just
    whether it contains correct information.
    """

    name = "answer_relevance"

    async def evaluate(
        self,
        question: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str] = None,
        llm=None,
    ) -> MetricResult:
        """Evaluate answer relevance to the question."""
        if not question or not answer:
            return MetricResult(
                name=self.name,
                score=0.0,
                reasoning="No question or answer provided",
            )

        # Extract key terms from question
        question_terms = self._extract_key_terms(question)
        answer_terms = self._extract_key_terms(answer)

        # Check topic alignment
        topic_overlap = question_terms & answer_terms
        topic_score = len(topic_overlap) / max(len(question_terms), 1)

        # Check if answer type matches question type
        question_type = self._get_question_type(question)
        answer_type_match = self._check_answer_type_match(answer, question_type)

        # Combined score
        score = (topic_score * 0.6) + (answer_type_match * 0.4)

        return MetricResult(
            name=self.name,
            score=min(score, 1.0),
            reasoning=f"Topic overlap: {len(topic_overlap)}, Type match: {answer_type_match:.2f}",
            details={
                "question_terms": list(question_terms),
                "answer_terms": list(answer_terms),
                "overlap": list(topic_overlap),
                "question_type": question_type,
            },
        )

    def _extract_key_terms(self, text: str) -> set:
        """Extract key terms from text."""
        # Remove common words and extract meaningful terms
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        stop_words = {'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can',
                      'has', 'her', 'was', 'one', 'our', 'out', 'his', 'have', 'this',
                      'from', 'they', 'been', 'have', 'many', 'some', 'what', 'when',
                      'where', 'which', 'their', 'will', 'each', 'about', 'would'}
        return set(words) - stop_words

    def _get_question_type(self, question: str) -> str:
        """Determine question type."""
        question_lower = question.lower()

        if question_lower.startswith(('what is', 'what are', "what's")):
            return "definition"
        elif question_lower.startswith(('how do', 'how does', 'how to', 'how can')):
            return "explanation"
        elif question_lower.startswith(('why', 'what causes')):
            return "reason"
        elif question_lower.startswith(('is', 'are', 'can', 'do', 'does', 'should')):
            return "yes_no"
        elif 'side effect' in question_lower or 'adverse' in question_lower:
            return "list"
        elif 'interact' in question_lower:
            return "interaction"
        elif 'dose' in question_lower or 'dosage' in question_lower:
            return "quantity"
        else:
            return "general"

    def _check_answer_type_match(self, answer: str, question_type: str) -> float:
        """Check if answer type matches question type."""
        answer_lower = answer.lower()

        if question_type == "definition":
            # Should have "is a" or similar definitional language
            if re.search(r'\bis\s+a\b|\bare\s+\b|refers\s+to', answer_lower):
                return 1.0
            return 0.5

        elif question_type == "yes_no":
            # Should start with yes/no or have clear affirmation/negation
            if re.search(r'^(yes|no|it is|it does|it can|not recommended)', answer_lower):
                return 1.0
            return 0.5

        elif question_type == "list":
            # Should have list indicators or multiple items
            if re.search(r'(include|such as|following|:|\n-|\n\d\.)', answer_lower):
                return 1.0
            return 0.5

        elif question_type == "quantity":
            # Should have numbers/dosage information
            if re.search(r'\d+\s*(mg|ml|mcg|units?|times?|daily|weekly)', answer_lower):
                return 1.0
            return 0.5

        return 0.7  # Default moderate match


class ContextRelevanceMetric(BaseMetric):
    """
    Measures if retrieved contexts are relevant to the question.

    Context Relevance = (Relevant sentences in context) / (Total sentences)
    """

    name = "context_relevance"

    async def evaluate(
        self,
        question: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str] = None,
        llm=None,
    ) -> MetricResult:
        """Evaluate context relevance to the question."""
        if not contexts or not question:
            return MetricResult(
                name=self.name,
                score=0.0,
                reasoning="No context or question provided",
            )

        question_terms = self._extract_key_terms(question)
        total_sentences = 0
        relevant_sentences = 0

        for context in contexts:
            sentences = re.split(r'[.!?]+', context)
            for sentence in sentences:
                if len(sentence.strip()) > 10:
                    total_sentences += 1
                    sentence_terms = self._extract_key_terms(sentence)
                    overlap = question_terms & sentence_terms
                    if len(overlap) >= 2 or len(overlap) / max(len(question_terms), 1) >= 0.3:
                        relevant_sentences += 1

        score = relevant_sentences / max(total_sentences, 1)

        return MetricResult(
            name=self.name,
            score=score,
            reasoning=f"{relevant_sentences}/{total_sentences} sentences relevant to question",
            details={
                "total_sentences": total_sentences,
                "relevant_sentences": relevant_sentences,
                "question_terms": list(question_terms),
            },
        )

    def _extract_key_terms(self, text: str) -> set:
        """Extract key terms from text."""
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        stop_words = {'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can',
                      'has', 'was', 'one', 'our', 'out', 'his', 'have', 'this', 'from',
                      'they', 'been', 'many', 'some', 'what', 'when', 'where', 'which',
                      'their', 'will', 'each', 'about', 'would', 'that', 'with'}
        return set(words) - stop_words


class ContextPrecisionMetric(BaseMetric):
    """
    Measures if relevant contexts are ranked higher.

    Evaluates whether the most relevant pieces of context
    appear earlier in the retrieved results.
    """

    name = "context_precision"

    async def evaluate(
        self,
        question: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str] = None,
        llm=None,
    ) -> MetricResult:
        """Evaluate context precision (ranking quality)."""
        if not contexts or not question:
            return MetricResult(
                name=self.name,
                score=0.0,
                reasoning="No context or question provided",
            )

        question_terms = self._extract_key_terms(question)

        # Score each context by relevance
        context_scores = []
        for context in contexts:
            context_terms = self._extract_key_terms(context)
            overlap = question_terms & context_terms
            score = len(overlap) / max(len(question_terms), 1)
            context_scores.append(score)

        # Calculate precision at k for each position
        precisions = []
        relevant_so_far = 0

        for i, score in enumerate(context_scores):
            if score >= 0.3:  # Threshold for relevance
                relevant_so_far += 1
            precision_at_k = relevant_so_far / (i + 1)
            precisions.append(precision_at_k)

        # Average precision
        avg_precision = sum(precisions) / len(precisions) if precisions else 0.0

        return MetricResult(
            name=self.name,
            score=avg_precision,
            reasoning=f"Average precision across {len(contexts)} contexts",
            details={
                "context_scores": context_scores,
                "precisions_at_k": precisions,
            },
        )

    def _extract_key_terms(self, text: str) -> set:
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        stop_words = {'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can',
                      'has', 'was', 'one', 'have', 'this', 'from', 'they', 'been',
                      'many', 'some', 'what', 'when', 'where', 'which', 'their', 'will'}
        return set(words) - stop_words


class ContextRecallMetric(BaseMetric):
    """
    Measures if all relevant information is retrieved.

    Context Recall = (Ground truth facts in context) / (Total ground truth facts)

    Requires ground truth to evaluate properly.
    """

    name = "context_recall"

    async def evaluate(
        self,
        question: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str] = None,
        llm=None,
    ) -> MetricResult:
        """Evaluate context recall against ground truth."""
        if not ground_truth:
            return MetricResult(
                name=self.name,
                score=0.0,
                reasoning="Ground truth required for recall evaluation",
            )

        if not contexts:
            return MetricResult(
                name=self.name,
                score=0.0,
                reasoning="No context provided",
            )

        # Extract key facts from ground truth
        ground_truth_facts = self._extract_facts(ground_truth)

        if not ground_truth_facts:
            return MetricResult(
                name=self.name,
                score=1.0,
                reasoning="No specific facts in ground truth",
            )

        # Check how many facts are covered by context
        combined_context = " ".join(contexts).lower()
        covered_facts = []
        missing_facts = []

        for fact in ground_truth_facts:
            if self._is_fact_covered(fact, combined_context):
                covered_facts.append(fact)
            else:
                missing_facts.append(fact)

        score = len(covered_facts) / len(ground_truth_facts)

        return MetricResult(
            name=self.name,
            score=score,
            reasoning=f"{len(covered_facts)}/{len(ground_truth_facts)} facts covered by context",
            details={
                "total_facts": len(ground_truth_facts),
                "covered_facts": covered_facts,
                "missing_facts": missing_facts,
            },
        )

    def _extract_facts(self, text: str) -> List[str]:
        """Extract key facts from text."""
        sentences = re.split(r'[.!?]+', text)
        facts = []
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 15:
                facts.append(sentence.lower())
        return facts

    def _is_fact_covered(self, fact: str, context: str) -> bool:
        """Check if a fact is covered in context."""
        fact_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', fact))
        context_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', context))

        overlap = fact_words & context_words
        coverage = len(overlap) / max(len(fact_words), 1)

        return coverage >= 0.5


class RAGMetrics:
    """
    Unified interface for RAG evaluation metrics.

    Usage:
        metrics = RAGMetrics()
        results = await metrics.evaluate_all(
            question="What is metformin?",
            answer="Metformin is a diabetes medication...",
            contexts=["Metformin is used to treat..."],
        )
    """

    def __init__(self, llm=None):
        """
        Initialize RAG metrics.

        Args:
            llm: Optional LLM for advanced evaluation
        """
        self.llm = llm
        self.metrics = {
            EvaluationMetrics.FAITHFULNESS: FaithfulnessMetric(),
            EvaluationMetrics.ANSWER_RELEVANCE: AnswerRelevanceMetric(),
            EvaluationMetrics.CONTEXT_RELEVANCE: ContextRelevanceMetric(),
            EvaluationMetrics.CONTEXT_PRECISION: ContextPrecisionMetric(),
            EvaluationMetrics.CONTEXT_RECALL: ContextRecallMetric(),
        }

        logger.info("Initialized RAGMetrics")

    async def evaluate(
        self,
        metric: EvaluationMetrics,
        question: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str] = None,
    ) -> MetricResult:
        """
        Evaluate a single metric.

        Args:
            metric: Metric to evaluate
            question: User question
            answer: Generated answer
            contexts: Retrieved contexts
            ground_truth: Optional ground truth

        Returns:
            MetricResult
        """
        if metric not in self.metrics:
            raise ValueError(f"Unknown metric: {metric}")

        return await self.metrics[metric].evaluate(
            question=question,
            answer=answer,
            contexts=contexts,
            ground_truth=ground_truth,
            llm=self.llm,
        )

    async def evaluate_all(
        self,
        question: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str] = None,
        metrics: Optional[List[EvaluationMetrics]] = None,
    ) -> Dict[str, MetricResult]:
        """
        Evaluate all specified metrics.

        Args:
            question: User question
            answer: Generated answer
            contexts: Retrieved contexts
            ground_truth: Optional ground truth
            metrics: Metrics to evaluate (default: all)

        Returns:
            Dictionary of metric results
        """
        metrics_to_eval = metrics or list(self.metrics.keys())
        results = {}

        for metric in metrics_to_eval:
            if metric in self.metrics:
                result = await self.evaluate(
                    metric=metric,
                    question=question,
                    answer=answer,
                    contexts=contexts,
                    ground_truth=ground_truth,
                )
                results[metric.value] = result

        return results

    def get_aggregate_score(self, results: Dict[str, MetricResult]) -> float:
        """
        Calculate aggregate score from multiple metrics.

        Args:
            results: Metric results

        Returns:
            Weighted average score
        """
        if not results:
            return 0.0

        total_score = sum(r.score for r in results.values())
        return total_score / len(results)
