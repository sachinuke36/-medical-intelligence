"""
Main RAG evaluator for end-to-end system evaluation.
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from datetime import datetime
import asyncio

from config.logging_config import get_logger
from src.evaluation.metrics import RAGMetrics, EvaluationMetrics, MetricResult
from src.evaluation.dataset import EvaluationDataset, EvaluationSample

logger = get_logger(__name__)


@dataclass
class EvaluatorConfig:
    """Configuration for the evaluator."""

    metrics: List[EvaluationMetrics] = field(default_factory=lambda: [
        EvaluationMetrics.FAITHFULNESS,
        EvaluationMetrics.ANSWER_RELEVANCE,
        EvaluationMetrics.CONTEXT_RELEVANCE,
        EvaluationMetrics.CONTEXT_PRECISION,
    ])
    batch_size: int = 10
    max_concurrent: int = 5
    timeout_seconds: int = 60
    include_context_recall: bool = False  # Requires ground truth


@dataclass
class EvaluationResult:
    """Result of evaluating a single sample."""

    sample_id: str
    question: str
    metrics: Dict[str, MetricResult]
    aggregate_score: float
    execution_time_ms: float
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "question": self.question,
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
            "aggregate_score": self.aggregate_score,
            "execution_time_ms": self.execution_time_ms,
            "error": self.error,
        }


@dataclass
class BatchEvaluationResult:
    """Result of evaluating a batch/dataset."""

    dataset_name: str
    total_samples: int
    evaluated_samples: int
    failed_samples: int
    results: List[EvaluationResult]
    aggregate_metrics: Dict[str, float]
    execution_time_seconds: float
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "total_samples": self.total_samples,
            "evaluated_samples": self.evaluated_samples,
            "failed_samples": self.failed_samples,
            "results": [r.to_dict() for r in self.results],
            "aggregate_metrics": self.aggregate_metrics,
            "execution_time_seconds": self.execution_time_seconds,
            "timestamp": self.timestamp.isoformat(),
        }

    def get_metric_summary(self) -> Dict[str, Dict[str, float]]:
        """Get summary statistics for each metric."""
        metric_scores: Dict[str, List[float]] = {}

        for result in self.results:
            for metric_name, metric_result in result.metrics.items():
                if metric_name not in metric_scores:
                    metric_scores[metric_name] = []
                metric_scores[metric_name].append(metric_result.score)

        summary = {}
        for metric_name, scores in metric_scores.items():
            if scores:
                summary[metric_name] = {
                    "mean": sum(scores) / len(scores),
                    "min": min(scores),
                    "max": max(scores),
                    "count": len(scores),
                }

        return summary


class RAGEvaluator:
    """
    Evaluates RAG system performance.

    Can evaluate:
    - Individual samples
    - Batches of samples
    - Full datasets

    Integrates with the RAG system to generate answers if needed.

    Usage:
        evaluator = RAGEvaluator()

        # Evaluate single sample
        result = await evaluator.evaluate_sample(sample)

        # Evaluate dataset
        batch_result = await evaluator.evaluate_dataset(dataset)
    """

    def __init__(
        self,
        config: Optional[EvaluatorConfig] = None,
        rag_system=None,
        llm=None,
    ):
        """
        Initialize evaluator.

        Args:
            config: Evaluator configuration
            rag_system: RAG system for generating answers
            llm: LLM for metric evaluation
        """
        self.config = config or EvaluatorConfig()
        self.rag_system = rag_system
        self.metrics = RAGMetrics(llm=llm)

        logger.info("Initialized RAGEvaluator")

    async def evaluate_sample(
        self,
        sample: EvaluationSample,
        generate_answer: bool = True,
    ) -> EvaluationResult:
        """
        Evaluate a single sample.

        Args:
            sample: Evaluation sample
            generate_answer: Whether to generate answer using RAG system

        Returns:
            EvaluationResult
        """
        start_time = datetime.utcnow()

        try:
            # Get or generate answer
            answer = sample.generated_answer
            contexts = sample.contexts

            if generate_answer and self.rag_system and not answer:
                # Generate answer using RAG system
                response = await self.rag_system.process(sample.question)
                answer = response.get("content", "")
                # Extract contexts from agent results if available
                if not contexts:
                    for agent_result in response.get("agent_results", []):
                        if agent_result.get("citations"):
                            contexts.extend([
                                c.get("content", "") for c in agent_result["citations"]
                            ])

            if not answer:
                return EvaluationResult(
                    sample_id=sample.sample_id,
                    question=sample.question,
                    metrics={},
                    aggregate_score=0.0,
                    execution_time_ms=0,
                    error="No answer available for evaluation",
                )

            # Evaluate all metrics
            metrics_to_eval = list(self.config.metrics)

            # Only include context recall if ground truth available
            if self.config.include_context_recall and sample.ground_truth:
                if EvaluationMetrics.CONTEXT_RECALL not in metrics_to_eval:
                    metrics_to_eval.append(EvaluationMetrics.CONTEXT_RECALL)

            metric_results = await self.metrics.evaluate_all(
                question=sample.question,
                answer=answer,
                contexts=contexts,
                ground_truth=sample.ground_truth,
                metrics=metrics_to_eval,
            )

            # Calculate aggregate score
            aggregate_score = self.metrics.get_aggregate_score(metric_results)

            elapsed = (datetime.utcnow() - start_time).total_seconds() * 1000

            return EvaluationResult(
                sample_id=sample.sample_id,
                question=sample.question,
                metrics=metric_results,
                aggregate_score=aggregate_score,
                execution_time_ms=elapsed,
            )

        except Exception as e:
            elapsed = (datetime.utcnow() - start_time).total_seconds() * 1000
            logger.error(f"Sample evaluation failed: {e}")
            return EvaluationResult(
                sample_id=sample.sample_id,
                question=sample.question,
                metrics={},
                aggregate_score=0.0,
                execution_time_ms=elapsed,
                error=str(e),
            )

    async def evaluate_batch(
        self,
        samples: List[EvaluationSample],
        generate_answers: bool = True,
    ) -> List[EvaluationResult]:
        """
        Evaluate a batch of samples.

        Args:
            samples: List of samples
            generate_answers: Whether to generate answers

        Returns:
            List of EvaluationResults
        """
        results = []

        # Process in batches with concurrency limit
        semaphore = asyncio.Semaphore(self.config.max_concurrent)

        async def eval_with_semaphore(sample):
            async with semaphore:
                return await self.evaluate_sample(sample, generate_answers)

        tasks = [eval_with_semaphore(sample) for sample in samples]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Handle any exceptions
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                processed_results.append(EvaluationResult(
                    sample_id=samples[i].sample_id,
                    question=samples[i].question,
                    metrics={},
                    aggregate_score=0.0,
                    execution_time_ms=0,
                    error=str(result),
                ))
            else:
                processed_results.append(result)

        return processed_results

    async def evaluate_dataset(
        self,
        dataset: EvaluationDataset,
        generate_answers: bool = True,
    ) -> BatchEvaluationResult:
        """
        Evaluate an entire dataset.

        Args:
            dataset: Evaluation dataset
            generate_answers: Whether to generate answers

        Returns:
            BatchEvaluationResult
        """
        logger.info(f"Evaluating dataset: {dataset.name} ({len(dataset)} samples)")
        start_time = datetime.utcnow()

        # Evaluate all samples
        results = await self.evaluate_batch(
            list(dataset.samples),
            generate_answers=generate_answers,
        )

        # Calculate aggregate metrics
        aggregate_metrics: Dict[str, List[float]] = {}

        for result in results:
            for metric_name, metric_result in result.metrics.items():
                if metric_name not in aggregate_metrics:
                    aggregate_metrics[metric_name] = []
                aggregate_metrics[metric_name].append(metric_result.score)

        # Calculate means
        final_aggregates = {}
        for metric_name, scores in aggregate_metrics.items():
            if scores:
                final_aggregates[metric_name] = sum(scores) / len(scores)

        # Count successes/failures
        failed = sum(1 for r in results if r.error is not None)

        elapsed = (datetime.utcnow() - start_time).total_seconds()

        batch_result = BatchEvaluationResult(
            dataset_name=dataset.name,
            total_samples=len(dataset),
            evaluated_samples=len(results) - failed,
            failed_samples=failed,
            results=results,
            aggregate_metrics=final_aggregates,
            execution_time_seconds=elapsed,
        )

        logger.info(
            f"Dataset evaluation complete",
            evaluated=batch_result.evaluated_samples,
            failed=failed,
            time_seconds=elapsed,
        )

        return batch_result

    async def compare_systems(
        self,
        systems: Dict[str, Any],
        dataset: EvaluationDataset,
    ) -> Dict[str, BatchEvaluationResult]:
        """
        Compare multiple RAG systems on the same dataset.

        Args:
            systems: Dictionary of system_name -> rag_system
            dataset: Evaluation dataset

        Returns:
            Dictionary of system_name -> BatchEvaluationResult
        """
        results = {}

        for name, system in systems.items():
            logger.info(f"Evaluating system: {name}")

            # Temporarily set the RAG system
            original_system = self.rag_system
            self.rag_system = system

            try:
                result = await self.evaluate_dataset(dataset)
                results[name] = result
            finally:
                self.rag_system = original_system

        return results

    def print_summary(self, result: BatchEvaluationResult) -> str:
        """
        Generate human-readable summary of evaluation results.

        Args:
            result: Batch evaluation result

        Returns:
            Formatted summary string
        """
        lines = [
            f"\n{'='*60}",
            f"EVALUATION SUMMARY: {result.dataset_name}",
            f"{'='*60}",
            f"",
            f"Samples: {result.evaluated_samples}/{result.total_samples} evaluated",
            f"Failed: {result.failed_samples}",
            f"Time: {result.execution_time_seconds:.2f} seconds",
            f"",
            f"METRIC SCORES:",
            f"-" * 40,
        ]

        for metric_name, score in result.aggregate_metrics.items():
            bar_length = int(score * 20)
            bar = "█" * bar_length + "░" * (20 - bar_length)
            lines.append(f"  {metric_name:25s} [{bar}] {score:.3f}")

        # Overall score
        if result.aggregate_metrics:
            overall = sum(result.aggregate_metrics.values()) / len(result.aggregate_metrics)
            lines.append(f"")
            lines.append(f"  {'OVERALL':25s} {overall:.3f}")

        lines.append(f"{'='*60}\n")

        return "\n".join(lines)


class IncrementalEvaluator:
    """
    Supports incremental evaluation with result caching.

    Useful for large datasets where full re-evaluation is expensive.
    """

    def __init__(
        self,
        evaluator: RAGEvaluator,
        cache_path: Optional[str] = None,
    ):
        """
        Initialize incremental evaluator.

        Args:
            evaluator: Base evaluator
            cache_path: Path to cache results
        """
        self.evaluator = evaluator
        self.cache_path = cache_path
        self.cache: Dict[str, EvaluationResult] = {}

        if cache_path:
            self._load_cache()

    def _load_cache(self) -> None:
        """Load cached results."""
        import json
        from pathlib import Path

        if Path(self.cache_path).exists():
            with open(self.cache_path, 'r') as f:
                data = json.load(f)
                for sample_id, result_dict in data.items():
                    # Reconstruct MetricResults
                    metrics = {}
                    for name, metric_data in result_dict.get("metrics", {}).items():
                        metrics[name] = MetricResult(
                            name=metric_data["name"],
                            score=metric_data["score"],
                            reasoning=metric_data.get("reasoning", ""),
                            details=metric_data.get("details", {}),
                        )
                    self.cache[sample_id] = EvaluationResult(
                        sample_id=result_dict["sample_id"],
                        question=result_dict["question"],
                        metrics=metrics,
                        aggregate_score=result_dict["aggregate_score"],
                        execution_time_ms=result_dict["execution_time_ms"],
                        error=result_dict.get("error"),
                    )
            logger.info(f"Loaded {len(self.cache)} cached results")

    def _save_cache(self) -> None:
        """Save cache to disk."""
        import json

        if self.cache_path:
            with open(self.cache_path, 'w') as f:
                json.dump(
                    {k: v.to_dict() for k, v in self.cache.items()},
                    f,
                    indent=2,
                )

    async def evaluate_sample(
        self,
        sample: EvaluationSample,
        force: bool = False,
    ) -> EvaluationResult:
        """
        Evaluate sample with caching.

        Args:
            sample: Sample to evaluate
            force: Force re-evaluation even if cached

        Returns:
            EvaluationResult
        """
        if not force and sample.sample_id in self.cache:
            logger.debug(f"Using cached result for {sample.sample_id}")
            return self.cache[sample.sample_id]

        result = await self.evaluator.evaluate_sample(sample)
        self.cache[sample.sample_id] = result
        self._save_cache()

        return result

    async def evaluate_dataset(
        self,
        dataset: EvaluationDataset,
        force: bool = False,
    ) -> BatchEvaluationResult:
        """
        Evaluate dataset with caching.

        Args:
            dataset: Dataset to evaluate
            force: Force re-evaluation

        Returns:
            BatchEvaluationResult
        """
        results = []

        for sample in dataset:
            result = await self.evaluate_sample(sample, force=force)
            results.append(result)

        # Build batch result
        aggregate_metrics: Dict[str, List[float]] = {}
        for result in results:
            for metric_name, metric_result in result.metrics.items():
                if metric_name not in aggregate_metrics:
                    aggregate_metrics[metric_name] = []
                aggregate_metrics[metric_name].append(metric_result.score)

        final_aggregates = {
            k: sum(v) / len(v) for k, v in aggregate_metrics.items() if v
        }

        failed = sum(1 for r in results if r.error is not None)

        return BatchEvaluationResult(
            dataset_name=dataset.name,
            total_samples=len(dataset),
            evaluated_samples=len(results) - failed,
            failed_samples=failed,
            results=results,
            aggregate_metrics=final_aggregates,
            execution_time_seconds=0,  # Not tracked for incremental
        )

    def clear_cache(self) -> None:
        """Clear all cached results."""
        self.cache = {}
        if self.cache_path:
            import os
            if os.path.exists(self.cache_path):
                os.remove(self.cache_path)
