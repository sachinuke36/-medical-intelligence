"""
Evaluation module for RAG system quality assessment.

Implements RAGAS-inspired metrics for evaluating:
- Retrieval quality (context relevance, precision, recall)
- Generation quality (faithfulness, answer relevance)
- End-to-end performance (correctness, completeness)
"""

from src.evaluation.metrics import (
    RAGMetrics,
    MetricResult,
    EvaluationMetrics,
    FaithfulnessMetric,
    AnswerRelevanceMetric,
    ContextRelevanceMetric,
    ContextPrecisionMetric,
    ContextRecallMetric,
)
from src.evaluation.dataset import (
    EvaluationDataset,
    EvaluationSample,
    DatasetGenerator,
    DatasetConfig,
)
from src.evaluation.evaluator import (
    RAGEvaluator,
    EvaluatorConfig,
    EvaluationResult,
    BatchEvaluationResult,
)
from src.evaluation.reports import (
    EvaluationReport,
    ReportGenerator,
    ReportFormat,
)

__all__ = [
    # Metrics
    "RAGMetrics",
    "MetricResult",
    "EvaluationMetrics",
    "FaithfulnessMetric",
    "AnswerRelevanceMetric",
    "ContextRelevanceMetric",
    "ContextPrecisionMetric",
    "ContextRecallMetric",
    # Dataset
    "EvaluationDataset",
    "EvaluationSample",
    "DatasetGenerator",
    "DatasetConfig",
    # Evaluator
    "RAGEvaluator",
    "EvaluatorConfig",
    "EvaluationResult",
    "BatchEvaluationResult",
    # Reports
    "EvaluationReport",
    "ReportGenerator",
    "ReportFormat",
]
