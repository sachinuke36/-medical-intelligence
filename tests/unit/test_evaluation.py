"""
Tests for evaluation module.
"""

import pytest
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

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


# MetricResult Tests
class TestMetricResult:
    """Tests for MetricResult."""

    def test_create_result(self):
        """Test creating metric result."""
        result = MetricResult(
            name="faithfulness",
            score=0.85,
            reasoning="5/6 claims supported",
        )

        assert result.name == "faithfulness"
        assert result.score == 0.85

    def test_to_dict(self):
        """Test serialization."""
        result = MetricResult(
            name="test",
            score=0.9,
            details={"key": "value"},
        )

        data = result.to_dict()

        assert data["name"] == "test"
        assert data["score"] == 0.9
        assert data["details"]["key"] == "value"


# FaithfulnessMetric Tests
class TestFaithfulnessMetric:
    """Tests for FaithfulnessMetric."""

    @pytest.fixture
    def metric(self):
        return FaithfulnessMetric()

    @pytest.mark.asyncio
    async def test_faithful_answer(self, metric):
        """Test evaluating faithful answer."""
        result = await metric.evaluate(
            question="What is metformin?",
            answer="Metformin is a medication used to treat type 2 diabetes.",
            contexts=["Metformin is a biguanide medication used for treating type 2 diabetes mellitus."],
        )

        assert result.score > 0.5

    @pytest.mark.asyncio
    async def test_unfaithful_answer(self, metric):
        """Test evaluating unfaithful answer."""
        result = await metric.evaluate(
            question="What is aspirin?",
            answer="Aspirin is a miracle cure that fixes everything instantly.",
            contexts=["Aspirin is an NSAID used for pain relief and fever reduction."],
        )

        # Should have lower score due to unsupported claims
        assert result.score < 1.0

    @pytest.mark.asyncio
    async def test_empty_context(self, metric):
        """Test with empty context."""
        result = await metric.evaluate(
            question="What is test?",
            answer="Test answer",
            contexts=[],
        )

        assert result.score == 0.0

    @pytest.mark.asyncio
    async def test_empty_answer(self, metric):
        """Test with empty answer."""
        result = await metric.evaluate(
            question="What is test?",
            answer="",
            contexts=["Some context"],
        )

        assert result.score == 0.0


# AnswerRelevanceMetric Tests
class TestAnswerRelevanceMetric:
    """Tests for AnswerRelevanceMetric."""

    @pytest.fixture
    def metric(self):
        return AnswerRelevanceMetric()

    @pytest.mark.asyncio
    async def test_relevant_answer(self, metric):
        """Test evaluating relevant answer."""
        result = await metric.evaluate(
            question="What is metformin used for?",
            answer="Metformin is used for treating type 2 diabetes and helps control blood sugar levels.",
            contexts=[],
        )

        assert result.score > 0.5

    @pytest.mark.asyncio
    async def test_irrelevant_answer(self, metric):
        """Test evaluating irrelevant answer."""
        result = await metric.evaluate(
            question="What is metformin used for?",
            answer="The weather is nice today.",
            contexts=[],
        )

        assert result.score < 0.5

    @pytest.mark.asyncio
    async def test_question_type_detection(self, metric):
        """Test question type detection."""
        assert metric._get_question_type("What is aspirin?") == "definition"
        assert metric._get_question_type("How does it work?") == "explanation"
        assert metric._get_question_type("Can I take this?") == "yes_no"
        assert metric._get_question_type("What dose should I take?") == "quantity"


# ContextRelevanceMetric Tests
class TestContextRelevanceMetric:
    """Tests for ContextRelevanceMetric."""

    @pytest.fixture
    def metric(self):
        return ContextRelevanceMetric()

    @pytest.mark.asyncio
    async def test_relevant_context(self, metric):
        """Test evaluating relevant context."""
        result = await metric.evaluate(
            question="What are the side effects of aspirin?",
            answer="",
            contexts=[
                "Aspirin can cause stomach upset and bleeding. Common side effects include nausea.",
                "Aspirin is an NSAID that may cause gastrointestinal side effects.",
            ],
        )

        assert result.score > 0.3

    @pytest.mark.asyncio
    async def test_irrelevant_context(self, metric):
        """Test evaluating irrelevant context."""
        result = await metric.evaluate(
            question="What are the side effects of aspirin?",
            answer="",
            contexts=[
                "The weather forecast shows sunny skies tomorrow.",
                "Cars are vehicles used for transportation.",
            ],
        )

        assert result.score < 0.3


# ContextPrecisionMetric Tests
class TestContextPrecisionMetric:
    """Tests for ContextPrecisionMetric."""

    @pytest.fixture
    def metric(self):
        return ContextPrecisionMetric()

    @pytest.mark.asyncio
    async def test_good_ranking(self, metric):
        """Test well-ranked contexts."""
        result = await metric.evaluate(
            question="What is metformin?",
            answer="",
            contexts=[
                "Metformin is a diabetes medication.",  # Relevant - should be first
                "Other unrelated information.",
            ],
        )

        assert result.score > 0.5

    @pytest.mark.asyncio
    async def test_poor_ranking(self, metric):
        """Test poorly-ranked contexts."""
        result = await metric.evaluate(
            question="What is metformin?",
            answer="",
            contexts=[
                "Weather information unrelated to metformin.",  # Irrelevant first
                "Metformin is a diabetes medication.",  # Relevant but ranked lower
            ],
        )

        # Score should be lower due to poor ranking
        assert result.score <= 0.75


# ContextRecallMetric Tests
class TestContextRecallMetric:
    """Tests for ContextRecallMetric."""

    @pytest.fixture
    def metric(self):
        return ContextRecallMetric()

    @pytest.mark.asyncio
    async def test_good_recall(self, metric):
        """Test good recall."""
        result = await metric.evaluate(
            question="What is metformin?",
            answer="",
            contexts=["Metformin is a biguanide medication for diabetes."],
            ground_truth="Metformin is a biguanide medication used to treat type 2 diabetes.",
        )

        assert result.score > 0.5

    @pytest.mark.asyncio
    async def test_missing_ground_truth(self, metric):
        """Test without ground truth."""
        result = await metric.evaluate(
            question="What is test?",
            answer="",
            contexts=["Some context"],
            ground_truth=None,
        )

        assert result.score == 0.0


# RAGMetrics Tests
class TestRAGMetrics:
    """Tests for RAGMetrics."""

    @pytest.fixture
    def metrics(self):
        return RAGMetrics()

    @pytest.mark.asyncio
    async def test_evaluate_single_metric(self, metrics):
        """Test evaluating single metric."""
        result = await metrics.evaluate(
            metric=EvaluationMetrics.FAITHFULNESS,
            question="What is aspirin?",
            answer="Aspirin is an NSAID used for pain relief.",
            contexts=["Aspirin is a nonsteroidal anti-inflammatory drug."],
        )

        assert result.name == "faithfulness"
        assert 0.0 <= result.score <= 1.0

    @pytest.mark.asyncio
    async def test_evaluate_all_metrics(self, metrics):
        """Test evaluating all metrics."""
        results = await metrics.evaluate_all(
            question="What is metformin?",
            answer="Metformin is a diabetes medication.",
            contexts=["Metformin is used to treat type 2 diabetes."],
        )

        assert "faithfulness" in results
        assert "answer_relevance" in results
        assert "context_relevance" in results

    def test_aggregate_score(self, metrics):
        """Test aggregate score calculation."""
        results = {
            "faithfulness": MetricResult(name="faithfulness", score=0.8),
            "answer_relevance": MetricResult(name="answer_relevance", score=0.9),
        }

        aggregate = metrics.get_aggregate_score(results)

        assert aggregate == 0.85


# EvaluationSample Tests
class TestEvaluationSample:
    """Tests for EvaluationSample."""

    def test_create_sample(self):
        """Test creating sample."""
        sample = EvaluationSample(
            question="What is aspirin?",
            ground_truth="Aspirin is an NSAID.",
        )

        assert sample.question == "What is aspirin?"
        assert sample.sample_id  # Should be auto-generated

    def test_to_dict(self):
        """Test serialization."""
        sample = EvaluationSample(
            question="Test?",
            ground_truth="Answer",
            metadata={"category": "drug_info"},
        )

        data = sample.to_dict()

        assert data["question"] == "Test?"
        assert data["metadata"]["category"] == "drug_info"

    def test_from_dict(self):
        """Test deserialization."""
        data = {
            "sample_id": "test-123",
            "question": "What is test?",
            "ground_truth": "Test answer",
            "contexts": ["Context 1"],
        }

        sample = EvaluationSample.from_dict(data)

        assert sample.sample_id == "test-123"
        assert sample.question == "What is test?"


# EvaluationDataset Tests
class TestEvaluationDataset:
    """Tests for EvaluationDataset."""

    @pytest.fixture
    def dataset(self):
        samples = [
            EvaluationSample(question="Q1?", ground_truth="A1"),
            EvaluationSample(question="Q2?", ground_truth="A2"),
            EvaluationSample(question="Q3?", ground_truth="A3"),
        ]
        return EvaluationDataset(samples=samples, name="test_dataset")

    def test_create_dataset(self, dataset):
        """Test creating dataset."""
        assert len(dataset) == 3
        assert dataset.name == "test_dataset"

    def test_add_sample(self, dataset):
        """Test adding sample."""
        dataset.add_sample(EvaluationSample(question="Q4?"))
        assert len(dataset) == 4

    def test_iterate(self, dataset):
        """Test iterating over dataset."""
        questions = [s.question for s in dataset]
        assert questions == ["Q1?", "Q2?", "Q3?"]

    def test_filter_by_metadata(self, dataset):
        """Test filtering by metadata."""
        dataset.samples[0].metadata["category"] = "drug"
        dataset.samples[1].metadata["category"] = "safety"
        dataset.samples[2].metadata["category"] = "drug"

        filtered = dataset.filter_by_metadata("category", "drug")

        assert len(filtered) == 2

    def test_to_dict_from_dict(self, dataset):
        """Test serialization round-trip."""
        data = dataset.to_dict()
        restored = EvaluationDataset.from_dict(data)

        assert len(restored) == len(dataset)
        assert restored.name == dataset.name


# DatasetGenerator Tests
class TestDatasetGenerator:
    """Tests for DatasetGenerator."""

    @pytest.fixture
    def generator(self):
        return DatasetGenerator()

    def test_generate_dataset(self, generator):
        """Test generating dataset."""
        config = DatasetConfig(num_samples=20)
        generator = DatasetGenerator(config=config)

        dataset = generator.generate()

        assert len(dataset) == 20
        assert dataset.name == "medical_rag_eval"

    def test_dataset_categories(self, generator):
        """Test dataset has various categories."""
        config = DatasetConfig(num_samples=40)
        generator = DatasetGenerator(config=config)

        dataset = generator.generate()

        categories = set(s.metadata.get("category") for s in dataset)

        assert "drug_info" in categories or "interaction" in categories


# RAGEvaluator Tests
class TestRAGEvaluator:
    """Tests for RAGEvaluator."""

    @pytest.fixture
    def evaluator(self):
        return RAGEvaluator()

    @pytest.mark.asyncio
    async def test_evaluate_sample(self, evaluator):
        """Test evaluating single sample."""
        sample = EvaluationSample(
            question="What is aspirin?",
            generated_answer="Aspirin is an NSAID for pain relief.",
            contexts=["Aspirin is a nonsteroidal anti-inflammatory drug."],
        )

        result = await evaluator.evaluate_sample(sample, generate_answer=False)

        assert result.sample_id == sample.sample_id
        assert 0.0 <= result.aggregate_score <= 1.0

    @pytest.mark.asyncio
    async def test_evaluate_sample_no_answer(self, evaluator):
        """Test evaluating sample without answer."""
        sample = EvaluationSample(question="What is test?")

        result = await evaluator.evaluate_sample(sample, generate_answer=False)

        assert result.error is not None

    @pytest.mark.asyncio
    async def test_evaluate_batch(self, evaluator):
        """Test evaluating batch of samples."""
        samples = [
            EvaluationSample(
                question="Q1?",
                generated_answer="A1",
                contexts=["Context 1"],
            ),
            EvaluationSample(
                question="Q2?",
                generated_answer="A2",
                contexts=["Context 2"],
            ),
        ]

        results = await evaluator.evaluate_batch(samples, generate_answers=False)

        assert len(results) == 2

    @pytest.mark.asyncio
    async def test_evaluate_dataset(self, evaluator):
        """Test evaluating dataset."""
        dataset = EvaluationDataset(
            samples=[
                EvaluationSample(
                    question="What is metformin?",
                    generated_answer="Metformin is a diabetes drug.",
                    contexts=["Metformin treats type 2 diabetes."],
                ),
            ],
            name="test",
        )

        result = await evaluator.evaluate_dataset(dataset, generate_answers=False)

        assert result.total_samples == 1
        assert result.evaluated_samples >= 0


# ReportGenerator Tests
class TestReportGenerator:
    """Tests for ReportGenerator."""

    @pytest.fixture
    def generator(self):
        return ReportGenerator()

    @pytest.fixture
    def batch_result(self):
        return BatchEvaluationResult(
            dataset_name="test_dataset",
            total_samples=10,
            evaluated_samples=9,
            failed_samples=1,
            results=[
                EvaluationResult(
                    sample_id="1",
                    question="Q1?",
                    metrics={
                        "faithfulness": MetricResult(name="faithfulness", score=0.8),
                        "answer_relevance": MetricResult(name="answer_relevance", score=0.9),
                    },
                    aggregate_score=0.85,
                    execution_time_ms=100,
                ),
            ],
            aggregate_metrics={
                "faithfulness": 0.8,
                "answer_relevance": 0.9,
            },
            execution_time_seconds=5.0,
        )

    def test_generate_report(self, generator, batch_result):
        """Test generating report."""
        report = generator.generate(batch_result)

        assert report.title is not None
        assert report.summary["total_samples"] == 10
        assert len(report.recommendations) > 0

    def test_to_markdown(self, generator, batch_result):
        """Test markdown conversion."""
        report = generator.generate(batch_result)
        md = generator.to_markdown(report)

        assert "# " in md  # Has headers
        assert "test_dataset" in md
        assert "faithfulness" in md.lower()

    def test_to_json(self, generator, batch_result):
        """Test JSON conversion."""
        report = generator.generate(batch_result)
        json_str = generator.to_json(report)

        import json
        data = json.loads(json_str)

        assert data["summary"]["total_samples"] == 10

    def test_to_text(self, generator, batch_result):
        """Test text conversion."""
        report = generator.generate(batch_result)
        text = generator.to_text(report)

        assert "SUMMARY" in text
        assert "METRICS" in text

    def test_recommendations(self, generator):
        """Test recommendation generation."""
        low_score_result = BatchEvaluationResult(
            dataset_name="test",
            total_samples=1,
            evaluated_samples=1,
            failed_samples=0,
            results=[],
            aggregate_metrics={
                "faithfulness": 0.4,  # Below threshold
                "answer_relevance": 0.5,
            },
            execution_time_seconds=1.0,
        )

        report = generator.generate(low_score_result)

        # Should have recommendations for low scores
        assert any("FAITHFULNESS" in r for r in report.recommendations)


# Integration Tests
class TestEvaluationIntegration:
    """Integration tests for evaluation pipeline."""

    @pytest.mark.asyncio
    async def test_full_pipeline(self):
        """Test full evaluation pipeline."""
        # Generate dataset
        generator = DatasetGenerator(DatasetConfig(num_samples=5))
        dataset = generator.generate()

        # Add mock answers
        for sample in dataset:
            sample.generated_answer = f"Answer for: {sample.question}"
            sample.contexts = [f"Context for: {sample.question}"]

        # Evaluate
        evaluator = RAGEvaluator()
        result = await evaluator.evaluate_dataset(dataset, generate_answers=False)

        # Generate report
        report_gen = ReportGenerator()
        report = report_gen.generate(result)

        assert result.evaluated_samples > 0
        assert report.summary["total_samples"] == 5
