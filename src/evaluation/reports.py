"""
Evaluation report generation.
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
import json

from config.logging_config import get_logger
from src.evaluation.evaluator import BatchEvaluationResult, EvaluationResult

logger = get_logger(__name__)


class ReportFormat(str, Enum):
    """Available report formats."""

    JSON = "json"
    MARKDOWN = "markdown"
    HTML = "html"
    TEXT = "text"


@dataclass
class EvaluationReport:
    """
    Structured evaluation report.

    Contains:
    - Summary statistics
    - Per-metric breakdown
    - Sample-level results
    - Recommendations
    """

    title: str
    timestamp: datetime
    summary: Dict[str, Any]
    metric_breakdown: Dict[str, Dict[str, Any]]
    sample_results: List[Dict[str, Any]]
    recommendations: List[str]
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "timestamp": self.timestamp.isoformat(),
            "summary": self.summary,
            "metric_breakdown": self.metric_breakdown,
            "sample_results": self.sample_results,
            "recommendations": self.recommendations,
            "metadata": self.metadata,
        }


class ReportGenerator:
    """
    Generates evaluation reports in various formats.

    Usage:
        generator = ReportGenerator()
        report = generator.generate(batch_result)
        generator.save(report, "report.md", ReportFormat.MARKDOWN)
    """

    # Metric thresholds for recommendations
    THRESHOLDS = {
        "faithfulness": {"good": 0.8, "acceptable": 0.6},
        "answer_relevance": {"good": 0.8, "acceptable": 0.6},
        "context_relevance": {"good": 0.7, "acceptable": 0.5},
        "context_precision": {"good": 0.7, "acceptable": 0.5},
        "context_recall": {"good": 0.8, "acceptable": 0.6},
    }

    def __init__(self):
        logger.info("Initialized ReportGenerator")

    def generate(
        self,
        result: BatchEvaluationResult,
        title: Optional[str] = None,
    ) -> EvaluationReport:
        """
        Generate evaluation report from batch results.

        Args:
            result: Batch evaluation result
            title: Optional report title

        Returns:
            EvaluationReport
        """
        # Summary statistics
        summary = {
            "dataset_name": result.dataset_name,
            "total_samples": result.total_samples,
            "evaluated_samples": result.evaluated_samples,
            "failed_samples": result.failed_samples,
            "success_rate": result.evaluated_samples / max(result.total_samples, 1),
            "execution_time_seconds": result.execution_time_seconds,
            "overall_score": self._calculate_overall_score(result.aggregate_metrics),
        }

        # Per-metric breakdown
        metric_breakdown = self._generate_metric_breakdown(result)

        # Sample results (top/bottom performers)
        sample_results = self._generate_sample_analysis(result.results)

        # Recommendations
        recommendations = self._generate_recommendations(result.aggregate_metrics)

        return EvaluationReport(
            title=title or f"RAG Evaluation Report - {result.dataset_name}",
            timestamp=result.timestamp,
            summary=summary,
            metric_breakdown=metric_breakdown,
            sample_results=sample_results,
            recommendations=recommendations,
            metadata={
                "generator_version": "1.0",
                "metrics_evaluated": list(result.aggregate_metrics.keys()),
            },
        )

    def _calculate_overall_score(self, metrics: Dict[str, float]) -> float:
        """Calculate weighted overall score."""
        if not metrics:
            return 0.0

        # Weight faithfulness and answer relevance higher
        weights = {
            "faithfulness": 1.5,
            "answer_relevance": 1.5,
            "context_relevance": 1.0,
            "context_precision": 1.0,
            "context_recall": 1.0,
        }

        total_weight = 0
        weighted_sum = 0

        for metric, score in metrics.items():
            weight = weights.get(metric, 1.0)
            weighted_sum += score * weight
            total_weight += weight

        return weighted_sum / total_weight if total_weight > 0 else 0.0

    def _generate_metric_breakdown(
        self,
        result: BatchEvaluationResult,
    ) -> Dict[str, Dict[str, Any]]:
        """Generate per-metric analysis."""
        breakdown = {}

        metric_summary = result.get_metric_summary()

        for metric_name, stats in metric_summary.items():
            thresholds = self.THRESHOLDS.get(metric_name, {"good": 0.8, "acceptable": 0.6})

            score = stats["mean"]
            if score >= thresholds["good"]:
                status = "good"
                status_emoji = "✅"
            elif score >= thresholds["acceptable"]:
                status = "acceptable"
                status_emoji = "⚠️"
            else:
                status = "needs_improvement"
                status_emoji = "❌"

            breakdown[metric_name] = {
                "mean": stats["mean"],
                "min": stats["min"],
                "max": stats["max"],
                "count": stats["count"],
                "status": status,
                "status_emoji": status_emoji,
                "threshold_good": thresholds["good"],
                "threshold_acceptable": thresholds["acceptable"],
            }

        return breakdown

    def _generate_sample_analysis(
        self,
        results: List[EvaluationResult],
    ) -> List[Dict[str, Any]]:
        """Analyze individual samples for insights."""
        # Sort by aggregate score
        sorted_results = sorted(
            [r for r in results if r.error is None],
            key=lambda x: x.aggregate_score,
        )

        analysis = []

        # Bottom 5 performers (need attention)
        for result in sorted_results[:5]:
            analysis.append({
                "sample_id": result.sample_id,
                "question": result.question[:100],
                "aggregate_score": result.aggregate_score,
                "category": "needs_attention",
                "lowest_metric": min(
                    result.metrics.items(),
                    key=lambda x: x[1].score,
                )[0] if result.metrics else None,
            })

        # Top 5 performers
        for result in sorted_results[-5:]:
            analysis.append({
                "sample_id": result.sample_id,
                "question": result.question[:100],
                "aggregate_score": result.aggregate_score,
                "category": "top_performer",
            })

        return analysis

    def _generate_recommendations(
        self,
        metrics: Dict[str, float],
    ) -> List[str]:
        """Generate actionable recommendations."""
        recommendations = []

        for metric_name, score in metrics.items():
            thresholds = self.THRESHOLDS.get(metric_name, {"good": 0.8, "acceptable": 0.6})

            if score < thresholds["acceptable"]:
                if metric_name == "faithfulness":
                    recommendations.append(
                        "⚠️ FAITHFULNESS: Answers may contain hallucinations. "
                        "Consider adding stricter grounding constraints or "
                        "improving retrieval quality."
                    )
                elif metric_name == "answer_relevance":
                    recommendations.append(
                        "⚠️ ANSWER RELEVANCE: Answers may not address the questions directly. "
                        "Review prompt engineering to improve answer focus."
                    )
                elif metric_name == "context_relevance":
                    recommendations.append(
                        "⚠️ CONTEXT RELEVANCE: Retrieved contexts may not be relevant. "
                        "Consider improving embedding model or retrieval strategy."
                    )
                elif metric_name == "context_precision":
                    recommendations.append(
                        "⚠️ CONTEXT PRECISION: Relevant contexts not ranked highly. "
                        "Consider adding a reranker or improving similarity scoring."
                    )
                elif metric_name == "context_recall":
                    recommendations.append(
                        "⚠️ CONTEXT RECALL: Missing relevant information. "
                        "Consider increasing retrieval k or improving document coverage."
                    )

        # Overall recommendations
        overall = self._calculate_overall_score(metrics)
        if overall >= 0.8:
            recommendations.insert(0, "✅ System performing well overall!")
        elif overall >= 0.6:
            recommendations.insert(0, "⚠️ System performance is acceptable but has room for improvement.")
        else:
            recommendations.insert(0, "❌ System needs significant improvement. Review recommendations below.")

        return recommendations

    def to_markdown(self, report: EvaluationReport) -> str:
        """Convert report to Markdown format."""
        lines = [
            f"# {report.title}",
            f"",
            f"**Generated:** {report.timestamp.strftime('%Y-%m-%d %H:%M:%S UTC')}",
            f"",
            f"---",
            f"",
            f"## Summary",
            f"",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Dataset | {report.summary['dataset_name']} |",
            f"| Total Samples | {report.summary['total_samples']} |",
            f"| Evaluated | {report.summary['evaluated_samples']} |",
            f"| Failed | {report.summary['failed_samples']} |",
            f"| Success Rate | {report.summary['success_rate']:.1%} |",
            f"| Overall Score | **{report.summary['overall_score']:.3f}** |",
            f"| Execution Time | {report.summary['execution_time_seconds']:.2f}s |",
            f"",
            f"---",
            f"",
            f"## Metric Breakdown",
            f"",
        ]

        for metric_name, stats in report.metric_breakdown.items():
            status = stats['status_emoji']
            lines.extend([
                f"### {status} {metric_name.replace('_', ' ').title()}",
                f"",
                f"- **Mean:** {stats['mean']:.3f}",
                f"- **Range:** {stats['min']:.3f} - {stats['max']:.3f}",
                f"- **Status:** {stats['status']}",
                f"",
            ])

        lines.extend([
            f"---",
            f"",
            f"## Recommendations",
            f"",
        ])

        for rec in report.recommendations:
            lines.append(f"- {rec}")

        lines.extend([
            f"",
            f"---",
            f"",
            f"## Sample Analysis",
            f"",
            f"### Needs Attention",
            f"",
        ])

        needs_attention = [s for s in report.sample_results if s.get("category") == "needs_attention"]
        if needs_attention:
            lines.append("| Sample | Question | Score | Lowest Metric |")
            lines.append("|--------|----------|-------|---------------|")
            for sample in needs_attention:
                lines.append(
                    f"| {sample['sample_id']} | {sample['question'][:50]}... | "
                    f"{sample['aggregate_score']:.3f} | {sample.get('lowest_metric', 'N/A')} |"
                )
        else:
            lines.append("*No samples flagged for attention.*")

        lines.extend([
            f"",
            f"### Top Performers",
            f"",
        ])

        top_performers = [s for s in report.sample_results if s.get("category") == "top_performer"]
        if top_performers:
            lines.append("| Sample | Question | Score |")
            lines.append("|--------|----------|-------|")
            for sample in top_performers:
                lines.append(
                    f"| {sample['sample_id']} | {sample['question'][:50]}... | "
                    f"{sample['aggregate_score']:.3f} |"
                )

        return "\n".join(lines)

    def to_html(self, report: EvaluationReport) -> str:
        """Convert report to HTML format."""
        # Simple HTML generation
        md_content = self.to_markdown(report)

        html = f"""<!DOCTYPE html>
<html>
<head>
    <title>{report.title}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; }}
        h1 {{ color: #333; }}
        h2 {{ color: #666; border-bottom: 1px solid #ddd; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #f4f4f4; }}
        .good {{ color: green; }}
        .acceptable {{ color: orange; }}
        .needs_improvement {{ color: red; }}
        pre {{ background: #f4f4f4; padding: 10px; overflow-x: auto; }}
    </style>
</head>
<body>
    <pre>{md_content}</pre>
</body>
</html>"""

        return html

    def to_json(self, report: EvaluationReport) -> str:
        """Convert report to JSON format."""
        return json.dumps(report.to_dict(), indent=2)

    def to_text(self, report: EvaluationReport) -> str:
        """Convert report to plain text format."""
        lines = [
            "=" * 60,
            report.title.center(60),
            "=" * 60,
            "",
            f"Generated: {report.timestamp.strftime('%Y-%m-%d %H:%M:%S UTC')}",
            "",
            "SUMMARY",
            "-" * 40,
            f"  Dataset:         {report.summary['dataset_name']}",
            f"  Total Samples:   {report.summary['total_samples']}",
            f"  Evaluated:       {report.summary['evaluated_samples']}",
            f"  Failed:          {report.summary['failed_samples']}",
            f"  Success Rate:    {report.summary['success_rate']:.1%}",
            f"  Overall Score:   {report.summary['overall_score']:.3f}",
            "",
            "METRICS",
            "-" * 40,
        ]

        for metric_name, stats in report.metric_breakdown.items():
            bar_len = int(stats['mean'] * 20)
            bar = "█" * bar_len + "░" * (20 - bar_len)
            lines.append(f"  {metric_name:25s} [{bar}] {stats['mean']:.3f}")

        lines.extend([
            "",
            "RECOMMENDATIONS",
            "-" * 40,
        ])

        for rec in report.recommendations:
            lines.append(f"  • {rec}")

        lines.append("")
        lines.append("=" * 60)

        return "\n".join(lines)

    def save(
        self,
        report: EvaluationReport,
        path: str,
        format: ReportFormat = ReportFormat.MARKDOWN,
    ) -> None:
        """
        Save report to file.

        Args:
            report: Report to save
            path: Output path
            format: Output format
        """
        if format == ReportFormat.JSON:
            content = self.to_json(report)
        elif format == ReportFormat.MARKDOWN:
            content = self.to_markdown(report)
        elif format == ReportFormat.HTML:
            content = self.to_html(report)
        else:
            content = self.to_text(report)

        Path(path).write_text(content)
        logger.info(f"Saved report to {path}")

    def compare_reports(
        self,
        reports: List[EvaluationReport],
    ) -> str:
        """
        Generate comparison of multiple evaluation reports.

        Args:
            reports: List of reports to compare

        Returns:
            Comparison markdown
        """
        lines = [
            "# Evaluation Comparison Report",
            "",
            "## Overall Scores",
            "",
            "| System | Overall Score | Faithfulness | Answer Relevance | Context Relevance |",
            "|--------|---------------|--------------|------------------|-------------------|",
        ]

        for report in reports:
            metrics = report.metric_breakdown
            lines.append(
                f"| {report.summary['dataset_name']} | "
                f"{report.summary['overall_score']:.3f} | "
                f"{metrics.get('faithfulness', {}).get('mean', 0):.3f} | "
                f"{metrics.get('answer_relevance', {}).get('mean', 0):.3f} | "
                f"{metrics.get('context_relevance', {}).get('mean', 0):.3f} |"
            )

        return "\n".join(lines)
