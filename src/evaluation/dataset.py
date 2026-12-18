"""
Evaluation dataset management and generation.
"""

from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import json
import csv

from config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class EvaluationSample:
    """
    Single evaluation sample.

    Attributes:
        question: User question
        ground_truth: Expected/ideal answer
        contexts: Retrieved context passages (optional for retrieval eval)
        generated_answer: Model-generated answer (optional, can be generated)
        metadata: Additional metadata
    """

    question: str
    ground_truth: Optional[str] = None
    contexts: List[str] = field(default_factory=list)
    generated_answer: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    sample_id: str = ""

    def __post_init__(self):
        if not self.sample_id:
            import uuid
            self.sample_id = str(uuid.uuid4())[:8]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "question": self.question,
            "ground_truth": self.ground_truth,
            "contexts": self.contexts,
            "generated_answer": self.generated_answer,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvaluationSample":
        return cls(
            sample_id=data.get("sample_id", ""),
            question=data["question"],
            ground_truth=data.get("ground_truth"),
            contexts=data.get("contexts", []),
            generated_answer=data.get("generated_answer"),
            metadata=data.get("metadata", {}),
        )


@dataclass
class DatasetConfig:
    """Configuration for dataset generation."""

    num_samples: int = 50
    include_drug_queries: bool = True
    include_interaction_queries: bool = True
    include_dosing_queries: bool = True
    include_mechanism_queries: bool = True
    difficulty_distribution: Dict[str, float] = field(default_factory=lambda: {
        "easy": 0.3,
        "medium": 0.5,
        "hard": 0.2,
    })


class EvaluationDataset:
    """
    Manages evaluation datasets.

    Supports loading, saving, and iterating over evaluation samples.

    Usage:
        dataset = EvaluationDataset()
        dataset.add_sample(EvaluationSample(question="What is aspirin?", ...))
        dataset.save("eval_dataset.json")

        # Load existing
        dataset = EvaluationDataset.load("eval_dataset.json")
        for sample in dataset:
            # Evaluate sample
    """

    def __init__(
        self,
        samples: Optional[List[EvaluationSample]] = None,
        name: str = "evaluation_dataset",
        description: str = "",
    ):
        """
        Initialize dataset.

        Args:
            samples: Initial samples
            name: Dataset name
            description: Dataset description
        """
        self.samples = samples or []
        self.name = name
        self.description = description
        self.created_at = datetime.utcnow()
        self.metadata: Dict[str, Any] = {}

    def add_sample(self, sample: EvaluationSample) -> None:
        """Add a sample to the dataset."""
        self.samples.append(sample)

    def add_samples(self, samples: List[EvaluationSample]) -> None:
        """Add multiple samples."""
        self.samples.extend(samples)

    def get_sample(self, sample_id: str) -> Optional[EvaluationSample]:
        """Get sample by ID."""
        for sample in self.samples:
            if sample.sample_id == sample_id:
                return sample
        return None

    def filter_by_metadata(self, key: str, value: Any) -> List[EvaluationSample]:
        """Filter samples by metadata value."""
        return [s for s in self.samples if s.metadata.get(key) == value]

    def __len__(self) -> int:
        return len(self.samples)

    def __iter__(self):
        return iter(self.samples)

    def __getitem__(self, idx: int) -> EvaluationSample:
        return self.samples[idx]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize dataset to dictionary."""
        return {
            "name": self.name,
            "description": self.description,
            "created_at": self.created_at.isoformat(),
            "metadata": self.metadata,
            "samples": [s.to_dict() for s in self.samples],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvaluationDataset":
        """Create dataset from dictionary."""
        dataset = cls(
            name=data.get("name", ""),
            description=data.get("description", ""),
        )
        dataset.created_at = datetime.fromisoformat(data.get("created_at", datetime.utcnow().isoformat()))
        dataset.metadata = data.get("metadata", {})
        dataset.samples = [EvaluationSample.from_dict(s) for s in data.get("samples", [])]
        return dataset

    def save(self, path: str) -> None:
        """Save dataset to JSON file."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Saved dataset to {path} ({len(self.samples)} samples)")

    @classmethod
    def load(cls, path: str) -> "EvaluationDataset":
        """Load dataset from JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)
        dataset = cls.from_dict(data)
        logger.info(f"Loaded dataset from {path} ({len(dataset.samples)} samples)")
        return dataset

    def save_csv(self, path: str) -> None:
        """Save dataset to CSV file."""
        with open(path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'sample_id', 'question', 'ground_truth', 'contexts', 'generated_answer'
            ])
            writer.writeheader()
            for sample in self.samples:
                writer.writerow({
                    'sample_id': sample.sample_id,
                    'question': sample.question,
                    'ground_truth': sample.ground_truth or '',
                    'contexts': '|||'.join(sample.contexts),
                    'generated_answer': sample.generated_answer or '',
                })
        logger.info(f"Saved dataset to CSV: {path}")

    @classmethod
    def load_csv(cls, path: str) -> "EvaluationDataset":
        """Load dataset from CSV file."""
        samples = []
        with open(path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                contexts = row.get('contexts', '').split('|||') if row.get('contexts') else []
                samples.append(EvaluationSample(
                    sample_id=row.get('sample_id', ''),
                    question=row['question'],
                    ground_truth=row.get('ground_truth') or None,
                    contexts=contexts,
                    generated_answer=row.get('generated_answer') or None,
                ))
        return cls(samples=samples, name=Path(path).stem)

    def split(self, train_ratio: float = 0.8) -> Tuple["EvaluationDataset", "EvaluationDataset"]:
        """Split dataset into train and test sets."""
        import random
        samples = self.samples.copy()
        random.shuffle(samples)

        split_idx = int(len(samples) * train_ratio)
        train_samples = samples[:split_idx]
        test_samples = samples[split_idx:]

        train_dataset = EvaluationDataset(
            samples=train_samples,
            name=f"{self.name}_train",
        )
        test_dataset = EvaluationDataset(
            samples=test_samples,
            name=f"{self.name}_test",
        )

        return train_dataset, test_dataset


class DatasetGenerator:
    """
    Generates evaluation datasets for medical RAG systems.

    Can create synthetic evaluation samples based on templates
    and known medical information.
    """

    # Sample question templates
    DRUG_INFO_TEMPLATES = [
        "What is {drug} used for?",
        "What are the indications for {drug}?",
        "How does {drug} work?",
        "What is the mechanism of action of {drug}?",
        "What drug class does {drug} belong to?",
    ]

    INTERACTION_TEMPLATES = [
        "Are there interactions between {drug1} and {drug2}?",
        "Can I take {drug1} with {drug2}?",
        "What are the drug interactions for {drug1}?",
        "Is it safe to combine {drug1} and {drug2}?",
    ]

    DOSING_TEMPLATES = [
        "What is the recommended dose of {drug}?",
        "How much {drug} should I take?",
        "What is the maximum daily dose of {drug}?",
        "How often should {drug} be taken?",
    ]

    SIDE_EFFECT_TEMPLATES = [
        "What are the side effects of {drug}?",
        "What adverse effects does {drug} cause?",
        "Is {side_effect} a side effect of {drug}?",
        "What are common reactions to {drug}?",
    ]

    # Sample drugs for dataset generation
    SAMPLE_DRUGS = [
        "metformin", "lisinopril", "amlodipine", "omeprazole",
        "simvastatin", "levothyroxine", "metoprolol", "losartan",
        "gabapentin", "hydrochlorothiazide", "sertraline", "tramadol",
        "aspirin", "ibuprofen", "acetaminophen", "warfarin",
        "prednisone", "amoxicillin", "azithromycin", "ciprofloxacin",
    ]

    SAMPLE_SIDE_EFFECTS = [
        "nausea", "headache", "dizziness", "fatigue",
        "diarrhea", "constipation", "drowsiness", "insomnia",
    ]

    def __init__(self, config: Optional[DatasetConfig] = None):
        """Initialize generator with configuration."""
        self.config = config or DatasetConfig()
        logger.info("Initialized DatasetGenerator")

    def generate(self) -> EvaluationDataset:
        """
        Generate evaluation dataset based on configuration.

        Returns:
            EvaluationDataset with synthetic samples
        """
        import random

        samples = []
        num_samples = self.config.num_samples

        # Calculate samples per category
        samples_per_category = num_samples // 4

        # Drug info queries
        if self.config.include_drug_queries:
            for _ in range(samples_per_category):
                drug = random.choice(self.SAMPLE_DRUGS)
                template = random.choice(self.DRUG_INFO_TEMPLATES)
                question = template.format(drug=drug)
                samples.append(EvaluationSample(
                    question=question,
                    metadata={
                        "category": "drug_info",
                        "drug": drug,
                        "difficulty": self._get_random_difficulty(),
                    },
                ))

        # Interaction queries
        if self.config.include_interaction_queries:
            for _ in range(samples_per_category):
                drugs = random.sample(self.SAMPLE_DRUGS, 2)
                template = random.choice(self.INTERACTION_TEMPLATES)
                question = template.format(drug1=drugs[0], drug2=drugs[1])
                samples.append(EvaluationSample(
                    question=question,
                    metadata={
                        "category": "interaction",
                        "drugs": drugs,
                        "difficulty": self._get_random_difficulty(),
                    },
                ))

        # Dosing queries
        if self.config.include_dosing_queries:
            for _ in range(samples_per_category):
                drug = random.choice(self.SAMPLE_DRUGS)
                template = random.choice(self.DOSING_TEMPLATES)
                question = template.format(drug=drug)
                samples.append(EvaluationSample(
                    question=question,
                    metadata={
                        "category": "dosing",
                        "drug": drug,
                        "difficulty": self._get_random_difficulty(),
                    },
                ))

        # Side effect queries
        for _ in range(samples_per_category):
            drug = random.choice(self.SAMPLE_DRUGS)
            side_effect = random.choice(self.SAMPLE_SIDE_EFFECTS)
            template = random.choice(self.SIDE_EFFECT_TEMPLATES)
            question = template.format(drug=drug, side_effect=side_effect)
            samples.append(EvaluationSample(
                question=question,
                metadata={
                    "category": "side_effects",
                    "drug": drug,
                    "difficulty": self._get_random_difficulty(),
                },
            ))

        # Shuffle samples
        random.shuffle(samples)

        dataset = EvaluationDataset(
            samples=samples[:num_samples],
            name="medical_rag_eval",
            description="Automatically generated medical RAG evaluation dataset",
        )
        dataset.metadata["generated_at"] = datetime.utcnow().isoformat()
        dataset.metadata["config"] = {
            "num_samples": num_samples,
            "categories": ["drug_info", "interaction", "dosing", "side_effects"],
        }

        logger.info(f"Generated dataset with {len(dataset)} samples")
        return dataset

    def _get_random_difficulty(self) -> str:
        """Get random difficulty based on distribution."""
        import random
        distribution = self.config.difficulty_distribution
        choices = list(distribution.keys())
        weights = list(distribution.values())
        return random.choices(choices, weights=weights)[0]

    def generate_from_documents(
        self,
        documents: List[Dict[str, Any]],
        num_samples: int = 50,
    ) -> EvaluationDataset:
        """
        Generate dataset from actual documents.

        Args:
            documents: List of document dicts with 'content' and 'metadata'
            num_samples: Number of samples to generate

        Returns:
            EvaluationDataset
        """
        import random

        samples = []

        for doc in documents[:num_samples]:
            content = doc.get("content", "")
            metadata = doc.get("metadata", {})

            # Extract drug name if available
            drug_name = metadata.get("drug_name", "this medication")

            # Generate question based on content
            if "indication" in content.lower() or "used for" in content.lower():
                question = f"What is {drug_name} used for?"
            elif "interact" in content.lower():
                question = f"What are the drug interactions for {drug_name}?"
            elif "dose" in content.lower() or "dosage" in content.lower():
                question = f"What is the recommended dosage for {drug_name}?"
            elif "side effect" in content.lower() or "adverse" in content.lower():
                question = f"What are the side effects of {drug_name}?"
            else:
                question = f"What information is available about {drug_name}?"

            samples.append(EvaluationSample(
                question=question,
                ground_truth=content[:500],  # Use document content as ground truth
                contexts=[content],
                metadata={
                    "source": metadata.get("source", "unknown"),
                    "drug_name": drug_name,
                },
            ))

        return EvaluationDataset(
            samples=samples,
            name="document_based_eval",
            description="Evaluation dataset generated from documents",
        )
