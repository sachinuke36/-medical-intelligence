"""
JSON document parser for structured data sources.
"""

import json
from pathlib import Path
from typing import List, Union, BinaryIO, Dict, Any, Optional, Callable

from config.logging_config import get_logger
from src.ingestion.base import BaseParser
from src.models.documents import Document, DocumentMetadata

logger = get_logger(__name__)


class JSONParser(BaseParser):
    """
    JSON parser for structured medical data.

    Features:
    - Flexible field extraction
    - Nested object handling
    - Array flattening
    - Custom field formatting
    """

    @property
    def supported_extensions(self) -> List[str]:
        return [".json"]

    def __init__(
        self,
        content_fields: Optional[List[str]] = None,
        flatten_arrays: bool = True,
        include_field_names: bool = True,
        field_separator: str = "\n\n",
        array_separator: str = "\n- ",
        custom_formatter: Optional[Callable[[Dict[str, Any]], str]] = None,
    ):
        """
        Initialize JSON parser.

        Args:
            content_fields: Fields to extract (supports dot notation). None = all fields
            flatten_arrays: Convert arrays to bulleted lists
            include_field_names: Include field names as headers
            field_separator: Separator between fields
            array_separator: Separator for array items
            custom_formatter: Custom function to format JSON to text
        """
        self.content_fields = content_fields
        self.flatten_arrays = flatten_arrays
        self.include_field_names = include_field_names
        self.field_separator = field_separator
        self.array_separator = array_separator
        self.custom_formatter = custom_formatter

    async def parse(
        self,
        source: Union[str, Path, BinaryIO, bytes],
        metadata: DocumentMetadata,
    ) -> Document:
        """
        Parse a JSON document.

        Args:
            source: File path, file object, or raw bytes/string
            metadata: Pre-populated metadata

        Returns:
            Parsed Document with formatted text content
        """
        try:
            data = await self._load_json(source)

            # Use custom formatter if provided
            if self.custom_formatter:
                content = self.custom_formatter(data)
            else:
                content = self._format_json(data)

            logger.info(
                "Parsed JSON document",
                document_id=metadata.document_id,
                content_length=len(content),
            )

            return Document(content=content, metadata=metadata)

        except json.JSONDecodeError as e:
            logger.error(
                "Invalid JSON",
                document_id=metadata.document_id,
                error=str(e),
            )
            raise
        except Exception as e:
            logger.error(
                "Failed to parse JSON",
                document_id=metadata.document_id,
                error=str(e),
            )
            raise

    async def _load_json(
        self,
        source: Union[str, Path, BinaryIO, bytes],
    ) -> Dict[str, Any]:
        """Load JSON from various source types."""
        if isinstance(source, bytes):
            return json.loads(source.decode("utf-8"))
        elif isinstance(source, (str, Path)):
            path = Path(source)
            if path.exists():
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            else:
                # Assume it's a JSON string
                return json.loads(str(source))
        else:
            # File-like object
            return json.load(source)

    def _format_json(self, data: Dict[str, Any]) -> str:
        """Format JSON data as readable text."""
        if self.content_fields:
            # Extract specific fields
            parts = []
            for field_path in self.content_fields:
                value = self._get_nested_value(data, field_path)
                if value is not None:
                    formatted = self._format_value(field_path, value)
                    parts.append(formatted)
            return self.field_separator.join(parts)
        else:
            # Format all fields
            return self._format_dict(data)

    def _get_nested_value(self, data: Dict[str, Any], path: str) -> Any:
        """Get value from nested dict using dot notation."""
        keys = path.split(".")
        value = data
        for key in keys:
            if isinstance(value, dict):
                value = value.get(key)
            elif isinstance(value, list) and key.isdigit():
                idx = int(key)
                value = value[idx] if idx < len(value) else None
            else:
                return None
            if value is None:
                return None
        return value

    def _format_value(self, field_name: str, value: Any) -> str:
        """Format a single field value."""
        # Clean field name for display
        display_name = field_name.replace("_", " ").replace(".", " > ").title()

        if isinstance(value, list):
            if self.flatten_arrays:
                items = [str(item) for item in value if item]
                formatted_value = self.array_separator.join(items)
            else:
                formatted_value = json.dumps(value, indent=2)
        elif isinstance(value, dict):
            formatted_value = self._format_dict(value, indent=2)
        else:
            formatted_value = str(value)

        if self.include_field_names:
            return f"**{display_name}:**\n{formatted_value}"
        else:
            return formatted_value

    def _format_dict(self, data: Dict[str, Any], indent: int = 0) -> str:
        """Recursively format a dictionary."""
        parts = []
        prefix = "  " * indent

        for key, value in data.items():
            display_key = key.replace("_", " ").title()

            if isinstance(value, dict):
                nested = self._format_dict(value, indent + 1)
                parts.append(f"{prefix}**{display_key}:**\n{nested}")
            elif isinstance(value, list):
                if self.flatten_arrays and all(not isinstance(item, (dict, list)) for item in value):
                    items = [f"{prefix}  - {item}" for item in value if item]
                    parts.append(f"{prefix}**{display_key}:**\n" + "\n".join(items))
                else:
                    parts.append(f"{prefix}**{display_key}:** {json.dumps(value)}")
            elif value is not None and value != "":
                parts.append(f"{prefix}**{display_key}:** {value}")

        return "\n".join(parts)


class OpenFDALabelParser(JSONParser):
    """
    Specialized parser for OpenFDA drug label JSON format.

    Extracts structured fields from FDA drug label API responses.
    """

    # OpenFDA label fields to extract
    LABEL_FIELDS = [
        "openfda.brand_name",
        "openfda.generic_name",
        "openfda.manufacturer_name",
        "openfda.substance_name",
        "openfda.route",
        "openfda.product_type",
        "indications_and_usage",
        "dosage_and_administration",
        "contraindications",
        "warnings_and_precautions",
        "warnings",
        "adverse_reactions",
        "drug_interactions",
        "overdosage",
        "description",
        "clinical_pharmacology",
        "boxed_warning",
    ]

    def __init__(self):
        super().__init__(
            content_fields=self.LABEL_FIELDS,
            include_field_names=True,
        )

    async def parse(
        self,
        source: Union[str, Path, BinaryIO, bytes],
        metadata: DocumentMetadata,
    ) -> Document:
        """Parse OpenFDA drug label JSON."""
        data = await self._load_json(source)

        # Handle API response format (results array)
        if "results" in data and isinstance(data["results"], list):
            if len(data["results"]) > 0:
                data = data["results"][0]
            else:
                raise ValueError("Empty results array in OpenFDA response")

        # Extract drug names for metadata
        openfda = data.get("openfda", {})
        drug_names = []
        drug_names.extend(openfda.get("brand_name", []))
        drug_names.extend(openfda.get("generic_name", []))
        drug_names.extend(openfda.get("substance_name", []))
        metadata.drug_names = list(set(name.lower() for name in drug_names if name))

        # Extract NDC codes
        metadata.ndc_codes = openfda.get("product_ndc", [])

        # Format content with section structure
        content = self._format_openfda_label(data)

        logger.info(
            "Parsed OpenFDA drug label",
            document_id=metadata.document_id,
            drug_names=metadata.drug_names,
        )

        return Document(content=content, metadata=metadata)

    def _format_openfda_label(self, data: Dict[str, Any]) -> str:
        """Format OpenFDA label data with clear section structure."""
        sections = []

        # Header info
        openfda = data.get("openfda", {})
        brand = ", ".join(openfda.get("brand_name", ["Unknown"]))
        generic = ", ".join(openfda.get("generic_name", []))
        manufacturer = ", ".join(openfda.get("manufacturer_name", []))

        header = f"# {brand}"
        if generic:
            header += f"\n**Generic Name:** {generic}"
        if manufacturer:
            header += f"\n**Manufacturer:** {manufacturer}"
        sections.append(header)

        # Label sections
        section_mapping = [
            ("boxed_warning", "BOXED WARNING"),
            ("indications_and_usage", "INDICATIONS AND USAGE"),
            ("dosage_and_administration", "DOSAGE AND ADMINISTRATION"),
            ("contraindications", "CONTRAINDICATIONS"),
            ("warnings_and_precautions", "WARNINGS AND PRECAUTIONS"),
            ("warnings", "WARNINGS"),
            ("adverse_reactions", "ADVERSE REACTIONS"),
            ("drug_interactions", "DRUG INTERACTIONS"),
            ("overdosage", "OVERDOSAGE"),
            ("description", "DESCRIPTION"),
            ("clinical_pharmacology", "CLINICAL PHARMACOLOGY"),
        ]

        for field_key, section_title in section_mapping:
            value = data.get(field_key)
            if value:
                # Handle array values
                if isinstance(value, list):
                    value = "\n".join(str(v) for v in value)
                sections.append(f"\n## {section_title}\n\n{value}")

        return "\n".join(sections)


class FAERSParser(JSONParser):
    """
    Parser for FDA Adverse Event Reporting System (FAERS) JSON data.
    """

    def __init__(self):
        super().__init__()

    async def parse(
        self,
        source: Union[str, Path, BinaryIO, bytes],
        metadata: DocumentMetadata,
    ) -> Document:
        """Parse FAERS adverse event JSON."""
        data = await self._load_json(source)

        # Handle API response format
        if "results" in data:
            results = data["results"]
        else:
            results = [data] if isinstance(data, dict) else data

        # Format all events
        content_parts = []
        for event in results:
            formatted = self._format_adverse_event(event)
            content_parts.append(formatted)

        content = "\n\n---\n\n".join(content_parts)

        return Document(content=content, metadata=metadata)

    def _format_adverse_event(self, event: Dict[str, Any]) -> str:
        """Format a single adverse event report."""
        parts = []

        # Report info
        report_id = event.get("safetyreportid", "Unknown")
        parts.append(f"**Report ID:** {report_id}")

        receive_date = event.get("receivedate")
        if receive_date:
            parts.append(f"**Date:** {receive_date}")

        # Seriousness
        serious = event.get("serious")
        if serious:
            parts.append(f"**Serious:** {serious}")

        # Patient info
        patient = event.get("patient", {})
        reactions = patient.get("reaction", [])
        drugs = patient.get("drug", [])

        # Reactions
        if reactions:
            reaction_names = [r.get("reactionmeddrapt", "") for r in reactions]
            reaction_names = [r for r in reaction_names if r]
            parts.append(f"**Reactions:**\n- " + "\n- ".join(reaction_names))

        # Drugs
        if drugs:
            drug_info = []
            for drug in drugs:
                name = drug.get("medicinalproduct", "Unknown")
                indication = drug.get("drugindication", "")
                role = drug.get("drugcharacterization", "")
                info = f"{name}"
                if indication:
                    info += f" (indication: {indication})"
                if role:
                    info += f" [role: {role}]"
                drug_info.append(info)
            parts.append(f"**Drugs:**\n- " + "\n- ".join(drug_info))

        return "\n".join(parts)
