"""
OpenFDA API data source for drug labels and adverse events.

OpenFDA provides access to:
- Drug labeling (SPL)
- Adverse events (FAERS)
- Drug recalls
- NDC directory
"""

import asyncio
from typing import List, Optional, Dict, Any, AsyncIterator
from datetime import datetime

import httpx

from config.settings import get_settings
from config.logging_config import get_logger
from config.constants import DocumentType, SourceName, DocumentCategory
from src.models.documents import Document, DocumentMetadata
from src.models.drugs import OpenFDADrugLabel, FAERSReport

logger = get_logger(__name__)


class OpenFDASource:
    """
    OpenFDA API data source.

    Provides access to FDA drug data including:
    - Drug labels (package inserts)
    - Adverse event reports
    - Drug interactions info
    """

    ENDPOINTS = {
        "drug_label": "/drug/label.json",
        "drug_event": "/drug/event.json",
        "drug_ndc": "/drug/ndc.json",
        "drug_recall": "/drug/enforcement.json",
    }

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        requests_per_minute: int = 40,  # OpenFDA limit is 40/min without key
    ):
        """
        Initialize OpenFDA source.

        Args:
            api_key: Optional API key for higher rate limits
            base_url: Base URL for OpenFDA API
            requests_per_minute: Rate limit
        """
        settings = get_settings()
        self.api_key = api_key or settings.openfda_api_key
        self.base_url = base_url or settings.openfda_base_url
        self.requests_per_minute = requests_per_minute

        # Rate limiting
        self._request_interval = 60.0 / requests_per_minute
        self._last_request_time = 0.0

    async def _rate_limit(self) -> None:
        """Enforce rate limiting."""
        now = asyncio.get_event_loop().time()
        elapsed = now - self._last_request_time
        if elapsed < self._request_interval:
            await asyncio.sleep(self._request_interval - elapsed)
        self._last_request_time = asyncio.get_event_loop().time()

    async def _make_request(
        self,
        endpoint: str,
        params: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Make rate-limited request to OpenFDA API."""
        await self._rate_limit()

        url = f"{self.base_url}{endpoint}"

        # Add API key if available
        if self.api_key:
            params["api_key"] = self.api_key

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(url, params=params)
            response.raise_for_status()
            return response.json()

    async def search_drug_labels(
        self,
        query: str,
        limit: int = 10,
        skip: int = 0,
    ) -> List[OpenFDADrugLabel]:
        """
        Search for drug labels.

        Args:
            query: Search query (drug name, NDC, etc.)
            limit: Maximum results to return
            skip: Number of results to skip

        Returns:
            List of OpenFDADrugLabel objects
        """
        params = {
            "search": query,
            "limit": min(limit, 100),  # API max is 100
            "skip": skip,
        }

        try:
            data = await self._make_request(self.ENDPOINTS["drug_label"], params)
            results = data.get("results", [])

            labels = []
            for result in results:
                label = self._parse_drug_label(result)
                labels.append(label)

            logger.info(
                "Fetched drug labels from OpenFDA",
                query=query,
                count=len(labels),
            )

            return labels

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                logger.info("No results found", query=query)
                return []
            raise

    async def get_drug_label_by_name(
        self,
        drug_name: str,
    ) -> Optional[OpenFDADrugLabel]:
        """
        Get drug label by drug name.

        Args:
            drug_name: Brand or generic drug name

        Returns:
            OpenFDADrugLabel or None if not found
        """
        # Search in both brand and generic name fields
        query = f'openfda.brand_name:"{drug_name}" OR openfda.generic_name:"{drug_name}"'

        labels = await self.search_drug_labels(query, limit=1)
        return labels[0] if labels else None

    async def fetch_drug_labels(
        self,
        drug_names: List[str],
        batch_size: int = 10,
    ) -> AsyncIterator[Document]:
        """
        Fetch drug labels for multiple drugs.

        Args:
            drug_names: List of drug names to fetch
            batch_size: Number of concurrent requests

        Yields:
            Document objects for each drug label
        """
        for i in range(0, len(drug_names), batch_size):
            batch = drug_names[i : i + batch_size]

            # Fetch batch concurrently
            tasks = [self.get_drug_label_by_name(name) for name in batch]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            for drug_name, result in zip(batch, results):
                if isinstance(result, Exception):
                    logger.error(
                        "Failed to fetch drug label",
                        drug_name=drug_name,
                        error=str(result),
                    )
                    continue

                if result:
                    document = self._label_to_document(result)
                    yield document

    async def search_adverse_events(
        self,
        drug_name: str,
        limit: int = 100,
        serious_only: bool = False,
    ) -> List[FAERSReport]:
        """
        Search adverse event reports for a drug.

        Args:
            drug_name: Drug name to search
            limit: Maximum results
            serious_only: Only return serious events

        Returns:
            List of FAERSReport objects
        """
        query = f'patient.drug.medicinalproduct:"{drug_name}"'
        if serious_only:
            query += " AND serious:1"

        params = {
            "search": query,
            "limit": min(limit, 100),
        }

        try:
            data = await self._make_request(self.ENDPOINTS["drug_event"], params)
            results = data.get("results", [])

            reports = []
            for result in results:
                report = self._parse_faers_report(result)
                reports.append(report)

            logger.info(
                "Fetched adverse events from OpenFDA",
                drug_name=drug_name,
                count=len(reports),
            )

            return reports

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                return []
            raise

    async def get_adverse_event_counts(
        self,
        drug_name: str,
        top_n: int = 10,
    ) -> Dict[str, int]:
        """
        Get top adverse event counts for a drug.

        Args:
            drug_name: Drug name
            top_n: Number of top reactions to return

        Returns:
            Dictionary mapping reaction name to count
        """
        params = {
            "search": f'patient.drug.medicinalproduct:"{drug_name}"',
            "count": "patient.reaction.reactionmeddrapt.exact",
        }

        try:
            data = await self._make_request(self.ENDPOINTS["drug_event"], params)
            results = data.get("results", [])

            counts = {}
            for result in results[:top_n]:
                term = result.get("term", "Unknown")
                count = result.get("count", 0)
                counts[term] = count

            return counts

        except httpx.HTTPStatusError:
            return {}

    def _parse_drug_label(self, data: Dict[str, Any]) -> OpenFDADrugLabel:
        """Parse OpenFDA drug label response."""
        openfda = data.get("openfda", {})

        # Extract first item from arrays
        def first_or_none(arr: List) -> Optional[str]:
            return arr[0] if arr else None

        def join_or_none(arr: List) -> Optional[str]:
            return "\n\n".join(arr) if arr else None

        return OpenFDADrugLabel(
            set_id=data.get("set_id", ""),
            spl_id=data.get("id"),
            brand_name=first_or_none(openfda.get("brand_name", [])),
            generic_name=first_or_none(openfda.get("generic_name", [])),
            manufacturer_name=first_or_none(openfda.get("manufacturer_name", [])),
            product_ndc=openfda.get("product_ndc", []),
            route=openfda.get("route", []),
            substance_name=openfda.get("substance_name", []),
            product_type=first_or_none(openfda.get("product_type", [])),
            effective_time=data.get("effective_time"),
            indications_and_usage=join_or_none(data.get("indications_and_usage", [])),
            dosage_and_administration=join_or_none(data.get("dosage_and_administration", [])),
            contraindications=join_or_none(data.get("contraindications", [])),
            warnings_and_precautions=join_or_none(data.get("warnings_and_precautions", [])),
            warnings=join_or_none(data.get("warnings", [])),
            adverse_reactions=join_or_none(data.get("adverse_reactions", [])),
            drug_interactions=join_or_none(data.get("drug_interactions", [])),
            overdosage=join_or_none(data.get("overdosage", [])),
            description=join_or_none(data.get("description", [])),
            clinical_pharmacology=join_or_none(data.get("clinical_pharmacology", [])),
            boxed_warning=join_or_none(data.get("boxed_warning", [])),
            raw_data=data,
        )

    def _parse_faers_report(self, data: Dict[str, Any]) -> FAERSReport:
        """Parse FAERS adverse event report."""
        patient = data.get("patient", {})

        # Extract reactions
        reactions = []
        for reaction in patient.get("reaction", []):
            reaction_name = reaction.get("reactionmeddrapt")
            if reaction_name:
                reactions.append(reaction_name)

        # Extract drug info
        drugs = patient.get("drug", [])

        # Extract outcomes
        outcomes = []
        for reaction in patient.get("reaction", []):
            outcome = reaction.get("reactionoutcome")
            if outcome:
                outcomes.append(outcome)

        # Determine seriousness reasons
        serious_reasons = []
        if data.get("seriousnessdeath") == "1":
            serious_reasons.append("death")
        if data.get("seriousnesshospitalization") == "1":
            serious_reasons.append("hospitalization")
        if data.get("seriousnesslifethreatening") == "1":
            serious_reasons.append("life_threatening")
        if data.get("seriousnessdisabling") == "1":
            serious_reasons.append("disability")

        return FAERSReport(
            safety_report_id=data.get("safetyreportid", ""),
            receive_date=data.get("receivedate"),
            serious=data.get("serious") == "1",
            serious_reason=serious_reasons,
            patient_age=patient.get("patientonsetage"),
            patient_sex=patient.get("patientsex"),
            drugs=drugs,
            reactions=reactions,
            outcomes=outcomes,
            source_country=data.get("occurcountry"),
        )

    def _label_to_document(self, label: OpenFDADrugLabel) -> Document:
        """Convert OpenFDADrugLabel to Document."""
        # Build source URL
        source_url = f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={label.set_id}"

        metadata = DocumentMetadata(
            source_name=SourceName.OPENFDA,
            source_url=source_url,
            document_type=DocumentType.DRUG_LABEL,
            drug_names=label.get_drug_names(),
            ndc_codes=label.product_ndc,
            version=label.effective_time,
            extra={
                "set_id": label.set_id,
                "manufacturer": label.manufacturer_name,
                "routes": label.route,
            },
        )

        # Format content
        content_parts = []

        # Header
        drug_name = label.brand_name or label.generic_name or "Unknown Drug"
        content_parts.append(f"# {drug_name}")

        if label.generic_name and label.brand_name:
            content_parts.append(f"**Generic Name:** {label.generic_name}")

        if label.manufacturer_name:
            content_parts.append(f"**Manufacturer:** {label.manufacturer_name}")

        # Sections
        for section_name, content in label.get_all_sections().items():
            display_name = section_name.replace("_", " ").title()
            content_parts.append(f"\n## {display_name}\n\n{content}")

        content = "\n".join(content_parts)

        return Document(content=content, metadata=metadata)
