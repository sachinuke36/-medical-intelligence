"""
DailyMed API data source for FDA drug labeling.

DailyMed is the official provider of FDA label information
in SPL (Structured Product Labeling) format.
"""

import asyncio
from typing import List, Optional, Dict, Any, AsyncIterator
import xml.etree.ElementTree as ET

import httpx

from config.settings import get_settings
from config.logging_config import get_logger
from config.constants import DocumentType, SourceName
from src.models.documents import Document, DocumentMetadata

logger = get_logger(__name__)


class DailyMedSource:
    """
    DailyMed API data source.

    Provides access to FDA drug labeling including:
    - Drug SPL documents
    - NDC to SPL mapping
    - Drug images
    - Medication guides
    """

    ENDPOINTS = {
        "spls": "/spls.json",
        "spl": "/spls/{set_id}.xml",
        "drugnames": "/drugnames.json",
        "drugclasses": "/drugclasses.json",
        "rxcuis": "/rxcuis.json",
        "ndcs": "/ndcs.json",
    }

    def __init__(
        self,
        base_url: Optional[str] = None,
        requests_per_minute: int = 20,
    ):
        """
        Initialize DailyMed source.

        Args:
            base_url: Base URL for DailyMed API
            requests_per_minute: Rate limit
        """
        settings = get_settings()
        self.base_url = base_url or settings.dailymed_base_url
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
        params: Optional[Dict[str, Any]] = None,
        return_format: str = "json",
    ) -> Any:
        """Make rate-limited request to DailyMed API."""
        await self._rate_limit()

        url = f"{self.base_url}{endpoint}"

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(url, params=params or {})
            response.raise_for_status()

            if return_format == "json":
                return response.json()
            elif return_format == "xml":
                return response.text
            else:
                return response.content

    async def search_drugs(
        self,
        drug_name: str,
        page: int = 1,
        pagesize: int = 10,
    ) -> Dict[str, Any]:
        """
        Search for drugs by name.

        Args:
            drug_name: Drug name to search
            page: Page number (1-indexed)
            pagesize: Results per page

        Returns:
            Search results with drug info
        """
        params = {
            "drug_name": drug_name,
            "page": page,
            "pagesize": pagesize,
        }

        try:
            data = await self._make_request(self.ENDPOINTS["spls"], params)
            logger.info(
                "Searched DailyMed",
                drug_name=drug_name,
                total_results=data.get("metadata", {}).get("total_elements", 0),
            )
            return data
        except httpx.HTTPStatusError as e:
            logger.error("DailyMed search failed", error=str(e))
            raise

    async def get_spl_by_set_id(
        self,
        set_id: str,
    ) -> Optional[str]:
        """
        Get SPL XML document by set ID.

        Args:
            set_id: SPL set ID (UUID)

        Returns:
            SPL XML content or None if not found
        """
        endpoint = self.ENDPOINTS["spl"].format(set_id=set_id)

        try:
            xml_content = await self._make_request(endpoint, return_format="xml")
            return xml_content
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                logger.info("SPL not found", set_id=set_id)
                return None
            raise

    async def get_drug_names(
        self,
        drug_name_prefix: str,
    ) -> List[str]:
        """
        Get drug name suggestions.

        Args:
            drug_name_prefix: Prefix to search

        Returns:
            List of matching drug names
        """
        params = {"drug_name": drug_name_prefix}

        try:
            data = await self._make_request(self.ENDPOINTS["drugnames"], params)
            return data.get("data", [])
        except httpx.HTTPStatusError:
            return []

    async def fetch_drug_labels(
        self,
        drug_names: List[str],
        max_per_drug: int = 1,
    ) -> AsyncIterator[Document]:
        """
        Fetch drug labels for multiple drugs.

        Args:
            drug_names: List of drug names
            max_per_drug: Maximum labels per drug name

        Yields:
            Document objects for each drug label
        """
        for drug_name in drug_names:
            try:
                # Search for drug
                search_results = await self.search_drugs(
                    drug_name,
                    pagesize=max_per_drug,
                )

                spls = search_results.get("data", [])

                for spl_info in spls[:max_per_drug]:
                    set_id = spl_info.get("setid")
                    if not set_id:
                        continue

                    # Fetch full SPL
                    xml_content = await self.get_spl_by_set_id(set_id)

                    if xml_content:
                        document = self._spl_to_document(
                            xml_content,
                            spl_info,
                        )
                        yield document

            except Exception as e:
                logger.error(
                    "Failed to fetch drug from DailyMed",
                    drug_name=drug_name,
                    error=str(e),
                )
                continue

    async def fetch_all_labels(
        self,
        limit: Optional[int] = None,
        page_size: int = 100,
    ) -> AsyncIterator[Document]:
        """
        Fetch all drug labels from DailyMed.

        Args:
            limit: Maximum number of labels to fetch
            page_size: Results per API page

        Yields:
            Document objects
        """
        page = 1
        fetched = 0

        while True:
            params = {
                "page": page,
                "pagesize": page_size,
            }

            try:
                data = await self._make_request(self.ENDPOINTS["spls"], params)
                spls = data.get("data", [])

                if not spls:
                    break

                for spl_info in spls:
                    if limit and fetched >= limit:
                        return

                    set_id = spl_info.get("setid")
                    if not set_id:
                        continue

                    try:
                        xml_content = await self.get_spl_by_set_id(set_id)
                        if xml_content:
                            document = self._spl_to_document(xml_content, spl_info)
                            yield document
                            fetched += 1
                    except Exception as e:
                        logger.warning(
                            "Failed to fetch SPL",
                            set_id=set_id,
                            error=str(e),
                        )
                        continue

                page += 1

                # Check if we've reached the last page
                total_pages = data.get("metadata", {}).get("total_pages", 1)
                if page > total_pages:
                    break

            except Exception as e:
                logger.error("Failed to fetch page", page=page, error=str(e))
                break

    def _spl_to_document(
        self,
        xml_content: str,
        spl_info: Dict[str, Any],
    ) -> Document:
        """Convert SPL XML to Document."""
        set_id = spl_info.get("setid", "")
        source_url = f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={set_id}"

        # Extract drug names from SPL info
        drug_names = []
        if spl_info.get("title"):
            # Title usually contains drug name
            title_parts = spl_info["title"].split("-")
            if title_parts:
                drug_names.append(title_parts[0].strip().lower())

        # Try to extract more info from XML
        try:
            extracted = self._extract_from_spl_xml(xml_content)
            drug_names.extend(extracted.get("drug_names", []))
            ndc_codes = extracted.get("ndc_codes", [])
            version = extracted.get("version")
        except Exception as e:
            logger.warning("Failed to parse SPL XML", error=str(e))
            ndc_codes = []
            version = None

        metadata = DocumentMetadata(
            source_name=SourceName.DAILYMED,
            source_url=source_url,
            document_type=DocumentType.DRUG_LABEL,
            drug_names=list(set(drug_names)),
            ndc_codes=ndc_codes,
            version=version,
            extra={
                "set_id": set_id,
                "spl_version": spl_info.get("spl_version"),
                "published_date": spl_info.get("published_date"),
            },
        )

        # Convert XML to readable text
        content = self._spl_xml_to_text(xml_content, spl_info)

        return Document(content=content, metadata=metadata)

    def _extract_from_spl_xml(self, xml_content: str) -> Dict[str, Any]:
        """Extract metadata from SPL XML."""
        result = {
            "drug_names": [],
            "ndc_codes": [],
            "version": None,
        }

        try:
            # Parse XML (handle namespace)
            xml_content = xml_content.replace(
                'xmlns="urn:hl7-org:v3"', 'xmlns:spl="urn:hl7-org:v3"'
            )
            root = ET.fromstring(xml_content)

            # Find drug names
            for name_elem in root.iter():
                if name_elem.tag.endswith("}name") or name_elem.tag == "name":
                    name_text = name_elem.text
                    if name_text and len(name_text) > 2:
                        result["drug_names"].append(name_text.lower())

            # Find version
            for version_elem in root.iter():
                if version_elem.tag.endswith("}versionNumber") or version_elem.tag == "versionNumber":
                    result["version"] = version_elem.get("value")
                    break

        except ET.ParseError:
            pass

        return result

    def _spl_xml_to_text(
        self,
        xml_content: str,
        spl_info: Dict[str, Any],
    ) -> str:
        """Convert SPL XML to readable text format."""
        sections = []

        # Add header
        title = spl_info.get("title", "Drug Label")
        sections.append(f"# {title}")

        try:
            # Parse XML
            # Remove default namespace for easier parsing
            xml_content = xml_content.replace('xmlns="urn:hl7-org:v3"', "")
            root = ET.fromstring(xml_content)

            # Find all sections
            for component in root.iter():
                if component.tag == "component" or component.tag.endswith("}component"):
                    section = None
                    for child in component:
                        if child.tag == "section" or child.tag.endswith("}section"):
                            section = child
                            break

                    if section is not None:
                        section_text = self._extract_section_text(section)
                        if section_text:
                            sections.append(section_text)

        except ET.ParseError as e:
            logger.warning("Failed to parse SPL XML", error=str(e))
            # Fall back to raw text extraction
            sections.append(self._extract_raw_text(xml_content))

        return "\n\n".join(sections)

    def _extract_section_text(self, section_elem: ET.Element) -> str:
        """Extract text from an SPL section element."""
        parts = []

        # Get section title
        title = None
        for child in section_elem:
            tag_name = child.tag.split("}")[-1] if "}" in child.tag else child.tag
            if tag_name == "title":
                title = child.text
                break

            # Try code displayName
            if tag_name == "code":
                title = child.get("displayName")
                if title:
                    break

        if title:
            parts.append(f"## {title}")

        # Get section text content
        for child in section_elem:
            tag_name = child.tag.split("}")[-1] if "}" in child.tag else child.tag
            if tag_name == "text":
                text_content = self._extract_text_element(child)
                if text_content:
                    parts.append(text_content)

        return "\n\n".join(parts) if parts else ""

    def _extract_text_element(self, text_elem: ET.Element) -> str:
        """Recursively extract text from SPL text element."""
        texts = []

        # Get direct text
        if text_elem.text:
            texts.append(text_elem.text.strip())

        # Process children
        for child in text_elem:
            tag_name = child.tag.split("}")[-1] if "}" in child.tag else child.tag

            if tag_name == "paragraph":
                para_text = self._extract_text_element(child)
                if para_text:
                    texts.append(para_text)
            elif tag_name == "list":
                for item in child:
                    item_text = self._extract_text_element(item)
                    if item_text:
                        texts.append(f"- {item_text}")
            elif tag_name == "table":
                # Simplified table handling
                texts.append("[TABLE]")
            else:
                # Recursively extract
                child_text = self._extract_text_element(child)
                if child_text:
                    texts.append(child_text)

            # Get tail text
            if child.tail:
                texts.append(child.tail.strip())

        return " ".join(filter(None, texts))

    def _extract_raw_text(self, xml_content: str) -> str:
        """Extract raw text from XML when parsing fails."""
        import re

        # Remove XML tags
        text = re.sub(r"<[^>]+>", " ", xml_content)
        # Clean up whitespace
        text = re.sub(r"\s+", " ", text)
        return text.strip()
