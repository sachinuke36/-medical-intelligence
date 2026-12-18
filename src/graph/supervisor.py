"""
LangGraph Supervisor for orchestrating multi-agent medical intelligence workflow.
"""

from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass, field
from functools import partial

from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage

from config.logging_config import get_logger
from config.settings import get_settings
from src.llm.base import BaseLLM
from src.llm.groq_llm import GroqLLM
from src.retrieval.service import RetrievalService
from src.agents.medical_literature import MedicalLiteratureAgent
from src.agents.drug_safety import DrugSafetyAgent
from src.agents.clinical_decision import ClinicalDecisionAgent
from src.agents.chat import ChatAgent
from src.graph.state import RouteDecision, create_initial_state, GraphStateDict
from src.graph.router import IntentRouter, RouterConfig
from src.graph.nodes import (
    route_query,
    medical_literature_node,
    drug_safety_node,
    clinical_decision_node,
    chat_node,
    synthesize_response,
    get_next_agent,
)
from src.memory.session import SessionManager, InMemorySessionStore
from src.guardrails.input import InputGuardrail, InputConfig
from src.guardrails.output import OutputGuardrail, OutputConfig
from src.guardrails.medical import MedicalGuardrail, MedicalConfig, RiskLevel

logger = get_logger(__name__)


@dataclass
class SupervisorConfig:
    """Configuration for the supervisor."""

    enable_multi_agent: bool = True
    enable_streaming: bool = False
    max_iterations: int = 5
    include_disclaimer: bool = True
    enable_tracing: bool = False
    enable_session_memory: bool = True
    session_ttl_hours: int = 24
    enable_input_guardrails: bool = True
    enable_output_guardrails: bool = True
    enable_medical_guardrails: bool = True


class MedicalSupervisor:
    """
    LangGraph-based supervisor for orchestrating medical intelligence agents.

    Coordinates multiple specialized agents:
    - Medical Literature Agent: Drug information and research
    - Drug Safety Agent: Interactions and adverse effects
    - Clinical Decision Agent: Dosing and treatment guidance

    The supervisor:
    1. Receives a user query
    2. Routes to appropriate agent(s) based on intent
    3. Collects and synthesizes responses
    4. Returns a unified response with citations

    Usage:
        supervisor = MedicalSupervisor(
            retrieval_service=retrieval_service,
        )

        response = await supervisor.process("What is metformin used for?")
    """

    def __init__(
        self,
        retrieval_service: RetrievalService,
        llm: Optional[BaseLLM] = None,
        config: Optional[SupervisorConfig] = None,
        session_manager: Optional[SessionManager] = None,
    ):
        """
        Initialize the supervisor.

        Args:
            retrieval_service: Retrieval service for document search
            llm: LLM instance (creates GroqLLM if not provided)
            config: Supervisor configuration
            session_manager: Optional session manager for conversation memory
        """
        self.config = config or SupervisorConfig()
        settings = get_settings()

        # Initialize LLM
        self.llm = llm or GroqLLM()

        # Initialize router
        self.router = IntentRouter(
            llm=self.llm,
            config=RouterConfig(
                use_llm_routing=True,
                enable_multi_agent=self.config.enable_multi_agent,
            ),
        )

        # Initialize agents
        self.literature_agent = MedicalLiteratureAgent(
            llm=self.llm,
            retrieval_service=retrieval_service,
        )

        self.safety_agent = DrugSafetyAgent(
            llm=self.llm,
            retrieval_service=retrieval_service,
        )

        self.clinical_agent = ClinicalDecisionAgent(
            llm=self.llm,
            retrieval_service=retrieval_service,
        )

        # Initialize chat agent
        self.chat_agent = ChatAgent(llm=self.llm)

        # Initialize session manager for conversation memory
        if self.config.enable_session_memory:
            self.session_manager = session_manager or SessionManager(
                session_ttl_hours=self.config.session_ttl_hours,
            )
        else:
            self.session_manager = None

        # Initialize guardrails
        self.input_guardrail = InputGuardrail() if self.config.enable_input_guardrails else None
        self.output_guardrail = OutputGuardrail() if self.config.enable_output_guardrails else None
        self.medical_guardrail = MedicalGuardrail() if self.config.enable_medical_guardrails else None

        # Build the graph
        self.graph = self._build_graph()

        logger.info("Initialized MedicalSupervisor")

    def _build_graph(self) -> StateGraph:
        """
        Build the LangGraph workflow.

        Graph structure:
            START -> route -> [agent nodes] -> synthesize -> END

        Returns:
            Compiled StateGraph
        """
        # Create graph with state schema
        workflow = StateGraph(dict)

        # Add nodes
        workflow.add_node("route", partial(route_query, router=self.router))
        workflow.add_node("medical_literature", partial(medical_literature_node, agent=self.literature_agent))
        workflow.add_node("drug_safety", partial(drug_safety_node, agent=self.safety_agent))
        workflow.add_node("clinical_decision", partial(clinical_decision_node, agent=self.clinical_agent))
        workflow.add_node("chat", partial(chat_node, llm=self.llm, chat_agent=self.chat_agent))
        workflow.add_node("synthesize", partial(synthesize_response, llm=self.llm))

        # Set entry point
        workflow.set_entry_point("route")

        # Add conditional routing from route node
        workflow.add_conditional_edges(
            "route",
            self._route_decision,
            {
                "medical_literature": "medical_literature",
                "drug_safety": "drug_safety",
                "clinical_decision": "clinical_decision",
                "chat": "chat",
                "multi_agent_safety": "drug_safety",
            }
        )

        # Agent nodes go to synthesize (or next agent for multi-agent)
        workflow.add_conditional_edges(
            "drug_safety",
            self._after_safety,
            {
                "clinical_decision": "clinical_decision",
                "medical_literature": "medical_literature",
                "synthesize": "synthesize",
            }
        )

        workflow.add_conditional_edges(
            "clinical_decision",
            self._after_clinical,
            {
                "medical_literature": "medical_literature",
                "synthesize": "synthesize",
            }
        )

        # Literature and chat always go to synthesize
        workflow.add_edge("medical_literature", "synthesize")
        workflow.add_edge("chat", "synthesize")

        # Synthesize goes to END
        workflow.add_edge("synthesize", END)

        # Compile the graph
        return workflow.compile()

    def _route_decision(self, state: Dict[str, Any]) -> str:
        """Determine initial routing decision."""
        route = state.get("route")

        if route == RouteDecision.CHAT.value:
            return "chat"
        elif route == RouteDecision.DRUG_SAFETY.value:
            return "drug_safety"
        elif route == RouteDecision.CLINICAL_DECISION.value:
            return "clinical_decision"
        elif route == RouteDecision.MEDICAL_LITERATURE.value:
            return "medical_literature"
        elif route == RouteDecision.MULTI_AGENT.value:
            # Start multi-agent flow with safety first
            return "multi_agent_safety"
        else:
            return "medical_literature"

    def _after_safety(self, state: Dict[str, Any]) -> str:
        """Determine next step after safety agent."""
        routes = state.get("routes_needed", [])

        # Check which agents still need to run
        completed = {r["agent_type"] for r in state.get("agent_results", [])}

        if RouteDecision.CLINICAL_DECISION.value in routes and "clinical_decision" not in completed:
            return "clinical_decision"
        elif RouteDecision.MEDICAL_LITERATURE.value in routes and "medical_literature" not in completed:
            return "medical_literature"
        else:
            return "synthesize"

    def _after_clinical(self, state: Dict[str, Any]) -> str:
        """Determine next step after clinical agent."""
        routes = state.get("routes_needed", [])
        completed = {r["agent_type"] for r in state.get("agent_results", [])}

        if RouteDecision.MEDICAL_LITERATURE.value in routes and "medical_literature" not in completed:
            return "medical_literature"
        else:
            return "synthesize"

    async def process(
        self,
        query: str,
        session_id: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """
        Process a user query through the multi-agent workflow.

        Args:
            query: User query
            session_id: Optional session identifier
            conversation_history: Optional previous conversation

        Returns:
            Response dictionary with content, citations, warnings, etc.
        """
        logger.info("Processing query", query_length=len(query))

        # Input guardrail validation
        processed_query = query
        input_warnings = []

        if self.input_guardrail:
            input_result = self.input_guardrail.validate(query)

            if not input_result.is_valid:
                logger.warning("Input validation failed", violations=input_result.violations)
                return {
                    "content": "I apologize, but I cannot process this query. Please rephrase your question.",
                    "query": query,
                    "error": "Input validation failed",
                    "violations": input_result.violations,
                    "citations": [],
                    "warnings": [],
                }

            processed_query = input_result.sanitized_input
            input_warnings = input_result.warnings

        # Medical guardrail - check for emergencies
        if self.medical_guardrail:
            medical_result = self.medical_guardrail.check_safety(processed_query)

            if medical_result.is_emergency:
                emergency_response = self.medical_guardrail.get_emergency_response()
                return {
                    "content": emergency_response,
                    "query": query,
                    "is_emergency": True,
                    "risk_level": medical_result.risk_level.value,
                    "recommendations": medical_result.recommendations,
                    "citations": [],
                    "warnings": ["EMERGENCY DETECTED"],
                }

        # Get or create session for memory management
        session = None
        if self.session_manager:
            session = await self.session_manager.get_or_create(session_id)
            session_id = session.session_id

        # Create initial state
        messages = []

        # Load from session memory if available
        if session and session.memory:
            for turn in session.memory.get_turns():
                if turn.role.value == "user":
                    messages.append(HumanMessage(content=turn.content))
                else:
                    messages.append(AIMessage(content=turn.content))
        # Or use provided history
        elif conversation_history:
            for msg in conversation_history:
                if msg.get("role") == "user":
                    messages.append(HumanMessage(content=msg["content"]))
                elif msg.get("role") == "assistant":
                    messages.append(AIMessage(content=msg["content"]))

        messages.append(HumanMessage(content=processed_query))

        initial_state = create_initial_state(
            query=processed_query,
            session_id=session_id or "",
            messages=messages,
        )

        try:
            # Run the graph
            final_state = await self.graph.ainvoke(initial_state)

            # Extract response content
            response_content = final_state.get("final_response", "")
            drug_names = final_state.get("drug_names", [])

            # Output guardrail validation
            if self.output_guardrail:
                output_result = self.output_guardrail.validate(
                    response_content,
                    has_citations=len(final_state.get("citations", [])) > 0,
                )
                response_content = output_result.filtered_output

                if output_result.warnings:
                    input_warnings.extend(output_result.warnings)

            # Medical guardrail - check response safety
            response_warnings = final_state.get("warnings", [])
            if self.medical_guardrail:
                safety_result = self.medical_guardrail.check_safety(
                    processed_query,
                    drug_names=drug_names,
                    response=response_content,
                )

                if safety_result.warnings:
                    response_warnings.extend(safety_result.warnings)

                if safety_result.requires_professional:
                    response_warnings.append(
                        "Professional consultation recommended for this query"
                    )

            # Combine all warnings
            all_warnings = list(set(response_warnings + input_warnings))

            # Build response
            response = {
                "content": response_content,
                "query": query,
                "processed_query": processed_query,
                "route": final_state.get("route"),
                "drug_names": drug_names,
                "citations": final_state.get("citations", []),
                "warnings": all_warnings,
                "agent_results": final_state.get("agent_results", []),
                "session_id": session_id,
                "error": final_state.get("error"),
            }

            # Save to session memory
            if session and self.session_manager:
                from src.memory.conversation import MessageRole
                session.memory.add_turn(
                    MessageRole.USER,
                    processed_query,
                    metadata={"drug_names": response["drug_names"]},
                )
                session.memory.add_turn(
                    MessageRole.ASSISTANT,
                    response["content"],
                    metadata={
                        "route": response["route"],
                        "citations": response["citations"],
                    },
                )
                await self.session_manager.store.set(session)

            logger.info(
                "Query processed successfully",
                route=response["route"],
                agents=len(response["agent_results"]),
            )

            return response

        except Exception as e:
            logger.error("Query processing failed", error=str(e))
            return {
                "content": f"I apologize, but an error occurred while processing your query: {str(e)}",
                "query": query,
                "session_id": session_id,
                "error": str(e),
                "citations": [],
                "warnings": [],
            }

    async def stream(
        self,
        query: str,
        session_id: Optional[str] = None,
    ):
        """
        Stream response for a query.

        Yields partial responses as they are generated.

        Args:
            query: User query
            session_id: Optional session identifier

        Yields:
            Partial response dictionaries
        """
        if not self.config.enable_streaming:
            response = await self.process(query, session_id)
            yield response
            return

        # For streaming, we yield updates at each stage
        initial_state = create_initial_state(query=query, session_id=session_id)

        async for state in self.graph.astream(initial_state):
            # Yield current state at each step
            if isinstance(state, dict):
                for node_name, node_state in state.items():
                    yield {
                        "node": node_name,
                        "partial_response": node_state.get("final_response", ""),
                        "agent_results": node_state.get("agent_results", []),
                    }

    async def health_check(self) -> Dict[str, bool]:
        """
        Check health of all components.

        Returns:
            Health status of each component
        """
        # Simple health check without making API calls to preserve rate limits
        health = {
            "supervisor": True,
            "llm": self.llm is not None,
            "literature_agent": self.literature_agent is not None,
            "safety_agent": self.safety_agent is not None,
            "clinical_agent": self.clinical_agent is not None,
        }

        return health

    def get_graph_visualization(self) -> str:
        """
        Get a text representation of the graph structure.

        Returns:
            ASCII representation of the graph
        """
        return """
        Medical Intelligence Supervisor Graph
        =====================================

        START
           │
           ▼
        ┌──────────┐
        │  ROUTE   │ ◄─── Intent Classification
        └────┬─────┘
             │
             ├──────────────┬───────────────┬─────────────┐
             ▼              ▼               ▼             ▼
        ┌─────────┐  ┌───────────┐  ┌──────────┐   ┌──────┐
        │LITERATURE│  │  SAFETY   │  │ CLINICAL │   │ CHAT │
        └────┬─────┘  └─────┬─────┘  └────┬─────┘   └──┬───┘
             │              │             │            │
             │              └──────┬──────┘            │
             │                     │                   │
             └──────────┬──────────┘                   │
                        ▼                              │
                  ┌───────────┐                        │
                  │ SYNTHESIZE│ ◄──────────────────────┘
                  └─────┬─────┘
                        │
                        ▼
                       END
        """

    async def get_conversation_history(
        self,
        session_id: str,
        max_turns: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Get conversation history for a session.

        Args:
            session_id: Session identifier
            max_turns: Maximum turns to return

        Returns:
            List of conversation turns
        """
        if not self.session_manager:
            return []

        return await self.session_manager.get_conversation_history(
            session_id,
            max_turns,
        )

    async def clear_session(self, session_id: str) -> bool:
        """
        Clear conversation history for a session.

        Args:
            session_id: Session identifier

        Returns:
            True if successful
        """
        if not self.session_manager:
            return False

        return await self.session_manager.clear_session(session_id)

    async def get_session_stats(self, session_id: str) -> Dict[str, Any]:
        """
        Get statistics for a session.

        Args:
            session_id: Session identifier

        Returns:
            Session statistics
        """
        if not self.session_manager:
            return {}

        return await self.session_manager.get_session_stats(session_id)

    async def cleanup_expired_sessions(self) -> int:
        """
        Clean up expired sessions.

        Returns:
            Number of sessions cleaned up
        """
        if not self.session_manager:
            return 0

        return await self.session_manager.cleanup_expired()
