"""
LangGraph node implementations for the medical intelligence workflow.
"""

from typing import Dict, Any, Optional
from langchain_core.messages import AIMessage

from config.logging_config import get_logger
from src.graph.state import RouteDecision, GraphStateDict, AgentResult
from src.graph.router import IntentRouter
from src.agents.medical_literature import MedicalLiteratureAgent, LiteratureQuery
from src.agents.drug_safety import DrugSafetyAgent, SafetyQuery
from src.agents.clinical_decision import ClinicalDecisionAgent, ClinicalQuery
from src.llm.prompts import MedicalPrompts

logger = get_logger(__name__)


async def route_query(
    state: Dict[str, Any],
    router: IntentRouter,
) -> Dict[str, Any]:
    """
    Route the query to appropriate agent(s).

    This is the entry node that analyzes the query and determines
    which agent(s) should process it.

    Args:
        state: Current graph state
        router: Intent router instance

    Returns:
        Updated state with routing decision
    """
    query = state.get("query", "")

    logger.info("Routing query", query_length=len(query))

    try:
        # Check if multi-agent routing is needed
        if router.should_use_multi_agent(query):
            routes_needed, drug_names = await router.route_multi(query)
            state["routes_needed"] = [r.value for r in routes_needed]
            state["route"] = RouteDecision.MULTI_AGENT.value
        else:
            route, drug_names, confidence = await router.route(query)
            state["route"] = route.value
            state["routes_needed"] = [route.value]

        state["drug_names"] = drug_names

        logger.info(
            "Query routed",
            route=state["route"],
            drugs=drug_names,
        )

    except Exception as e:
        logger.error("Routing failed", error=str(e))
        state["route"] = RouteDecision.MEDICAL_LITERATURE.value
        state["routes_needed"] = [RouteDecision.MEDICAL_LITERATURE.value]
        state["error"] = f"Routing error: {str(e)}"

    return state


async def medical_literature_node(
    state: Dict[str, Any],
    agent: MedicalLiteratureAgent,
) -> Dict[str, Any]:
    """
    Process query through Medical Literature Agent.

    Args:
        state: Current graph state
        agent: Medical Literature Agent instance

    Returns:
        Updated state with agent result
    """
    query = state.get("query", "")
    drug_names = state.get("drug_names", [])

    logger.info("Processing with Medical Literature Agent")

    try:
        literature_query = LiteratureQuery(
            query=query,
            drug_names=drug_names,
        )

        response = await agent.process(literature_query)

        # Create agent result
        result = {
            "agent_type": "medical_literature",
            "content": response.content,
            "citations": [c.to_dict() for c in response.citations],
            "confidence": response.confidence,
            "metadata": {
                "summary": response.summary,
                "key_points": response.key_points,
                "warnings": response.warnings,
            },
            "execution_time_ms": response.execution_time_ms,
        }

        # Append to agent results
        agent_results = state.get("agent_results", [])
        agent_results.append(result)
        state["agent_results"] = agent_results

        # Accumulate citations and warnings
        citations = state.get("citations", [])
        citations.extend(result["citations"])
        state["citations"] = citations

        warnings = state.get("warnings", [])
        warnings.extend(response.warnings)
        state["warnings"] = warnings

        logger.info(
            "Medical Literature Agent complete",
            sources=response.sources_used,
        )

    except Exception as e:
        logger.error("Medical Literature Agent failed", error=str(e))
        state["error"] = f"Literature agent error: {str(e)}"

    return state


async def drug_safety_node(
    state: Dict[str, Any],
    agent: DrugSafetyAgent,
) -> Dict[str, Any]:
    """
    Process query through Drug Safety Agent.

    Args:
        state: Current graph state
        agent: Drug Safety Agent instance

    Returns:
        Updated state with agent result
    """
    query = state.get("query", "")
    drug_names = state.get("drug_names", [])

    logger.info("Processing with Drug Safety Agent")

    try:
        safety_query = SafetyQuery(
            query=query,
            drug_names=drug_names,
        )

        response = await agent.process(safety_query)

        # Create agent result
        result = {
            "agent_type": "drug_safety",
            "content": response.content,
            "citations": [c.to_dict() for c in response.citations],
            "confidence": response.confidence,
            "metadata": {
                "interactions": [i.to_dict() for i in response.interactions],
                "adverse_effects": [a.to_dict() for a in response.adverse_effects],
                "black_box_warnings": response.black_box_warnings,
                "overall_risk_level": response.overall_risk_level,
                "warnings": response.black_box_warnings,
            },
            "execution_time_ms": response.execution_time_ms,
        }

        # Append to agent results
        agent_results = state.get("agent_results", [])
        agent_results.append(result)
        state["agent_results"] = agent_results

        # Accumulate citations
        citations = state.get("citations", [])
        citations.extend(result["citations"])
        state["citations"] = citations

        # Safety warnings are critical - add prominently
        warnings = state.get("warnings", [])
        warnings.extend(response.black_box_warnings)
        state["warnings"] = warnings

        # Flag if major safety concerns
        if response.has_major_interactions or response.has_black_box_warnings:
            state["requires_disclaimer"] = True

        logger.info(
            "Drug Safety Agent complete",
            interactions=len(response.interactions),
            risk_level=response.overall_risk_level,
        )

    except Exception as e:
        logger.error("Drug Safety Agent failed", error=str(e))
        state["error"] = f"Safety agent error: {str(e)}"

    return state


async def clinical_decision_node(
    state: Dict[str, Any],
    agent: ClinicalDecisionAgent,
) -> Dict[str, Any]:
    """
    Process query through Clinical Decision Support Agent.

    Args:
        state: Current graph state
        agent: Clinical Decision Support Agent instance

    Returns:
        Updated state with agent result
    """
    query = state.get("query", "")
    drug_names = state.get("drug_names", [])

    logger.info("Processing with Clinical Decision Agent")

    try:
        clinical_query = ClinicalQuery(
            query=query,
            drug_names=drug_names,
        )

        response = await agent.process(clinical_query)

        # Create agent result
        result = {
            "agent_type": "clinical_decision",
            "content": response.content,
            "citations": [c.to_dict() for c in response.citations],
            "confidence": response.confidence,
            "metadata": {
                "recommendations": [r.to_dict() for r in response.recommendations],
                "dosing": response.dosing.to_dict() if response.dosing else None,
                "alternatives": [a.to_dict() for a in response.alternatives],
                "monitoring_plan": response.monitoring_plan,
                "warnings": response.warnings,
            },
            "execution_time_ms": response.execution_time_ms,
        }

        # Append to agent results
        agent_results = state.get("agent_results", [])
        agent_results.append(result)
        state["agent_results"] = agent_results

        # Accumulate citations
        citations = state.get("citations", [])
        citations.extend(result["citations"])
        state["citations"] = citations

        # Add clinical warnings
        warnings = state.get("warnings", [])
        warnings.extend(response.warnings)
        state["warnings"] = warnings

        logger.info(
            "Clinical Decision Agent complete",
            recommendations=len(response.recommendations),
        )

    except Exception as e:
        logger.error("Clinical Decision Agent failed", error=str(e))
        state["error"] = f"Clinical agent error: {str(e)}"

    return state


async def chat_node(
    state: Dict[str, Any],
    llm=None,
    chat_agent=None,
) -> Dict[str, Any]:
    """
    Handle general chat/conversational queries.

    Args:
        state: Current graph state
        llm: LLM instance for chat (used if chat_agent not provided)
        chat_agent: Optional ChatAgent instance

    Returns:
        Updated state with chat response
    """
    from src.agents.chat import ChatAgent, ChatQuery
    from src.memory.conversation import ConversationTurn, MessageRole

    query = state.get("query", "")

    logger.info("Processing with Chat handler")

    try:
        # Use provided chat agent or create one
        if chat_agent is None and llm is not None:
            chat_agent = ChatAgent(llm=llm)

        if chat_agent:
            # Build conversation history from state messages
            history = []
            for msg in state.get("messages", [])[:-1]:  # Exclude current
                if hasattr(msg, "content"):
                    role = MessageRole.USER if msg.__class__.__name__ == "HumanMessage" else MessageRole.ASSISTANT
                    history.append(ConversationTurn(role=role, content=msg.content))

            chat_query = ChatQuery(
                query=query,
                conversation_history=history if history else None,
            )

            response = await chat_agent.process(chat_query)

            result = {
                "agent_type": "chat",
                "content": response.content,
                "citations": [],
                "confidence": 0.9,
                "metadata": {
                    "intent": response.intent,
                    "suggested_queries": response.suggested_queries,
                    "should_redirect": response.should_redirect,
                },
                "execution_time_ms": response.execution_time_ms,
            }
        else:
            # Fallback to basic LLM response
            from src.llm.base import Message

            messages = [
                Message.system(
                    "You are a helpful medical information assistant. For general "
                    "questions, provide friendly responses. For medical questions, "
                    "suggest using specific queries about drugs or conditions."
                ),
                Message.user(query),
            ]

            llm_response = await llm.generate(messages, max_tokens=500)

            result = {
                "agent_type": "chat",
                "content": llm_response.content,
                "citations": [],
                "confidence": 0.9,
                "metadata": {},
                "execution_time_ms": llm_response.latency_ms or 0,
            }

        agent_results = state.get("agent_results", [])
        agent_results.append(result)
        state["agent_results"] = agent_results

        # Chat doesn't require medical disclaimer
        state["requires_disclaimer"] = False

    except Exception as e:
        logger.error("Chat handler failed", error=str(e))
        state["error"] = f"Chat error: {str(e)}"

    return state


async def synthesize_response(
    state: Dict[str, Any],
    llm=None,
) -> Dict[str, Any]:
    """
    Synthesize final response from all agent results.

    For single-agent queries, uses the agent's response directly.
    For multi-agent queries, combines responses intelligently.

    Args:
        state: Current graph state with agent results
        llm: Optional LLM for synthesis

    Returns:
        Updated state with final response
    """
    agent_results = state.get("agent_results", [])
    warnings = state.get("warnings", [])

    logger.info("Synthesizing final response", agents=len(agent_results))

    if not agent_results:
        state["final_response"] = "I apologize, but I was unable to process your query. Please try rephrasing or ask a more specific question."
        return state

    # Single agent - use response directly
    if len(agent_results) == 1:
        response = agent_results[0]["content"]

        # Add warnings prominently if present
        if warnings:
            warning_text = "\n\n**Important Safety Information:**\n"
            for w in warnings[:3]:
                warning_text += f"- {w}\n"
            response = warning_text + "\n" + response

        state["final_response"] = response

        # Add message to conversation
        messages = list(state.get("messages", []))
        messages.append(AIMessage(content=response))
        state["messages"] = messages

        return state

    # Multiple agents - synthesize responses
    if llm:
        from src.llm.base import Message

        # Combine agent responses
        combined = ""
        for result in agent_results:
            agent_type = result["agent_type"].replace("_", " ").title()
            combined += f"\n\n## {agent_type} Analysis:\n{result['content'][:2000]}"

        prompt = f"""Synthesize the following information from multiple specialized agents into a cohesive response.
Prioritize safety information and warnings. Organize the response clearly.

{combined}

WARNINGS TO HIGHLIGHT: {'; '.join(warnings[:3]) if warnings else 'None'}

Provide a well-organized synthesis:"""

        messages = [
            Message.system("You are synthesizing medical information from multiple expert sources. Be clear and prioritize safety."),
            Message.user(prompt),
        ]

        try:
            synthesis = await llm.generate(messages, max_tokens=2000)
            final_response = synthesis.content

        except Exception as e:
            logger.warning(f"LLM synthesis failed: {e}")
            # Fallback to concatenation
            final_response = "\n\n---\n\n".join(
                f"**{r['agent_type'].replace('_', ' ').title()}:**\n{r['content']}"
                for r in agent_results
            )
    else:
        # No LLM - concatenate responses
        final_response = "\n\n---\n\n".join(
            f"**{r['agent_type'].replace('_', ' ').title()}:**\n{r['content']}"
            for r in agent_results
        )

    # Add warnings prominently
    if warnings:
        warning_text = "\n\n**⚠️ Important Safety Information:**\n"
        for w in warnings[:3]:
            warning_text += f"- {w}\n"
        final_response = warning_text + "\n" + final_response

    # Add disclaimer if required
    if state.get("requires_disclaimer", True):
        final_response = MedicalPrompts.format_response_with_disclaimer(final_response)

    state["final_response"] = final_response

    # Add message to conversation
    messages = list(state.get("messages", []))
    messages.append(AIMessage(content=final_response))
    state["messages"] = messages

    logger.info("Response synthesized", length=len(final_response))

    return state


def should_route_to_safety(state: Dict[str, Any]) -> bool:
    """Check if query should be routed to safety agent."""
    routes = state.get("routes_needed", [])
    return RouteDecision.DRUG_SAFETY.value in routes


def should_route_to_clinical(state: Dict[str, Any]) -> bool:
    """Check if query should be routed to clinical agent."""
    routes = state.get("routes_needed", [])
    return RouteDecision.CLINICAL_DECISION.value in routes


def should_route_to_literature(state: Dict[str, Any]) -> bool:
    """Check if query should be routed to literature agent."""
    routes = state.get("routes_needed", [])
    return RouteDecision.MEDICAL_LITERATURE.value in routes


def should_route_to_chat(state: Dict[str, Any]) -> bool:
    """Check if query should be routed to chat handler."""
    route = state.get("route")
    return route == RouteDecision.CHAT.value


def get_next_agent(state: Dict[str, Any]) -> str:
    """
    Determine the next agent to route to based on routing decision.

    Used for conditional edges in the graph.

    Args:
        state: Current graph state

    Returns:
        Name of the next node to execute
    """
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
        # For multi-agent, start with safety if needed
        routes = state.get("routes_needed", [])
        if RouteDecision.DRUG_SAFETY.value in routes:
            return "drug_safety"
        elif RouteDecision.CLINICAL_DECISION.value in routes:
            return "clinical_decision"
        else:
            return "medical_literature"
    else:
        return "medical_literature"
