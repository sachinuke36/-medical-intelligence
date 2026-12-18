"""
Chat Agent for handling general conversation and non-medical queries.
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from datetime import datetime
import re

from config.logging_config import get_logger
from src.llm.base import BaseLLM, Message
from src.agents.base import BaseAgent, AgentConfig, AgentResponse, Citation, AgentType
from src.memory.conversation import ConversationMemory, ConversationTurn

logger = get_logger(__name__)


@dataclass
class ChatQuery:
    """Input for chat agent."""

    query: str
    conversation_history: Optional[List[ConversationTurn]] = None
    context: Optional[str] = None


@dataclass
class ChatResponse:
    """Response from chat agent."""

    content: str
    intent: str = "general"  # general, greeting, help, clarification, redirect
    suggested_queries: List[str] = field(default_factory=list)
    should_redirect: bool = False  # Redirect to specialized agent
    redirect_reason: Optional[str] = None
    execution_time_ms: float = 0.0


class ChatAgent(BaseAgent):
    """
    Agent for handling general conversation and non-medical queries.

    Responsibilities:
    - Handle greetings and farewells
    - Provide help and guidance
    - Redirect medical questions to appropriate agents
    - Maintain conversational context
    - Handle clarification requests

    Usage:
        agent = ChatAgent(llm=llm)
        response = await agent.process(ChatQuery(query="Hello!"))
    """

    SYSTEM_PROMPT = """You are a helpful medical information assistant. Your role is to:

1. GREETINGS: Respond warmly to greetings and casual conversation
2. HELP: Explain what you can help with:
   - Drug information and research
   - Drug interactions and safety
   - Dosing and clinical guidance
   - Medical literature queries
3. CLARIFICATION: Ask for more details when queries are unclear
4. REDIRECT: For medical questions, guide users to ask specific questions

IMPORTANT GUIDELINES:
- Be friendly but professional
- Never provide medical diagnosis or treatment advice
- For medical questions, suggest how to rephrase for better results
- Keep responses concise and helpful
- If asked about your capabilities, explain you can help with drug information,
  safety, interactions, and clinical decision support

You are NOT a replacement for healthcare professionals. Always remind users to
consult their healthcare provider for medical decisions."""

    # Patterns for detecting query types
    GREETING_PATTERNS = [
        r"^(hi|hello|hey|good\s+(morning|afternoon|evening)|greetings)",
        r"^how\s+are\s+you",
        r"^what'?s\s+up",
    ]

    FAREWELL_PATTERNS = [
        r"^(bye|goodbye|see\s+you|thanks?\s+bye|that'?s\s+all)",
        r"^(take\s+care|have\s+a\s+(good|nice)\s+day)",
    ]

    HELP_PATTERNS = [
        r"^help\s*$",
        r"what\s+can\s+you\s+(do|help)",
        r"how\s+do\s+(i|you)\s+use",
        r"what\s+are\s+(you|your)\s+capabilit",
    ]

    MEDICAL_REDIRECT_PATTERNS = [
        r"(drug|medication|medicine|pill|tablet)",
        r"(dose|dosage|dosing)",
        r"(interact|combination|safe\s+to\s+take)",
        r"(side\s+effect|adverse|warning)",
        r"(treatment|therapy|cure)",
        r"(symptom|diagnos|condition)",
    ]

    def __init__(
        self,
        llm: BaseLLM,
        config: Optional[AgentConfig] = None,
    ):
        """
        Initialize Chat Agent.

        Args:
            llm: LLM for response generation
            config: Agent configuration
        """
        super().__init__(
            config=config or AgentConfig(
                max_tokens=500,
                temperature=0.7,
            ),
            name="ChatAgent",
        )
        self.llm = llm

        # Compile patterns
        self._greeting_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.GREETING_PATTERNS
        ]
        self._farewell_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.FAREWELL_PATTERNS
        ]
        self._help_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.HELP_PATTERNS
        ]
        self._medical_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.MEDICAL_REDIRECT_PATTERNS
        ]

        logger.info("Initialized ChatAgent")

    @property
    def agent_type(self) -> AgentType:
        """Get the agent type."""
        return AgentType.CHAT

    async def process(self, query: ChatQuery) -> ChatResponse:
        """
        Process a chat query.

        Args:
            query: Chat query input

        Returns:
            Chat response
        """
        start_time = datetime.utcnow()

        # Detect intent
        intent = self._detect_intent(query.query)

        # Handle specific intents
        if intent == "greeting":
            response = await self._handle_greeting(query)
        elif intent == "farewell":
            response = await self._handle_farewell(query)
        elif intent == "help":
            response = await self._handle_help(query)
        elif intent == "medical_redirect":
            response = await self._handle_medical_redirect(query)
        else:
            response = await self._handle_general(query)

        # Calculate execution time
        elapsed = (datetime.utcnow() - start_time).total_seconds() * 1000
        response.execution_time_ms = elapsed

        logger.info(
            "Chat query processed",
            intent=response.intent,
            redirect=response.should_redirect,
            time_ms=elapsed,
        )

        return response

    def _detect_intent(self, query: str) -> str:
        """Detect query intent."""
        query_stripped = query.strip()

        # Check greeting
        if any(p.search(query_stripped) for p in self._greeting_patterns):
            return "greeting"

        # Check farewell
        if any(p.search(query_stripped) for p in self._farewell_patterns):
            return "farewell"

        # Check help
        if any(p.search(query_stripped) for p in self._help_patterns):
            return "help"

        # Check if should redirect to medical agents
        if any(p.search(query_stripped) for p in self._medical_patterns):
            return "medical_redirect"

        return "general"

    async def _handle_greeting(self, query: ChatQuery) -> ChatResponse:
        """Handle greeting queries."""
        # Simple greeting response
        greetings = [
            "Hello! I'm your medical information assistant. How can I help you today?",
            "Hi there! I can help you with drug information, interactions, and clinical guidance. What would you like to know?",
            "Hello! I'm here to help with medical and pharmaceutical questions. What can I assist you with?",
        ]

        import random
        content = random.choice(greetings)

        return ChatResponse(
            content=content,
            intent="greeting",
            suggested_queries=[
                "What is metformin used for?",
                "Are there interactions between aspirin and ibuprofen?",
                "What are the side effects of lisinopril?",
            ],
        )

    async def _handle_farewell(self, query: ChatQuery) -> ChatResponse:
        """Handle farewell queries."""
        return ChatResponse(
            content="Goodbye! Remember to consult your healthcare provider for any medical decisions. Take care!",
            intent="farewell",
        )

    async def _handle_help(self, query: ChatQuery) -> ChatResponse:
        """Handle help queries."""
        help_content = """I'm a medical information assistant that can help you with:

**Drug Information**
- What a drug is used for (indications)
- How a drug works (mechanism of action)
- Drug class and pharmacology

**Drug Safety**
- Drug interactions
- Side effects and adverse reactions
- Contraindications and warnings
- Black box warnings

**Clinical Guidance**
- Dosing recommendations
- Treatment alternatives
- Monitoring parameters

**How to ask questions:**
- "What is metformin used for?"
- "What are the interactions between warfarin and aspirin?"
- "What is the recommended dose of lisinopril for hypertension?"

*Note: I provide information for educational purposes. Always consult your healthcare provider for medical decisions.*"""

        return ChatResponse(
            content=help_content,
            intent="help",
            suggested_queries=[
                "What are the side effects of metformin?",
                "Can I take ibuprofen with blood thinners?",
                "What is the first-line treatment for type 2 diabetes?",
            ],
        )

    async def _handle_medical_redirect(self, query: ChatQuery) -> ChatResponse:
        """Handle queries that should be redirected to medical agents."""
        # Generate helpful redirect message
        messages = [
            Message.system(self.SYSTEM_PROMPT),
            Message.user(
                f"The user asked: '{query.query}'\n\n"
                "This seems to be a medical question. Acknowledge it and suggest "
                "a more specific way to phrase the question if needed. Keep it brief."
            ),
        ]

        response = await self.llm.generate(
            messages,
            max_tokens=300,
            temperature=0.5,
        )

        # Suggest more specific queries
        suggested = self._generate_suggested_queries(query.query)

        return ChatResponse(
            content=response.content,
            intent="medical_redirect",
            should_redirect=True,
            redirect_reason="Query contains medical terms",
            suggested_queries=suggested,
        )

    async def _handle_general(self, query: ChatQuery) -> ChatResponse:
        """Handle general conversation."""
        # Build conversation context
        messages = [Message.system(self.SYSTEM_PROMPT)]

        # Add conversation history if available
        if query.conversation_history:
            for turn in query.conversation_history[-5:]:  # Last 5 turns
                if turn.role.value == "user":
                    messages.append(Message.user(turn.content))
                else:
                    messages.append(Message.assistant(turn.content))

        messages.append(Message.user(query.query))

        # Generate response
        response = await self.llm.generate(
            messages,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
        )

        return ChatResponse(
            content=response.content,
            intent="general",
        )

    def _generate_suggested_queries(self, query: str) -> List[str]:
        """Generate suggested follow-up queries based on the input."""
        query_lower = query.lower()
        suggestions = []

        # Drug-related suggestions
        if "drug" in query_lower or "medication" in query_lower:
            suggestions.extend([
                "What are the common side effects of [drug name]?",
                "What is [drug name] used for?",
            ])

        # Interaction suggestions
        if "interact" in query_lower or "combine" in query_lower:
            suggestions.append(
                "Are there interactions between [drug A] and [drug B]?"
            )

        # Dosing suggestions
        if "dose" in query_lower or "how much" in query_lower:
            suggestions.append(
                "What is the recommended dosage of [drug name]?"
            )

        # Default suggestions
        if not suggestions:
            suggestions = [
                "What is [drug name] used for?",
                "What are the side effects of [drug name]?",
                "Are there interactions between [drug A] and [drug B]?",
            ]

        return suggestions[:3]

    async def generate_clarification(
        self,
        query: str,
        missing_info: List[str],
    ) -> str:
        """
        Generate a clarification request.

        Args:
            query: Original query
            missing_info: List of missing information needed

        Returns:
            Clarification message
        """
        missing_str = ", ".join(missing_info)

        messages = [
            Message.system(
                "Generate a friendly, concise request for clarification. "
                "Be specific about what information is needed."
            ),
            Message.user(
                f"Original query: {query}\n"
                f"Missing information needed: {missing_str}\n\n"
                "Generate a clarification request:"
            ),
        ]

        response = await self.llm.generate(messages, max_tokens=150)
        return response.content

    async def summarize_conversation(
        self,
        memory: ConversationMemory,
    ) -> str:
        """
        Summarize a conversation for context.

        Args:
            memory: Conversation memory to summarize

        Returns:
            Conversation summary
        """
        return await memory.summarize_history(self.llm)

    async def health_check(self) -> bool:
        """Check agent health."""
        try:
            response = await self.process(ChatQuery(query="Hello"))
            return len(response.content) > 0
        except Exception as e:
            logger.error(f"Chat agent health check failed: {e}")
            return False


class ConversationalAgent:
    """
    Wrapper for integrating chat agent with conversation memory.

    Provides a simple interface for conversational interactions.

    Usage:
        agent = ConversationalAgent(llm=llm)
        response = await agent.chat("Hello!", session_id="user-123")
        response = await agent.chat("What is metformin?", session_id="user-123")
    """

    def __init__(
        self,
        llm: BaseLLM,
        session_manager=None,
    ):
        """
        Initialize conversational agent.

        Args:
            llm: LLM for response generation
            session_manager: Session manager for memory
        """
        self.chat_agent = ChatAgent(llm=llm)
        self.session_manager = session_manager
        self.llm = llm

        logger.info("Initialized ConversationalAgent")

    async def chat(
        self,
        query: str,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Process a chat message.

        Args:
            query: User query
            session_id: Session identifier

        Returns:
            Response dictionary
        """
        from src.memory.conversation import MessageRole

        # Get or create session
        session = None
        if self.session_manager and session_id:
            session = await self.session_manager.get_or_create(session_id)

        # Get conversation history
        history = None
        if session:
            history = session.memory.get_turns(10)

        # Process query
        chat_query = ChatQuery(
            query=query,
            conversation_history=history,
        )

        response = await self.chat_agent.process(chat_query)

        # Update session memory
        if session:
            session.memory.add_turn(MessageRole.USER, query)
            session.memory.add_turn(MessageRole.ASSISTANT, response.content)
            await self.session_manager.store.set(session)

        return {
            "content": response.content,
            "intent": response.intent,
            "suggested_queries": response.suggested_queries,
            "should_redirect": response.should_redirect,
            "session_id": session.session_id if session else None,
        }
