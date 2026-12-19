"""
Generate a comprehensive beginner-friendly DOCX report for the Medical Intelligence project.
"""

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
import os

def create_report():
    doc = Document()

    # Set up styles
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Arial'
    font.size = Pt(11)

    # =========================================================================
    # TITLE PAGE
    # =========================================================================
    title = doc.add_heading('Medical Intelligence', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    subtitle = doc.add_paragraph('Multi-Agent RAG System')
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle_run = subtitle.runs[0]
    subtitle_run.font.size = Pt(18)
    subtitle_run.font.color.rgb = RGBColor(70, 130, 180)

    doc.add_paragraph()
    doc.add_paragraph()

    tagline = doc.add_paragraph('A Comprehensive Beginner-Friendly Project Report')
    tagline.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tagline.runs[0].font.size = Pt(14)
    tagline.runs[0].font.italic = True

    doc.add_paragraph()
    doc.add_paragraph()
    doc.add_paragraph()

    # Project info box
    info = doc.add_paragraph()
    info.alignment = WD_ALIGN_PARAGRAPH.CENTER
    info_text = """
Technology Stack:
Python | FastAPI | React | LangGraph | Groq LLM | Pinecone Vector DB

Project Type: AI-Powered Medical Information Assistant
Architecture: Multi-Agent System with RAG (Retrieval Augmented Generation)
    """
    info.add_run(info_text)

    doc.add_page_break()

    # =========================================================================
    # TABLE OF CONTENTS
    # =========================================================================
    doc.add_heading('Table of Contents', level=1)

    toc_items = [
        ("1. Introduction", "What is this project about?"),
        ("2. Key Concepts Explained", "Understanding the technical terms"),
        ("3. System Architecture", "How all parts connect together"),
        ("4. Project Structure", "Files and folders organization"),
        ("5. The Multi-Agent System", "How AI agents work together"),
        ("6. RAG Pipeline", "How information is retrieved and used"),
        ("7. Frontend Application", "The user interface"),
        ("8. Backend API", "The server-side logic"),
        ("9. Database & Storage", "Where data is stored"),
        ("10. Data Ingestion", "How medical data is processed"),
        ("11. Safety Features", "Guardrails and protections"),
        ("12. Configuration", "Settings and environment"),
        ("13. How to Run the Project", "Step-by-step guide"),
        ("14. Deployment Options", "Hosting the application"),
        ("15. Glossary", "Technical terms dictionary"),
    ]

    for title, desc in toc_items:
        p = doc.add_paragraph()
        p.add_run(title).bold = True
        p.add_run(f" - {desc}")

    doc.add_page_break()

    # =========================================================================
    # 1. INTRODUCTION
    # =========================================================================
    doc.add_heading('1. Introduction', level=1)

    doc.add_heading('What is Medical Intelligence?', level=2)
    doc.add_paragraph(
        "Medical Intelligence is an AI-powered chatbot designed to answer questions about medications, "
        "drug interactions, side effects, dosages, and other medical information. Think of it as having "
        "a knowledgeable pharmacist available 24/7 to answer your medication questions."
    )

    doc.add_heading('Why was it built?', level=2)
    doc.add_paragraph(
        "Finding reliable medical information online can be challenging. This system was built to:"
    )
    bullets = [
        "Provide accurate, evidence-based medication information",
        "Check for dangerous drug interactions",
        "Explain side effects and warnings in simple language",
        "Give dosage guidance based on official FDA data",
        "Make medical information accessible to everyone"
    ]
    for bullet in bullets:
        doc.add_paragraph(bullet, style='List Bullet')

    doc.add_heading('What makes it special?', level=2)
    doc.add_paragraph(
        "Unlike simple chatbots, Medical Intelligence uses a Multi-Agent system. This means multiple "
        "specialized AI 'experts' work together to answer your questions:"
    )

    # Create a table for agents
    table = doc.add_table(rows=5, cols=2)
    table.style = 'Table Grid'

    headers = table.rows[0].cells
    headers[0].text = 'Agent'
    headers[1].text = 'Specialty'

    agents = [
        ('Medical Literature Agent', 'Researches drug information and FDA labels'),
        ('Drug Safety Agent', 'Checks for interactions and side effects'),
        ('Clinical Decision Agent', 'Provides dosing and treatment guidance'),
        ('Chat Agent', 'Handles general conversation and follow-ups'),
    ]

    for i, (agent, desc) in enumerate(agents, 1):
        row = table.rows[i].cells
        row[0].text = agent
        row[1].text = desc

    doc.add_paragraph()

    doc.add_heading('Real-World Example', level=2)
    doc.add_paragraph(
        'If you ask: "Can I take ibuprofen with blood thinners?"\n\n'
        'The system will:\n'
        '1. The Drug Safety Agent checks for interactions between ibuprofen and anticoagulants\n'
        '2. The Medical Literature Agent finds relevant FDA warnings\n'
        '3. The Clinical Decision Agent provides alternative recommendations\n'
        '4. All information is combined into a comprehensive, easy-to-understand answer'
    )

    doc.add_page_break()

    # =========================================================================
    # 2. KEY CONCEPTS EXPLAINED
    # =========================================================================
    doc.add_heading('2. Key Concepts Explained', level=1)

    doc.add_paragraph(
        "Before diving into the technical details, let's understand the key concepts used in this project. "
        "Don't worry if these seem complex - we'll explain each one in simple terms!"
    )

    concepts = [
        ("RAG (Retrieval Augmented Generation)",
         "Imagine you're taking an open-book exam. Instead of memorizing everything, you can look up "
         "information in your textbook and then write your answer. RAG works the same way - the AI "
         "first searches a database for relevant information, then uses that information to generate "
         "an accurate answer. This prevents the AI from 'making things up' (hallucinating)."),

        ("Multi-Agent System",
         "Think of a hospital with different specialists - a cardiologist, pharmacist, and general doctor. "
         "Each has their own expertise. Similarly, our system has multiple AI 'agents', each specialized "
         "in different tasks. A 'supervisor' decides which agent(s) should handle each question."),

        ("Vector Database",
         "A special type of database that stores information as mathematical 'vectors' (lists of numbers). "
         "This allows the system to find 'similar' information quickly. For example, it can understand "
         "that 'heart attack' and 'myocardial infarction' mean the same thing."),

        ("Embeddings",
         "A way to convert text into numbers that capture its meaning. Similar concepts get similar numbers. "
         "It's like giving each piece of text a unique 'fingerprint' that represents its meaning."),

        ("LLM (Large Language Model)",
         "The AI 'brain' that understands and generates human-like text. This project uses Groq's Llama "
         "model, which is fast and powerful. It's similar to ChatGPT but optimized for speed."),

        ("LangGraph",
         "A framework for building AI applications with multiple steps and agents. It helps organize "
         "how different AI components work together, like a conductor directing an orchestra."),

        ("API (Application Programming Interface)",
         "A way for different software to communicate. The frontend (what you see) talks to the backend "
         "(the server) through APIs. It's like a waiter taking your order to the kitchen."),

        ("FastAPI",
         "A modern Python framework for building APIs quickly and efficiently. It's what powers the "
         "backend server of this application."),

        ("React",
         "A JavaScript library for building user interfaces. It's what creates the interactive chat "
         "interface you see in the browser."),
    ]

    for term, explanation in concepts:
        doc.add_heading(term, level=2)
        doc.add_paragraph(explanation)

    doc.add_page_break()

    # =========================================================================
    # 3. SYSTEM ARCHITECTURE
    # =========================================================================
    doc.add_heading('3. System Architecture', level=1)

    doc.add_heading('The Big Picture', level=2)
    doc.add_paragraph(
        "Here's how all the pieces of Medical Intelligence fit together. Data flows from the user "
        "through various components and back:"
    )

    # ASCII architecture diagram
    architecture = """
    +------------------+     +--------------------+     +------------------+
    |                  |     |                    |     |                  |
    |   USER/BROWSER   | --> |   REACT FRONTEND   | --> |   FASTAPI        |
    |                  |     |   (Chat Interface) |     |   BACKEND        |
    +------------------+     +--------------------+     +--------+---------+
                                                                 |
                             +-----------------------------------+
                             |
                             v
    +--------------------+   +--------------------+   +--------------------+
    |                    |   |                    |   |                    |
    |  QUERY PROCESSOR   |-->|  LANGGRAPH         |-->|  RESPONSE          |
    |  (Understand Query)|   |  SUPERVISOR        |   |  SYNTHESIZER       |
    |                    |   |  (Route to Agents) |   |                    |
    +--------------------+   +--------+-----------+   +--------------------+
                                      |
              +-----------------------+-----------------------+
              |                       |                       |
              v                       v                       v
    +------------------+   +------------------+   +------------------+
    |   MEDICAL        |   |   DRUG SAFETY    |   |   CLINICAL       |
    |   LITERATURE     |   |   AGENT          |   |   DECISION       |
    |   AGENT          |   |                  |   |   AGENT          |
    +--------+---------+   +--------+---------+   +--------+---------+
              |                       |                       |
              +-----------------------+-----------------------+
                                      |
                                      v
                        +----------------------------+
                        |                            |
                        |    HYBRID RETRIEVAL        |
                        |    (Search for Info)       |
                        |                            |
                        +-------------+--------------+
                                      |
                    +-----------------+-----------------+
                    |                                   |
                    v                                   v
          +------------------+               +------------------+
          |   PINECONE       |               |   GROQ LLM       |
          |   VECTOR DB      |               |   (Llama 3.3)    |
          |   (Medical Data) |               |   (Generate)     |
          +------------------+               +------------------+
    """

    para = doc.add_paragraph()
    run = para.add_run(architecture)
    run.font.name = 'Courier New'
    run.font.size = Pt(8)

    doc.add_heading('Component Descriptions', level=2)

    components = [
        ("React Frontend", "The user interface - a chat window where you type questions and see answers. "
         "Built with React and TypeScript for a smooth, modern experience."),

        ("FastAPI Backend", "The server that receives requests from the frontend, processes them, "
         "and returns responses. It's the 'brain coordinator' of the system."),

        ("Query Processor", "Analyzes your question to understand what you're asking about. "
         "Extracts drug names, identifies your intent (safety check, dosing info, etc.)."),

        ("LangGraph Supervisor", "The 'traffic controller' that decides which AI agent(s) should "
         "handle your question. Some questions need multiple agents working together."),

        ("Specialized Agents", "Four AI experts, each trained for specific tasks: literature research, "
         "drug safety, clinical decisions, and general chat."),

        ("Hybrid Retrieval", "Searches the medical database using two methods: semantic search "
         "(understanding meaning) and keyword search (exact matching). Combines results for accuracy."),

        ("Pinecone Vector DB", "Cloud-hosted database storing 3,000+ medication records as vectors. "
         "Enables fast, intelligent searching of medical information."),

        ("Groq LLM", "The AI model (Llama 3.3 70B) that generates human-readable responses. "
         "Uses retrieved information to create accurate, helpful answers."),
    ]

    for component, desc in components:
        p = doc.add_paragraph()
        p.add_run(f"{component}: ").bold = True
        p.add_run(desc)

    doc.add_page_break()

    # =========================================================================
    # 4. PROJECT STRUCTURE
    # =========================================================================
    doc.add_heading('4. Project Structure', level=1)

    doc.add_paragraph(
        "Understanding the folder structure helps you navigate the codebase. "
        "Here's what each folder contains:"
    )

    structure = """
medical-intelligence/
|
+-- src/                      # Backend Python source code
|   +-- agents/               # AI agents (literature, safety, clinical, chat)
|   +-- api/                  # FastAPI endpoints and middleware
|   +-- embeddings/           # Text-to-vector conversion
|   +-- graph/                # LangGraph supervisor and routing
|   +-- guardrails/           # Safety and validation checks
|   +-- ingestion/            # Data import and processing
|   +-- llm/                  # LLM integration (Groq)
|   +-- memory/               # Conversation history management
|   +-- models/               # Data models and schemas
|   +-- observability/        # Logging, metrics, tracing
|   +-- retrieval/            # Search and retrieval logic
|   +-- vectorstore/          # Vector database operations
|
+-- frontend/                 # React frontend application
|   +-- src/
|       +-- components/       # UI components (chat, header, etc.)
|       +-- hooks/            # React hooks (useChat, useHealth)
|       +-- services/         # API client services
|       +-- types/            # TypeScript type definitions
|
+-- config/                   # Configuration files
|   +-- settings.py           # Application settings
|   +-- logging_config.py     # Logging configuration
|   +-- constants.py          # Constant values
|
+-- tests/                    # Test suite
|   +-- unit/                 # Unit tests
|   +-- integration/          # Integration tests
|   +-- e2e/                  # End-to-end tests
|
+-- scripts/                  # Utility scripts
|   +-- ingest_drugs.py       # Data ingestion script
|   +-- ask.py                # CLI query tool
|
+-- docker/                   # Docker configuration
+-- infrastructure/           # Monitoring setup (Prometheus, Grafana)
+-- prompts/                  # LLM system prompts
|
+-- pyproject.toml            # Python dependencies (Poetry)
+-- requirements.txt          # Python dependencies (pip)
+-- docker-compose.yml        # Docker orchestration
+-- Makefile                  # Common commands
+-- .env.example              # Environment variables template
    """

    para = doc.add_paragraph()
    run = para.add_run(structure)
    run.font.name = 'Courier New'
    run.font.size = Pt(9)

    doc.add_heading('Key Files Explained', level=2)

    files = [
        ("src/api/main.py", "The main entry point for the backend server. Defines all API routes."),
        ("src/graph/supervisor.py", "The LangGraph supervisor that orchestrates the multi-agent system."),
        ("src/agents/drug_safety.py", "The Drug Safety Agent that checks for interactions and warnings."),
        ("src/retrieval/service.py", "The retrieval service that searches the vector database."),
        ("frontend/src/App.tsx", "The main React component that renders the chat interface."),
        ("config/settings.py", "All application settings loaded from environment variables."),
        (".env", "Your secret API keys and configuration (never commit this to git!)."),
    ]

    for file, desc in files:
        p = doc.add_paragraph()
        p.add_run(f"{file}").bold = True
        p.add_run(f"\n{desc}")

    doc.add_page_break()

    # =========================================================================
    # 5. THE MULTI-AGENT SYSTEM
    # =========================================================================
    doc.add_heading('5. The Multi-Agent System', level=1)

    doc.add_heading('What is a Multi-Agent System?', level=2)
    doc.add_paragraph(
        "Instead of having one AI try to do everything, we have multiple specialized AIs (agents) "
        "that each excel at specific tasks. A supervisor coordinates them, like a manager assigning "
        "work to team members based on their skills."
    )

    doc.add_heading('The Four Agents', level=2)

    # Agent 1
    doc.add_heading('1. Medical Literature Agent', level=3)
    doc.add_paragraph("Location: src/agents/medical_literature.py")
    doc.add_paragraph(
        "This agent is like a research librarian. It searches through FDA drug labels, medical "
        "literature, and official documentation to find accurate information about medications."
    )
    doc.add_paragraph("What it does:", style='List Bullet')
    bullets = [
        "Retrieves drug information from the database",
        "Synthesizes information from multiple sources",
        "Provides citations for its answers",
        "Compares different medications",
        "Explains drug mechanisms and indications"
    ]
    for b in bullets:
        doc.add_paragraph(b, style='List Bullet 2')

    # Agent 2
    doc.add_heading('2. Drug Safety Agent', level=3)
    doc.add_paragraph("Location: src/agents/drug_safety.py")
    doc.add_paragraph(
        "This agent is like a pharmacist checking for safety issues. It specializes in identifying "
        "potential problems with medications."
    )
    doc.add_paragraph("What it does:", style='List Bullet')
    bullets = [
        "Checks for drug-drug interactions",
        "Identifies adverse effects and their frequency",
        "Flags contraindications (when NOT to use a drug)",
        "Detects black box warnings (serious FDA warnings)",
        "Assesses overall safety risk",
        "Provides monitoring recommendations"
    ]
    for b in bullets:
        doc.add_paragraph(b, style='List Bullet 2')

    # Agent 3
    doc.add_heading('3. Clinical Decision Support Agent', level=3)
    doc.add_paragraph("Location: src/agents/clinical_decision.py")
    doc.add_paragraph(
        "This agent is like a clinical pharmacist. It provides practical guidance for medication use, "
        "including dosing and alternatives."
    )
    doc.add_paragraph("What it does:", style='List Bullet')
    bullets = [
        "Provides dosing recommendations",
        "Adjusts doses for special populations (elderly, children, kidney disease)",
        "Suggests therapeutic alternatives",
        "Gives evidence-based treatment recommendations",
        "Creates monitoring plans",
        "Provides patient counseling points"
    ]
    for b in bullets:
        doc.add_paragraph(b, style='List Bullet 2')

    # Agent 4
    doc.add_heading('4. Chat Agent', level=3)
    doc.add_paragraph("Location: src/agents/chat.py")
    doc.add_paragraph(
        "This agent handles general conversation and maintains context across the chat."
    )
    doc.add_paragraph("What it does:", style='List Bullet')
    bullets = [
        "Handles greetings and general questions",
        "Maintains conversation context",
        "Processes follow-up questions",
        "Provides clarifications when needed"
    ]
    for b in bullets:
        doc.add_paragraph(b, style='List Bullet 2')

    doc.add_heading('How the Supervisor Works', level=2)
    doc.add_paragraph("Location: src/graph/supervisor.py")
    doc.add_paragraph(
        "The supervisor is the 'brain' that coordinates all agents. Here's the step-by-step process:"
    )

    steps = [
        ("Step 1: Receive Query", "User's question arrives from the frontend."),
        ("Step 2: Input Guardrails", "Check for inappropriate content, PII (personal information), etc."),
        ("Step 3: Process Query", "Extract drug names, classify intent (safety? dosing? general info?)."),
        ("Step 4: Route Decision", "Decide which agent(s) should handle this query."),
        ("Step 5: Agent Execution", "Run the selected agent(s) to get their responses."),
        ("Step 6: Synthesize Response", "If multiple agents ran, combine their results coherently."),
        ("Step 7: Output Guardrails", "Add disclaimers, filter sensitive content."),
        ("Step 8: Return Response", "Send the final answer back to the user."),
    ]

    for step, desc in steps:
        p = doc.add_paragraph()
        p.add_run(f"{step}: ").bold = True
        p.add_run(desc)

    doc.add_page_break()

    # =========================================================================
    # 6. RAG PIPELINE
    # =========================================================================
    doc.add_heading('6. RAG Pipeline', level=1)

    doc.add_heading('What is RAG?', level=2)
    doc.add_paragraph(
        "RAG stands for Retrieval Augmented Generation. It's a technique that makes AI more accurate "
        "by giving it access to a knowledge base. Instead of relying only on what the AI learned "
        "during training, it can look up current, specific information."
    )

    doc.add_heading('The Three Steps of RAG', level=2)

    # Step 1
    doc.add_heading('Step 1: Retrieval', level=3)
    doc.add_paragraph(
        "When you ask a question, the system first searches its database for relevant information. "
        "This project uses 'Hybrid Retrieval' - combining two search methods:"
    )

    table = doc.add_table(rows=3, cols=3)
    table.style = 'Table Grid'

    headers = table.rows[0].cells
    headers[0].text = 'Method'
    headers[1].text = 'How it Works'
    headers[2].text = 'Best For'

    row1 = table.rows[1].cells
    row1[0].text = 'Dense (Semantic)'
    row1[1].text = 'Converts text to vectors, finds similar meanings'
    row1[2].text = '"heart attack" matches "myocardial infarction"'

    row2 = table.rows[2].cells
    row2[0].text = 'Sparse (BM25)'
    row2[1].text = 'Keyword matching with statistical scoring'
    row2[2].text = 'Exact drug names like "acetaminophen"'

    doc.add_paragraph()
    doc.add_paragraph("Location: src/retrieval/hybrid_retriever.py")

    # Step 2
    doc.add_heading('Step 2: Augmentation', level=3)
    doc.add_paragraph(
        "The retrieved information is added to the prompt sent to the AI. This gives the AI "
        "specific, accurate information to work with. The process includes:"
    )
    bullets = [
        "Reranking results to put the most relevant information first",
        "Filtering out duplicate or low-quality content",
        "Formatting the context in a way the AI can understand"
    ]
    for b in bullets:
        doc.add_paragraph(b, style='List Bullet')

    # Step 3
    doc.add_heading('Step 3: Generation', level=3)
    doc.add_paragraph(
        "The AI (Groq's Llama 3.3 model) generates a response using the retrieved information. "
        "It synthesizes the data into a clear, human-readable answer with proper citations."
    )

    doc.add_heading('The Complete Flow', level=2)

    flow = """
    User Query: "What are the side effects of metformin?"
                                |
                                v
    +-------------------------------------------------------+
    |  QUERY PROCESSING                                      |
    |  - Extract drug name: "metformin"                      |
    |  - Classify intent: "adverse_effects"                  |
    |  - Generate embedding (vector representation)          |
    +-------------------------------------------------------+
                                |
                                v
    +-------------------------------------------------------+
    |  HYBRID RETRIEVAL                                      |
    |  - Dense search: Find semantically similar content     |
    |  - Sparse search: Find exact "metformin" mentions      |
    |  - Combine results using Reciprocal Rank Fusion        |
    +-------------------------------------------------------+
                                |
                                v
    +-------------------------------------------------------+
    |  RERANKING & FILTERING                                 |
    |  - Rerank top results for relevance                    |
    |  - Remove duplicates                                   |
    |  - Select top 5-10 most relevant chunks                |
    +-------------------------------------------------------+
                                |
                                v
    +-------------------------------------------------------+
    |  GENERATION (LLM)                                      |
    |  - System prompt: "You are a medical information..."   |
    |  - Context: [Retrieved metformin information]          |
    |  - User query: "What are the side effects..."          |
    |  - Generate comprehensive answer with citations        |
    +-------------------------------------------------------+
                                |
                                v
    Final Answer with side effects, warnings, and sources
    """

    para = doc.add_paragraph()
    run = para.add_run(flow)
    run.font.name = 'Courier New'
    run.font.size = Pt(9)

    doc.add_page_break()

    # =========================================================================
    # 7. FRONTEND APPLICATION
    # =========================================================================
    doc.add_heading('7. Frontend Application', level=1)

    doc.add_heading('Technology Stack', level=2)

    table = doc.add_table(rows=6, cols=2)
    table.style = 'Table Grid'

    data = [
        ('Technology', 'Purpose'),
        ('React 18', 'UI library for building interactive components'),
        ('TypeScript', 'Type-safe JavaScript for fewer bugs'),
        ('Vite', 'Fast build tool and development server'),
        ('Tailwind CSS', 'Utility-first CSS framework for styling'),
        ('Lucide React', 'Beautiful icons for the interface'),
    ]

    for i, (tech, purpose) in enumerate(data):
        row = table.rows[i].cells
        row[0].text = tech
        row[1].text = purpose

    doc.add_paragraph()

    doc.add_heading('Main Components', level=2)

    components = [
        ("App.tsx", "The root component that orchestrates everything. Manages global state like "
         "sessions, messages, and connection status."),

        ("ChatContainer.tsx", "The main chat interface. Displays messages, handles scrolling, "
         "and shows loading states while waiting for responses."),

        ("ChatInput.tsx", "The input field where users type their questions. Includes a submit "
         "button and handles keyboard shortcuts (Enter to send)."),

        ("MessageBubble.tsx", "Renders individual messages with proper styling. User messages "
         "appear on the right, assistant responses on the left with citations."),

        ("Header.tsx", "The top navigation bar. Shows connection status (green = connected, "
         "red = disconnected) and health indicators."),

        ("Sidebar.tsx", "Session management panel. Create new sessions, view history, and "
         "access example queries."),

        ("WelcomeScreen.tsx", "The initial screen shown when no messages exist. Displays "
         "example queries and feature overview."),

        ("HelpModal.tsx", "A popup with usage instructions, disclaimers, and feature explanations."),
    ]

    for comp, desc in components:
        doc.add_heading(comp, level=3)
        doc.add_paragraph(f"Location: frontend/src/components/{comp}")
        doc.add_paragraph(desc)

    doc.add_heading('Custom Hooks', level=2)

    hooks = [
        ("useChat", "Manages all chat functionality: sending messages, receiving responses, "
         "session management, and error handling. This is the main hook used by the app."),

        ("useHealth", "Polls the backend health endpoint to check if the server is running. "
         "Updates the connection status indicator in the header."),
    ]

    for hook, desc in hooks:
        p = doc.add_paragraph()
        p.add_run(f"{hook}: ").bold = True
        p.add_run(desc)

    doc.add_heading('API Services', level=2)
    doc.add_paragraph("Location: frontend/src/services/api.ts")
    doc.add_paragraph(
        "This file contains all the functions that communicate with the backend:"
    )
    bullets = [
        "sendQuery(query, sessionId) - Send a question to the AI",
        "createSession() - Start a new chat session",
        "getSession(id) - Retrieve session information",
        "submitFeedback(queryId, helpful) - Submit user feedback",
        "checkHealth() - Check if the backend is running",
    ]
    for b in bullets:
        doc.add_paragraph(b, style='List Bullet')

    doc.add_page_break()

    # =========================================================================
    # 8. BACKEND API
    # =========================================================================
    doc.add_heading('8. Backend API', level=1)

    doc.add_heading('FastAPI Framework', level=2)
    doc.add_paragraph(
        "The backend is built with FastAPI, a modern Python web framework. It's fast, "
        "easy to use, and automatically generates API documentation."
    )

    doc.add_heading('API Endpoints', level=2)

    # Create endpoints table
    table = doc.add_table(rows=9, cols=4)
    table.style = 'Table Grid'

    headers = ['Method', 'Endpoint', 'Description', 'Example']
    for i, header in enumerate(headers):
        table.rows[0].cells[i].text = header

    endpoints = [
        ('GET', '/health', 'Full system health check', 'Returns status of all components'),
        ('GET', '/health/live', 'Liveness probe', 'Returns 200 if server is running'),
        ('GET', '/health/ready', 'Readiness probe', 'Returns 200 if ready for requests'),
        ('POST', '/query', 'Send a question', 'Body: {"query": "...", "session_id": "..."}'),
        ('POST', '/query/feedback', 'Submit feedback', 'Body: {"query_id": "...", "helpful": true}'),
        ('POST', '/sessions', 'Create new session', 'Returns new session ID'),
        ('GET', '/sessions/{id}', 'Get session details', 'Returns session info and history'),
        ('DELETE', '/sessions/{id}', 'Delete a session', 'Removes session and history'),
    ]

    for i, (method, endpoint, desc, example) in enumerate(endpoints, 1):
        row = table.rows[i].cells
        row[0].text = method
        row[1].text = endpoint
        row[2].text = desc
        row[3].text = example

    doc.add_paragraph()

    doc.add_heading('Request/Response Flow', level=2)
    doc.add_paragraph("Location: src/api/main.py")

    doc.add_paragraph("When a query comes in, here's what happens:")

    steps = [
        "Request arrives at /query endpoint",
        "Middleware logs the request and starts timing",
        "Request body is validated (Pydantic models)",
        "Dependencies are injected (retrieval service, LLM, etc.)",
        "Query is processed by the supervisor",
        "Response is formatted and returned",
        "Middleware logs completion time and status"
    ]

    for i, step in enumerate(steps, 1):
        doc.add_paragraph(f"{i}. {step}")

    doc.add_heading('Middleware', level=2)
    doc.add_paragraph(
        "Middleware intercepts all requests/responses to add common functionality:"
    )

    middleware = [
        ("RequestLoggingMiddleware", "Logs every request with timing, status, and details"),
        ("ErrorHandlingMiddleware", "Catches errors and returns proper error responses"),
        ("MetricsMiddleware", "Collects performance metrics for monitoring"),
        ("CORS Middleware", "Allows the frontend to communicate with the backend"),
    ]

    for name, desc in middleware:
        p = doc.add_paragraph()
        p.add_run(f"{name}: ").bold = True
        p.add_run(desc)

    doc.add_page_break()

    # =========================================================================
    # 9. DATABASE & STORAGE
    # =========================================================================
    doc.add_heading('9. Database & Storage', level=1)

    doc.add_heading('Pinecone Vector Database', level=2)
    doc.add_paragraph(
        "This project uses Pinecone, a cloud-hosted vector database. It stores medical information "
        "as vectors (numerical representations) for fast similarity search."
    )

    doc.add_heading('Why Pinecone?', level=3)
    bullets = [
        "Cloud-hosted: No need to manage infrastructure",
        "Scalable: Handles millions of vectors",
        "Fast: Millisecond search times",
        "Reliable: 99.9% uptime SLA",
        "Free tier: 100K vectors for free"
    ]
    for b in bullets:
        doc.add_paragraph(b, style='List Bullet')

    doc.add_heading('Data Structure', level=2)
    doc.add_paragraph("Location: src/vectorstore/pinecone_store.py")
    doc.add_paragraph("Each record in Pinecone contains:")

    table = doc.add_table(rows=11, cols=3)
    table.style = 'Table Grid'

    headers = ['Field', 'Type', 'Description']
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h

    fields = [
        ('id', 'String', 'Unique chunk identifier'),
        ('values', 'Float[]', '384-dimensional embedding vector'),
        ('document_id', 'String', 'Parent document ID'),
        ('content', 'String', 'The actual text (truncated to 1000 chars)'),
        ('chunk_index', 'Integer', 'Position in original document'),
        ('source_name', 'String', 'Data source (OpenFDA, DailyMed)'),
        ('source_url', 'String', 'Original URL'),
        ('section_name', 'String', 'Document section (warnings, dosage, etc.)'),
        ('drug_names', 'String[]', 'Medications mentioned'),
        ('document_type', 'String', 'Type of document (label, article, etc.)'),
    ]

    for i, (field, ftype, desc) in enumerate(fields, 1):
        row = table.rows[i].cells
        row[0].text = field
        row[1].text = ftype
        row[2].text = desc

    doc.add_paragraph()

    doc.add_heading('Current Database Statistics', level=2)
    doc.add_paragraph(
        "The database currently contains approximately 3,118 vectors covering 280+ medications "
        "across all major therapeutic categories including:"
    )

    categories = [
        "Cardiovascular medications (blood pressure, cholesterol, heart)",
        "Diabetes medications (insulin, metformin, etc.)",
        "Antibiotics and antivirals",
        "Pain medications and anti-inflammatories",
        "Psychiatric medications (antidepressants, antipsychotics)",
        "Oncology medications",
        "Respiratory medications",
        "Gastrointestinal medications",
        "And many more..."
    ]
    for cat in categories:
        doc.add_paragraph(cat, style='List Bullet')

    doc.add_page_break()

    # =========================================================================
    # 10. DATA INGESTION
    # =========================================================================
    doc.add_heading('10. Data Ingestion', level=1)

    doc.add_heading('What is Data Ingestion?', level=2)
    doc.add_paragraph(
        "Data ingestion is the process of collecting medical information from various sources, "
        "processing it, and storing it in the vector database. This is how the system 'learns' "
        "about medications."
    )

    doc.add_heading('Data Sources', level=2)

    sources = [
        ("OpenFDA", "https://api.fda.gov",
         "Official FDA drug labels, adverse events, and recalls. The primary source of medication information."),
        ("DailyMed", "https://dailymed.nlm.nih.gov",
         "National Library of Medicine's database of FDA-approved drug labels."),
    ]

    for name, url, desc in sources:
        doc.add_heading(name, level=3)
        doc.add_paragraph(f"URL: {url}")
        doc.add_paragraph(desc)

    doc.add_heading('The Ingestion Pipeline', level=2)
    doc.add_paragraph("Location: src/ingestion/pipeline.py")

    steps = [
        ("1. Fetch Data", "Download drug information from APIs (OpenFDA, DailyMed). "
         "The system fetches drug labels containing indications, warnings, dosage, etc."),

        ("2. Parse Documents", "Extract text from various formats (JSON, HTML, PDF, XML). "
         "Different parsers handle different document types."),

        ("3. Extract Metadata", "Identify important information: drug names, sections, "
         "source, document type, etc."),

        ("4. Chunk Documents", "Split large documents into smaller pieces (512 tokens each). "
         "This improves retrieval accuracy."),

        ("5. Generate Embeddings", "Convert text chunks to vectors using sentence-transformers. "
         "Each chunk becomes a 384-dimensional vector."),

        ("6. Store in Database", "Upload vectors to Pinecone with metadata. "
         "Now the information is searchable."),
    ]

    for step, desc in steps:
        doc.add_heading(step, level=3)
        doc.add_paragraph(desc)

    doc.add_heading('Running Ingestion', level=2)
    doc.add_paragraph("To add new drugs to the database, run:")

    code = """
# Using the ingestion script
python scripts/ingest_drugs.py --drugs "aspirin,ibuprofen,metformin"

# Or using Make
make ingest-sample
    """
    para = doc.add_paragraph()
    run = para.add_run(code)
    run.font.name = 'Courier New'
    run.font.size = Pt(10)

    doc.add_page_break()

    # =========================================================================
    # 11. SAFETY FEATURES
    # =========================================================================
    doc.add_heading('11. Safety Features (Guardrails)', level=1)

    doc.add_paragraph(
        "Medical information is sensitive. The system includes multiple safety features "
        "to protect users and ensure responsible AI behavior."
    )

    doc.add_heading('Input Guardrails', level=2)
    doc.add_paragraph("Location: src/guardrails/input.py")
    doc.add_paragraph("These protect the system from inappropriate or dangerous input:")

    features = [
        ("PII Detection", "Identifies personal information like names, emails, SSNs, medical record numbers. "
         "This information is redacted to protect privacy."),
        ("Injection Prevention", "Blocks attempts to manipulate the AI through prompt injection attacks."),
        ("Length Validation", "Ensures queries aren't too long (max 10,000 characters)."),
        ("Content Filtering", "Flags inappropriate or off-topic requests."),
    ]

    for name, desc in features:
        p = doc.add_paragraph()
        p.add_run(f"{name}: ").bold = True
        p.add_run(desc)

    doc.add_heading('Output Guardrails', level=2)
    doc.add_paragraph("Location: src/guardrails/output.py")
    doc.add_paragraph("These ensure responses are safe and appropriate:")

    features = [
        ("Medical Disclaimers", "Automatically adds disclaimers reminding users to consult healthcare providers."),
        ("Content Filtering", "Removes potentially harmful or inappropriate content."),
        ("Response Validation", "Ensures responses are complete and properly formatted."),
    ]

    for name, desc in features:
        p = doc.add_paragraph()
        p.add_run(f"{name}: ").bold = True
        p.add_run(desc)

    doc.add_heading('Medical Guardrails', level=2)
    doc.add_paragraph("Location: src/guardrails/medical.py")
    doc.add_paragraph("Specialized medical safety checks:")

    features = [
        ("Emergency Detection", "Identifies emergency situations and advises seeking immediate help."),
        ("Risk Assessment", "Classifies responses by risk level (LOW, MEDIUM, HIGH, CRITICAL)."),
        ("Black Box Warnings", "Highlights serious FDA warnings prominently."),
        ("Contraindication Alerts", "Warns about dangerous drug combinations or conditions."),
    ]

    for name, desc in features:
        p = doc.add_paragraph()
        p.add_run(f"{name}: ").bold = True
        p.add_run(desc)

    doc.add_heading('Example Disclaimer', level=2)
    disclaimer = """
"DISCLAIMER: This information is for educational purposes only and is not
intended to replace professional medical advice. Always consult a healthcare
provider before making any changes to your medication regimen."
    """
    para = doc.add_paragraph()
    run = para.add_run(disclaimer)
    run.font.italic = True

    doc.add_page_break()

    # =========================================================================
    # 12. CONFIGURATION
    # =========================================================================
    doc.add_heading('12. Configuration', level=1)

    doc.add_heading('Environment Variables', level=2)
    doc.add_paragraph(
        "The application is configured using environment variables. Create a .env file "
        "in the project root with these values:"
    )

    # Create config table
    table = doc.add_table(rows=16, cols=3)
    table.style = 'Table Grid'

    headers = ['Variable', 'Description', 'Example']
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h

    configs = [
        ('GROQ_API_KEY', 'Your Groq API key', 'gsk_xxxx...'),
        ('PINECONE_API_KEY', 'Your Pinecone API key', 'xxxxxxxx-xxxx-xxxx'),
        ('PINECONE_INDEX_NAME', 'Pinecone index name', 'medical-docs'),
        ('PINECONE_ENVIRONMENT', 'Pinecone region', 'us-east-1'),
        ('LLM_MODEL_MAIN', 'Main LLM model', 'llama-3.3-70b-versatile'),
        ('LLM_TEMPERATURE', 'Response randomness', '0.1'),
        ('EMBEDDING_MODEL', 'Embedding model', 'all-MiniLM-L6-v2'),
        ('EMBEDDING_DIMENSION', 'Vector dimension', '384'),
        ('CHUNK_SIZE', 'Document chunk size', '512'),
        ('CHUNK_OVERLAP', 'Overlap between chunks', '50'),
        ('RETRIEVAL_TOP_K', 'Results to retrieve', '10'),
        ('ENABLE_RERANKING', 'Use reranking', 'true'),
        ('DEBUG', 'Debug mode', 'false'),
        ('LOG_LEVEL', 'Logging level', 'INFO'),
        ('ENVIRONMENT', 'Environment name', 'development'),
    ]

    for i, (var, desc, example) in enumerate(configs, 1):
        row = table.rows[i].cells
        row[0].text = var
        row[1].text = desc
        row[2].text = example

    doc.add_paragraph()

    doc.add_heading('Getting API Keys', level=2)

    doc.add_heading('Groq API Key', level=3)
    doc.add_paragraph("1. Go to https://console.groq.com")
    doc.add_paragraph("2. Create a free account")
    doc.add_paragraph("3. Navigate to API Keys section")
    doc.add_paragraph("4. Create a new API key and copy it")

    doc.add_heading('Pinecone API Key', level=3)
    doc.add_paragraph("1. Go to https://www.pinecone.io")
    doc.add_paragraph("2. Create a free account")
    doc.add_paragraph("3. Create a new project and index")
    doc.add_paragraph("4. Copy your API key from the console")

    doc.add_page_break()

    # =========================================================================
    # 13. HOW TO RUN THE PROJECT
    # =========================================================================
    doc.add_heading('13. How to Run the Project', level=1)

    doc.add_heading('Prerequisites', level=2)
    bullets = [
        "Python 3.11 or higher",
        "Node.js 18 or higher (for frontend)",
        "Git",
        "Groq API key (free)",
        "Pinecone API key (free)",
    ]
    for b in bullets:
        doc.add_paragraph(b, style='List Bullet')

    doc.add_heading('Step 1: Clone the Repository', level=2)
    code = """
git clone https://github.com/your-username/medical-intelligence.git
cd medical-intelligence
    """
    para = doc.add_paragraph()
    run = para.add_run(code)
    run.font.name = 'Courier New'
    run.font.size = Pt(10)

    doc.add_heading('Step 2: Set Up Environment Variables', level=2)
    code = """
# Copy the example file
cp .env.example .env

# Edit .env and add your API keys
# GROQ_API_KEY=your_groq_key
# PINECONE_API_KEY=your_pinecone_key
# PINECONE_INDEX_NAME=medical-docs
# PINECONE_ENVIRONMENT=us-east-1
    """
    para = doc.add_paragraph()
    run = para.add_run(code)
    run.font.name = 'Courier New'
    run.font.size = Pt(10)

    doc.add_heading('Step 3: Install Backend Dependencies', level=2)
    code = """
# Using pip
pip install -r requirements.txt

# Or using Poetry (recommended)
poetry install
    """
    para = doc.add_paragraph()
    run = para.add_run(code)
    run.font.name = 'Courier New'
    run.font.size = Pt(10)

    doc.add_heading('Step 4: Install Frontend Dependencies', level=2)
    code = """
cd frontend
npm install
cd ..
    """
    para = doc.add_paragraph()
    run = para.add_run(code)
    run.font.name = 'Courier New'
    run.font.size = Pt(10)

    doc.add_heading('Step 5: Start the Backend', level=2)
    code = """
# Start the FastAPI server
uvicorn src.api.main:app --reload --port 8000

# Or using Make
make run-api
    """
    para = doc.add_paragraph()
    run = para.add_run(code)
    run.font.name = 'Courier New'
    run.font.size = Pt(10)

    doc.add_heading('Step 6: Start the Frontend', level=2)
    code = """
cd frontend
npm run dev

# Frontend will be available at http://localhost:5173
    """
    para = doc.add_paragraph()
    run = para.add_run(code)
    run.font.name = 'Courier New'
    run.font.size = Pt(10)

    doc.add_heading('Step 7: Open in Browser', level=2)
    doc.add_paragraph("Open http://localhost:5173 in your web browser. You should see the chat interface!")

    doc.add_page_break()

    # =========================================================================
    # 14. DEPLOYMENT OPTIONS
    # =========================================================================
    doc.add_heading('14. Deployment Options', level=1)

    doc.add_heading('Option 1: Vercel (Frontend) + Render (Backend)', level=2)

    doc.add_heading('Deploy Frontend to Vercel', level=3)
    steps = [
        "Push your code to GitHub",
        "Go to vercel.com and sign in with GitHub",
        "Click 'Add New Project' and select your repository",
        "Set Root Directory to 'frontend'",
        "Add environment variable: VITE_API_URL = your_backend_url",
        "Click Deploy"
    ]
    for i, step in enumerate(steps, 1):
        doc.add_paragraph(f"{i}. {step}")

    doc.add_heading('Deploy Backend to Render', level=3)
    steps = [
        "Go to render.com and sign in with GitHub",
        "Click 'New' -> 'Web Service'",
        "Select your repository",
        "Configure: Runtime = Python 3, Build Command = pip install -r requirements-render.txt",
        "Add all environment variables (API keys, etc.)",
        "Click Create Web Service"
    ]
    for i, step in enumerate(steps, 1):
        doc.add_paragraph(f"{i}. {step}")

    doc.add_heading('Option 2: Hugging Face Spaces', level=2)
    doc.add_paragraph(
        "Hugging Face Spaces is ideal for ML applications because it has PyTorch pre-installed."
    )
    steps = [
        "Go to huggingface.co/spaces",
        "Create a new Space with Docker SDK",
        "Upload your code or connect to GitHub",
        "Add Secrets (API keys) in Settings",
        "The app will auto-deploy"
    ]
    for i, step in enumerate(steps, 1):
        doc.add_paragraph(f"{i}. {step}")

    doc.add_heading('Option 3: Docker (Self-hosted)', level=2)
    code = """
# Build and run with Docker Compose
docker-compose up --build

# This starts:
# - Backend API on port 8000
# - Frontend on port 80
# - All required services
    """
    para = doc.add_paragraph()
    run = para.add_run(code)
    run.font.name = 'Courier New'
    run.font.size = Pt(10)

    doc.add_page_break()

    # =========================================================================
    # 15. GLOSSARY
    # =========================================================================
    doc.add_heading('15. Glossary', level=1)

    doc.add_paragraph(
        "Quick reference for technical terms used in this project:"
    )

    glossary = [
        ("API", "Application Programming Interface - A way for software components to communicate."),
        ("Async/Await", "Python keywords for asynchronous programming - handling multiple operations without blocking."),
        ("BM25", "Best Matching 25 - A ranking algorithm for keyword-based search."),
        ("CORS", "Cross-Origin Resource Sharing - Security feature allowing frontend to call backend."),
        ("Embedding", "A numerical representation (vector) of text that captures its meaning."),
        ("Endpoint", "A specific URL path that accepts requests (e.g., /query, /health)."),
        ("FastAPI", "A modern Python web framework for building APIs."),
        ("Groq", "A company providing fast LLM inference through their API."),
        ("Guardrails", "Safety checks that validate input/output of the AI system."),
        ("Hybrid Search", "Combining semantic (meaning-based) and keyword search for better results."),
        ("LangGraph", "A framework for building multi-agent AI applications."),
        ("LLM", "Large Language Model - AI trained on massive text data (like GPT, Llama)."),
        ("Llama", "Meta's open-source large language model family."),
        ("Middleware", "Code that runs between receiving a request and sending a response."),
        ("NER", "Named Entity Recognition - Identifying specific entities (drug names, etc.) in text."),
        ("Pinecone", "A cloud vector database for similarity search."),
        ("Pydantic", "Python library for data validation using type hints."),
        ("RAG", "Retrieval Augmented Generation - Enhancing AI with retrieved information."),
        ("React", "A JavaScript library for building user interfaces."),
        ("Reranking", "Re-ordering search results for better relevance."),
        ("REST", "Representational State Transfer - A common API design pattern."),
        ("Semantic Search", "Finding results based on meaning rather than exact keywords."),
        ("Sentence Transformers", "Library for converting text to embeddings."),
        ("SSE", "Server-Sent Events - A way for servers to push updates to clients."),
        ("TypeScript", "JavaScript with static type checking for fewer bugs."),
        ("Uvicorn", "A fast Python web server for running FastAPI applications."),
        ("Vector", "A list of numbers representing text in high-dimensional space."),
        ("Vector Database", "A database optimized for storing and searching vectors."),
        ("Vite", "A fast build tool for modern web applications."),
        ("WebSocket", "A protocol for real-time, two-way communication between client and server."),
    ]

    for term, definition in glossary:
        p = doc.add_paragraph()
        p.add_run(f"{term}: ").bold = True
        p.add_run(definition)

    doc.add_page_break()

    # =========================================================================
    # APPENDIX
    # =========================================================================
    doc.add_heading('Appendix: Quick Reference Commands', level=1)

    doc.add_heading('Development Commands', level=2)

    commands = """
# Start backend server
uvicorn src.api.main:app --reload --port 8000

# Start frontend development server
cd frontend && npm run dev

# Run tests
pytest tests/

# Run with coverage
pytest --cov=src tests/

# Format code
black src/
isort src/

# Type checking
mypy src/
    """
    para = doc.add_paragraph()
    run = para.add_run(commands)
    run.font.name = 'Courier New'
    run.font.size = Pt(10)

    doc.add_heading('Docker Commands', level=2)

    commands = """
# Start all services
docker-compose up

# Start in background
docker-compose up -d

# Stop all services
docker-compose down

# View logs
docker-compose logs -f

# Rebuild containers
docker-compose up --build
    """
    para = doc.add_paragraph()
    run = para.add_run(commands)
    run.font.name = 'Courier New'
    run.font.size = Pt(10)

    doc.add_heading('Data Ingestion Commands', level=2)

    commands = """
# Ingest specific drugs
python scripts/ingest_drugs.py --drugs "aspirin,ibuprofen"

# Ingest from OpenFDA
python scripts/ingest_drugs.py --source openfda --limit 100

# Check database status
python scripts/ask.py --query "What drugs are in the database?"
    """
    para = doc.add_paragraph()
    run = para.add_run(commands)
    run.font.name = 'Courier New'
    run.font.size = Pt(10)

    # Save document
    output_path = '/Users/sachinkrupaluke/Downloads/medical-intelligence/Medical_Intelligence_Project_Report.docx'
    doc.save(output_path)
    print(f"Report saved to: {output_path}")
    return output_path


if __name__ == "__main__":
    create_report()
