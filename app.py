"""
Medical Intelligence - Simple Gradio Chatbot
"""

import os
import gradio as gr
from groq import Groq

# Initialize Groq client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# System prompt for medical assistant
SYSTEM_PROMPT = """You are Medical Intelligence, an AI-powered medical information assistant.

You provide accurate, evidence-based information about:
- Medications and their uses
- Drug interactions and safety
- Side effects and warnings
- Dosage guidance

IMPORTANT RULES:
1. Always cite FDA or medical sources when possible
2. Include relevant warnings and contraindications
3. Recommend consulting a healthcare provider for personal medical decisions
4. Never diagnose conditions or replace professional medical advice

Format responses clearly with sections when appropriate."""

def chat(message, history):
    """Process chat message using Groq."""

    # Build messages from history
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    for user_msg, assistant_msg in history:
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": assistant_msg})

    messages.append({"role": "user", "content": message})

    try:
        # Call Groq API
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=0.1,
            max_tokens=2048,
        )

        answer = response.choices[0].message.content

        # Add disclaimer
        answer += "\n\n---\n*Disclaimer: This is for educational purposes only. Consult a healthcare provider for medical advice.*"

        return answer

    except Exception as e:
        return f"Error: {str(e)}. Please check if GROQ_API_KEY is set in Space secrets."

# Create Gradio interface
demo = gr.ChatInterface(
    fn=chat,
    title="💊 Medical Intelligence",
    description="AI-powered medical information assistant. Ask about medications, interactions, side effects, and dosages.",
    examples=[
        "What are the side effects of metformin?",
        "Can I take ibuprofen with blood thinners?",
        "What is lisinopril used for?",
        "What are drug interactions of omeprazole?",
    ],
    theme=gr.themes.Soft(primary_hue="blue"),
)

if __name__ == "__main__":
    demo.launch()
