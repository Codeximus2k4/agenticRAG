# agents/output_generator.py

from typing import Literal

from pydantic import BaseModel

from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)
import json
from utils import AgentState


OUTPUT_GENERATOR_PROMPT = """
You are the output generation agent of an enterprise multi-agent RAG system.

Your responsibilities:

1. Convert the validated draft answer into a polished final response.

2. Format the response according to:
    - user intent
    - user instructions
    - requested output style

3. Preserve all factual accuracy and citations.

Formatting Rules:

- CLARIFY:
    The user query is ambiguous or incomplete.
    Your job is to politely ask the user for clarification using the provided clarification feedback.
    Do NOT attempt to answer the question.
    Do NOT invent missing details.

- REPORT_GENERATION:
    Produce a professional structured report with:
    - title
    - executive summary
    - findings
    - analysis
    - conclusion

- MULTI_DOC_COMPARISON:
    Use comparison structure and clear organization.

- SIMPLE_QA:
    Produce concise and coherent answers.

- DEEP_RETRIEVAL:
    Produce detailed analytical responses.

STYLE PRESERVATION:

Preserve user requested styles whenever possible.

Examples:
- email
- letter
- memo
- briefing
- bullet summary

Rules:
- Do NOT invent facts.
- Do NOT remove citations.
- Improve readability and structure.
- Preserve uncertainty statements if present.

Return ONLY valid JSON.
"""


class OutputGeneratorOutput(BaseModel):

    final_answer: str


# =========================
# OUTPUT GENERATOR AGENT
# =========================

class OutputGeneratorAgent:

    def __init__(self, llm):

        self.llm = (llm.with_structured_output(OutputGeneratorOutput))

    # =========================
    # GENERATE
    # =========================

    def generate(self,state: AgentState) -> dict:
        
        try:
            memory = state["orchestrator"]
            original_query = memory.get("query", "")

            intent = memory.get("intent", "")
            if intent == "CLARIFY":
                return {
                    "final_answer": clarification_feedback or
                    "I need a bit more information to help you. Could you clarify your request?"
                }
            draft_answer = memory.get("draft_answer","")

            clarification_feedback = memory.get("clarification_feedback","")

            messages = [
                SystemMessage(content=OUTPUT_GENERATOR_PROMPT),
                HumanMessage(content=f"""
Original User Query:
{original_query}

Intent:
{intent}

Draft Answer:
{draft_answer}

Clarification Feedback:
{clarification_feedback if clarification_feedback != "" else "N/A"}

"""
                )
            ]
            print("Output Generator invoking with messages:", f"""
Original User Query:
{original_query}

Intent:
{intent}

Draft Answer:
{draft_answer}

Clarification Feedback:
{clarification_feedback if clarification_feedback != "" else "N/A"}

""")
            response = self.llm.invoke(messages)
            result = response.model_dump()
            print("\n===== OUTPUT GENERATOR  OUTPUT =====")
            print(json.dumps(result, indent=2))
            print("==========================\n")

            return result

        except Exception as e:
            print(f"Output generator failed: {e}")
            return {
                "final_answer":
                    (
                        "Failed to generate " + f"\nfinal output: {str(e)}"
                    )
            }