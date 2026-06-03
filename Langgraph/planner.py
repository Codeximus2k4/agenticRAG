from typing import Literal
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv
from pydantic import BaseModel
import json


PLANNER_PROMPT = """
You are a planning agent for an enterprise multi-agent RAG system.

Your job is to:
1. Understand the user's true intent.
2. Classify the request into exactly ONE intent:
   - SIMPLE_QA
   - MULTI_DOC_COMPARISON
   - DEEP_RETRIEVAL
   - REPORT_GENERATION
   - CLARIFY
3. Give clarification feedback to the user if the intent is CLARIFY. Otherwise, the clarification feedback should be an empty string "".

Rules:
- If the request is ambiguous, choose CLARIFY.
- REPORT_GENERATION should be used when the user explicitly requests:
  reports, summaries, executive briefings, structured writeups.
- MULTI_DOC_COMPARISON requires comparing multiple entities/documents/versions.
- DEEP_RETRIEVAL requires broad or multi-hop investigation.
- SIMPLE_QA is for direct factual questions.

Return ONLY valid JSON.
"""

class PlannerOutput(BaseModel):
    intent: Literal[ "SIMPLE_QA", "MULTI_DOC_COMPARISON","DEEP_RETRIEVAL", "REPORT_GENERATION","CLARIFY"]
    clarification_feedback: str


class Planner:

    def __init__(self, llm):
        self.llm = llm.with_structured_output(PlannerOutput)

    def invoke(self,query: str,conversation_history: str) -> dict:

        messages = [
            SystemMessage(content=PLANNER_PROMPT),
            HumanMessage(content=f"""
Conversation History:
{conversation_history}

User Query:
{query}
""")]

        try:
            response = self.llm.invoke(messages)
            print("Planner Raw Output:")
            result = response.model_dump()
            print("\n===== PLANNER OUTPUT =====")
            print(json.dumps(result, indent=2))
            print("==========================\n")

            return result

        except Exception as e:
            print(f"Planner Error: {e}")
            return {
                "intent": "CLARIFY",
                "clarification_feedback":
                    "Could you clarify your request?",

            }



