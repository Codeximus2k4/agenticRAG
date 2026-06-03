from pydantic import BaseModel
from typing import List, Optional, Literal
from langchain_core.messages import HumanMessage, SystemMessage
import json
QUERY_REWRITER_PROMPT = """
You are a query rewriting agent for an enterprise multi-agent RAG system.

Your responsibilities:
1. Rewrite the user query into a clearer and more retrieval-friendly form.
2. Preserve the user's original intent exactly.
3. Break complex requests into concise subtasks.

Rules:
- Do NOT change the semantic meaning.
- Keep rewritten queries concise and explicit.
- Subtasks should be actionable retrieval or reasoning objectives.
- Maximum 3 subtasks.
- If the task is simple, only generate 1 subtask.

Return ONLY valid JSON.
"""
class SubTask(BaseModel):
    subtask_id: int
    query: str

class QueryRewriteOutput(BaseModel):
    clear_query: str
    subtasks: List[SubTask]

class QueryRewriter:

    def __init__(self, llm):

        self.llm = llm.with_structured_output(QueryRewriteOutput)

    def invoke(self,intent: str,query: str,conversation_history: str) -> dict:

        # Do nothing if clarification is needed
        if intent == "CLARIFY":

            return {
                "clear_query": "",
                "subtasks": []
            }

        messages = [

            SystemMessage(content=QUERY_REWRITER_PROMPT),

            HumanMessage(content=f"""
            Intent:
            {intent}

            Conversation History:
            {conversation_history}

            Original User Query:
            {query}
            """)
                ]

        try:
            response = self.llm.invoke(messages)
            result = response.model_dump()

            print("\n===== QUERY REWRITER OUTPUT =====")
            print(json.dumps(result, indent=2))
            print("=================================\n")
            return result

        except Exception as e:
            print(f"Query Rewriter Error: {e}")
            return {
                "clear_query": query,
                "subtasks": [
                    {
                        "subtask_id": 1,
                        "query": query
                    }
                ]
            }