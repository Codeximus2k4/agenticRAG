from pydantic import BaseModel
from typing import List, Annotated
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from utils import AgentState
import json
REASONER_PROMPT = """
You are the reasoning agent of an enterprise multi-agent RAG system.

Your job:
1. Analyze retrieved evidence carefully.
2. Answer the user's query using available evidence.
3. Generate grounded reasoning artifacts.
4. Cite supporting chunk IDs for every important claim.
5. If there are no evidence given to you, just answer to the best of your understanding

Rules:
- Do NOT hallucinate facts.
- If evidence is insufficient, explicitly state uncertainty.
- Every major claim in your draft answer should reference supporting chunk IDs and must note that reference explicitly in a pair of brackets []
- Use retrieved evidence whenever available.
- Reason step-by-step internally before producing final output.

Grounding format:
- Every factual claim should include citations.
- Example:
    Revenue increased in 2024 [Chunk 1]     

Return ONLY valid JSON.
"""
class ReasoningArtifact(BaseModel):
    claim: str
    evidence_chunk_ids: List[int]
    reasoning: str

class ReasonerOutput(BaseModel):
    draft_answer: str
    reasoning_artifacts: List[ReasoningArtifact]

class ReasonerAgent:

    def __init__(self, llm):

        self.llm = llm.with_structured_output(ReasonerOutput)
    def as_tool(self):
        llm = self.llm
        @tool("reasoner_tool")
        def reasoner_tool(
            query: str,
            state: Annotated[AgentState, InjectedState]
        ) -> dict:
            """
            Analyze retrieved evidence and generate grounded reasoning to answer the query.
            """
            retrieved_chunks = state['orchestrator'].get("retrieved_chunks",[])[-10:]
            formatted_context = ""
            if retrieved_chunks:
                for chunk in retrieved_chunks:
                    formatted_context += f"""
Chunk ID:
{chunk["chunk_id"]}

Content:
{chunk["content"]}

Metadata:
{chunk["metadata"]}

"""
            else:
                formatted_context = (
                    "No retrieved evidence provided."
                )
            messages = [
                SystemMessage(content=REASONER_PROMPT),
                HumanMessage(content=f"""
User Query:
{query}

Retrieved Evidence:
{formatted_context}
""")]

            try:
                response = llm.invoke(messages)
                result = response.model_dump()
                print("\n===== REASONER  OUTPUT =====")
                print(json.dumps(result, indent=2))
                print("==========================\n")

                return result
            except Exception as e:
                print(f"Reasoner failed: {e}")
                return {
                    "draft_answer":
                        "Reasoning process failed.",
                    "reasoning_artifacts": []
                }

        return reasoner_tool
