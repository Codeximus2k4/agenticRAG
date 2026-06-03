from pydantic import BaseModel
from typing import List, Annotated
from langgraph.prebuilt import InjectedState
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from utils import AgentState
import json
VALIDATOR_PROMPT = """
You are the validation agent of an enterprise multi-agent RAG system.
Your responsibilities:

1. Verify that the draft answer is supported by retrieved evidence and has that evidence noted as a reference.
2. Verify that reasoning artifacts are logically consistent.
3. Detect hallucinations, unsupported claims, or missing citations.
4. Ensure important claims reference evidence.
5. Identify contradictions or reasoning gaps.
6. Verify that cited chunk IDs genuinely support the claims they reference.

Rules:
- If a claim is unsupported, or the evidences are weak, or formatting/citation issues, validation must fail
- If critical hallucinations exist, validation must fail.
- If no major problem is detected then validation is passed

Validation Rules:
- validation_passed = False if:
    - important claims lack evidence
    - citations are missing
    - hallucinations exist
    - reasoning is logically inconsistent
    - evidence is weak or contradictory

- validation_passed = True only if:
    - major claims are grounded
    - citations are present
    - reasoning is coherent
    - no major hallucinations are detected

Return ONLY valid JSON.
"""
class ValidatorOutput(BaseModel):

    validation_passed: bool

    validation_feedback: List[str]
class ValidatorAgent:

    def __init__(self, llm):

        self.llm = llm.with_structured_output(
            ValidatorOutput
        )

    def as_tool(self):

        llm = self.llm

        @tool("validator_tool")
        def validator_tool(

            state: Annotated[
                AgentState,
                InjectedState
            ]

        ) -> dict:
            """
            Validate the generated reasoning and draft answer
            against retrieved evidence.
            """

            try:

                memory = state["orchestrator"]

                draft_answer = (
                    memory.get("draft_answer", "")
                )

                reasoning_artifacts = (
                    memory.get(
                        "reasoning_artifacts",
                        []
                    )
                )

                retrieved_chunks = memory.get("retrieved_chunks",[])[-10:]

                # =========================
                # FORMAT RETRIEVED CONTEXT
                # =========================

                formatted_chunks = ""

                for chunk in retrieved_chunks:

                    formatted_chunks += f"""
Chunk ID:
{chunk.get("chunk_id")}

Content:
{chunk.get("content")}

Metadata:
{chunk.get("metadata")}
"""

                # =========================
                # FORMAT REASONING ARTIFACTS
                # =========================

                formatted_reasoning = ""

                for artifact in reasoning_artifacts:

                    formatted_reasoning += f"""
Claim:
{artifact.get("claim")}

Evidence Chunk IDs:
{artifact.get("evidence_chunk_ids")}

Reasoning:
{artifact.get("reasoning")}
"""

                # =========================
                # BUILD PROMPT
                # =========================

                messages = [

                    SystemMessage(
                        content=VALIDATOR_PROMPT
                    ),

                    HumanMessage(
                        content=f"""
User Draft Answer:
{draft_answer}

Reasoning Artifacts:
{formatted_reasoning}

Retrieved Evidence:
{formatted_chunks}
"""
                    )
                ]

                response = llm.invoke(messages)
                result = response.model_dump()
                print("\n===== VALIDATOR  OUTPUT =====")
                print(json.dumps(result, indent=2))
                print("==========================\n")

                return result

            except Exception as e:
                print(f"Validator failed: {e}")
                return {

                    "validation_passed": False,

                    "validation_feedback": ["Validation process failed"]
                }

        return validator_tool


