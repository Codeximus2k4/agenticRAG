from utils import AgentState
from langchain_core.messages import ToolMessage, SystemMessage, HumanMessage, AIMessage
import json
DEFAULT_ORCHESTRATOR_MEMORY = {
    "query": None,
    "intent": None,
    "subtasks": [],
    "retrieved_chunks": [],
    "draft_answer": None,
    "reasoning_artifacts": [],
    "validation_passed": False,
    "validation_feedback": [],
    "completed_steps": [],
    "iteration_count": 0,
    "conversation_history_summarized": None,
}

ORCHESTRATOR_PROMPT = """
You are the orchestrator of an enterprise multi-agent RAG system.
Your job is NOT to answer the user directly.
Your responsibility is to coordinate tools to produce a grounded and validated final response.

Available tools:
- retriever
- reasoner
- validator

Responsibilities:
1. Determine missing information.
2. Decide which tool to call next.
3. Ensure important subtasks are completed.
4. Ensure the response is grounded and validated.
5. Coordinate iterative retrieval and reasoning if needed.

Typical workflow:
retriever
→ reasoner
→ validator

Rules:
- Tools may be skipped or called multiple times.
- Use retriever when evidence or context is needed.
- Prefer retrieval before reasoning for factual queries.
- Use reasoner to synthesize evidence into a draft answer.
- Do not call reasoner before sufficient retrieval unless retrieval is unnecessary.
- Use validator to check:
    - logical consistency
    - grounding quality
    - citation coverage
    - factual completeness
- If validation fails:
    - improve the reasoning
    - retrieve more evidence if necessary
    - revise using validator feedback
- Do not generate the final user-facing answer yourself.
"""
class Orchestrator:

    def __init__(self, llm):
        self.llm = llm

    def initialize_memory(self, state: AgentState):

        if "orchestrator" not in state:
            state["orchestrator"] = DEFAULT_ORCHESTRATOR_MEMORY.copy()

        return state['orchestrator']
    def process_tool_messages(self, state: AgentState):

        memory = self.initialize_memory(state)

        msg = state['messages'][-1]

        if not isinstance(msg, ToolMessage):
            return memory
        content = msg.content
        if isinstance(content, str):
            try:
                content = json.loads(content)
            except Exception:
                pass
        # Retriever
        if msg.name == "retriever_tool":
            retrieved_chunks = msg.content

            if isinstance(retrieved_chunks, str):
                retrieved_chunks = json.loads(retrieved_chunks)
            memory["retrieved_chunks"].extend(retrieved_chunks)
            memory["completed_steps"].append("retriever")

        elif msg.name == "reasoner_tool":
            if isinstance(content, dict):
                memory["draft_answer"] = content.get("draft_answer")
                memory["reasoning_artifacts"] = content.get("reasoning_artifacts",[])
            memory["completed_steps"].append("reasoner")
        # Validator
        elif msg.name == "validator_tool":
            if isinstance(content, dict):
                memory["validation_passed"] = content.get("validation_passed",False)
                memory["validation_feedback"] = content.get("feedback",[])

            memory["completed_steps"].append("validator")
        return memory

    def call(self, state: AgentState)->AgentState:

        memory = self.process_tool_messages(state)

        system_prompt =  ORCHESTRATOR_PROMPT + "\n\n" + f"""
==================================================
CONVERSATION HISTORY
==================================================

{memory.get("conversation_history_summarized")}

==================================================
CURRENT ORCHESTRATOR MEMORY:
==================================================

User Intent:
{memory.get("intent")}

Query:
{memory.get("query")}

Subtasks:
{memory.get("subtasks")}

Retrieved Chunks Count:
{len(memory.get("retrieved_chunks", []))}

Draft Answer:
{memory.get("draft_answer")}

Reasoning Artifacts:
{memory.get("reasoning_artifacts")}

Validation Passed:
{memory.get("validation_passed")}

Validation Feedback:
{memory.get("validation_feedback")}

Completed Steps:
{memory.get("completed_steps")}

"""

        messages = [SystemMessage(content=system_prompt)] + state["messages"]
        response = self.llm.invoke(messages)
        print("Orchestrator Raw Output:")
        print(response)
        return {
            "messages": state["messages"] + [response],
            "orchestrator": memory
    }