from langgraph.graph import (
    StateGraph,
    START,
    END
)

from langgraph.prebuilt import ToolNode

from langchain_core.messages import HumanMessage, AIMessage

from utils import AgentState

# =========================
# AGENTS
# =========================

from planner import Planner
from query_rewriter import QueryRewriter
from retrieval.retriever import RetrieverAgent
from reasoner import ReasonerAgent
from validator import ValidatorAgent
from output_generator import (
    OutputGeneratorAgent
)
from summarizer import SummarizerAgent
from orchestrator import Orchestrator

from retrieval.vector_database import (
    VectorDatabase
)
import json

# =========================
# LLM
# =========================


def build_graph(llm):

 # =========================
    # VECTOR DATABASE
    # =========================

    vector_database = VectorDatabase()

    # =========================
    # AGENTS
    # =========================

    planner_agent = Planner(llm)

    query_rewriter_agent = (QueryRewriter(llm))

    retriever_agent = RetrieverAgent(vector_database=vector_database)

    reasoner_agent = ReasonerAgent(llm)

    validator_agent = ValidatorAgent(llm)

    output_generator_agent = (OutputGeneratorAgent(llm))

    # =========================
    # ORCHESTRATOR TOOLS
    # =========================

    orchestrator_tools = [
        retriever_agent.as_tool(),
        reasoner_agent.as_tool(),
        validator_agent.as_tool(),
    ]

    # =========================
    # ORCHESTRATOR
    # =========================

    orchestrator = Orchestrator(llm=llm.bind_tools( orchestrator_tools))

    # =========================
    # GRAPH
    # =========================

    # Tracing the graph
    def trace(node_name: str):
        print(f"\n🔷 [GRAPH] Entering: {node_name}\n")
    graph_builder = StateGraph(AgentState)

    def output_generator_node(state: AgentState):

        result = output_generator_agent.generate(state)
        final_answer = result["final_answer"]
        memory = state["orchestrator"]

        memory["completed_steps"].append("output_generator")
        # =========================
        # RETURN UPDATED STATE
        # =========================
        return {
            "messages": state["messages"] + [AIMessage(content=final_answer)],
            "orchestrator":memory
        }
    summarizer_agent = SummarizerAgent(llm)
    def summarizer_node(state: AgentState):
        trace("Summarizer")
        memory = state["orchestrator"]
        compressed_messages= summarizer_agent.compress_messages(state["messages"])
        memory["conversation_history_summarized"] = compressed_messages

        return {
            "messages": compressed_messages,
            "orchestrator": memory
        }
    def planner_node(state: AgentState):
        trace("Planner")
        user_query = (state["messages"][-1].content)
        conversation_history = ""
        for msg in state["messages"]:
            conversation_history += f"{msg.type}: {msg.content}\n"

        result = planner_agent.invoke(query = user_query, conversation_history = conversation_history)
        orchestrator_memory = state.get("orchestrator",{})
        orchestrator_memory["query"] = user_query
        orchestrator_memory["intent"] = result["intent"]
        orchestrator_memory["clarification_feedback"] = result["clarification_feedback"]
        orchestrator_memory.setdefault("completed_steps",[])
        return {"messages": state["messages"], "orchestrator":orchestrator_memory}

    # =========================================================
    # QUERY REWRITER NODE
    # =========================================================
    def query_rewriter_node(state: AgentState):
        trace("Query Rewriter")
        memory = state["orchestrator"]
        conversation_history = ""
        for msg in state["messages"]:
            conversation_history += f"{msg.type}: {msg.content}\n"
        if memory.get("intent") == "CLARIFY":
            return {"messages": state["messages"],"orchestrator": memory}
        

        result = query_rewriter_agent.invoke(query=memory["query"],intent=memory["intent"], conversation_history= conversation_history)

        memory["clear_query"] = result["clear_query"]
        memory["subtasks"] = result["subtasks"]

        return {"messages": state["messages"],"orchestrator": memory}

    # =========================================================
    # ORCHESTRATOR NODE
    # =========================================================

    def orchestrator_node(state: AgentState):
        trace("Orchestrator")
        return orchestrator.call(state)

    # =========================================================
    # TOOL NODE
    # =========================================================

    tool_node = ToolNode(orchestrator_tools)

    # =========================================================
    # ROUTERS
    # =========================================================
    def clarify_router(state: AgentState):
        memory = state.get("orchestrator",{})
        intent = memory.get("intent","")
        if "clarify" in intent.lower():
            return "output_generator"
        else:
            return "orchestrator"
    def summarizer_router(state:AgentState):
        if len(state["messages"])>5:
            return "summarize"
        return "back_to_orchestrator"
    def orchestrator_router(state: AgentState):
        last_message = state["messages"][-1]

        # =========================
        # TOOL CALL
        # =========================
        if not state['orchestrator'].get("validation_passed"):
            if hasattr(last_message,"tool_calls") and last_message.tool_calls:
                return "tools"
        

        # =========================
        # FINISH
        # =========================

        return "output_generator"

    # =========================================================
    # ADD NODES
    # =========================================================

    graph_builder.add_node(
        "planner",
        planner_node
    )

    graph_builder.add_node(
        "query_rewriter",
        query_rewriter_node
    )

    graph_builder.add_node(
        "orchestrator",
        orchestrator_node
    )

    graph_builder.add_node(
        "tools",
        tool_node
    )
    graph_builder.add_node(
        "summarizer",
        summarizer_node
    )
    graph_builder.add_node(
        "output_generator",
        output_generator_node
    )
    # =========================================================
    # EDGES
    # =========================================================

    graph_builder.add_edge(
        START,
        "planner"
    )

    graph_builder.add_edge(
        "planner",
        "query_rewriter"
    )

    graph_builder.add_edge(
        "summarizer",
        "orchestrator"
    )
    graph_builder.add_edge(
        "output_generator",
        END
    )

    graph_builder.add_conditional_edges(
        "orchestrator",
        orchestrator_router,
        {
            "tools":
                "tools",
            "output_generator":
                "output_generator"
        }
    )
    graph_builder.add_conditional_edges(
        "tools",
        summarizer_router,
        {
            "summarize": "summarizer",
            "back_to_orchestrator": "orchestrator"
        }
    )

    graph_builder.add_conditional_edges(
        "query_rewriter",
        clarify_router,
        {
            "orchestrator":
                "orchestrator",
            "output_generator":
                "output_generator"
        }
    )
    

    # =========================================================
    # COMPILE
    # =========================================================

    graph = graph_builder.compile()

    return graph