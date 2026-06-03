from typing_extensions import TypedDict
from typing import List, Dict, Any
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage
class AgentState(TypedDict):
    # Conversation + tool interaction history
    messages: List[BaseMessage]
    orchestrator: Dict[str, Any]