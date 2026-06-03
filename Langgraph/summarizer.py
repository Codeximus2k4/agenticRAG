# agents/summarizer.py

import os

from langchain_core.messages import SystemMessage,HumanMessage,BaseMessage, AIMessage

from typing import List

SUMMARY_PROMPT = """
You are the memory summarization agent of an enterprise multi-agent RAG system.

Your job:
1. Compress long conversation history into concise memory.
2. Preserve important user goals, constraints, decisions, and unresolved tasks.
3. Preserve important enterprise context and reasoning progress.
4. Remove redundancy, repetition, and unimportant chatter.

Rules:
- Keep summaries factual and concise.
- Do NOT invent information.
- Preserve unresolved questions/tasks.
- Preserve important validation failures or reasoning outcomes.
- Focus on long-term conversational memory usefulness.

Return ONLY the summary text.
"""

KEEP_LAST_N = os.getenv("KEEP_LAST_N", 3)


class SummarizerAgent:

    def __init__(self, llm):
        self.llm = llm
    # =========================
    # FORMAT MESSAGES
    # =========================
    def format_messages(self,messages: List[BaseMessage]) -> str:

        filtered_messages = [msg for msg in messages if isinstance(msg, (HumanMessage, AIMessage))
]
        formatted = ""
        for msg in filtered_messages:
            formatted += (
    f"{msg.type.upper()}:\n"
    f"{msg.content}\n\n"
)
        return formatted

    # =========================
    # SUMMARIZE
    # =========================

    def summarize(self,messages: List[BaseMessage]) -> str:

        formatted_history = self.format_messages(messages)

        context = [

            SystemMessage(
                content=SUMMARY_PROMPT
            ),

            HumanMessage(
                content=f"""
Conversation History:

{formatted_history}
"""
            )
        ]

        try:
                response = self.llm.invoke(context)
                return str(response.content)
        except Exception as e:
            print(f"Summarizer failed: {e}")
            return formatted_history[:2000]

    # =========================
    # COMPRESS MEMORY
    # =========================

    def compress_messages(self,messages: List[BaseMessage]):
        # Nothing to summarize
        if len(messages) <= KEEP_LAST_N:
            print("\n===== SUMMARIZER OUTPUT (no changes) =====")
            print(messages)
            print("==========================\n")
            return messages
        old_messages = messages[:-KEEP_LAST_N]
        recent_messages = messages[-KEEP_LAST_N:]
        summary = self.summarize(old_messages)
        summarized_message = SystemMessage(
            content=f"""
Conversation Summary:

{summary}
"""
        )

        new_messages = [summarized_message] + recent_messages
        print("\n===== SUMMARIZER  OUTPUT =====")
        print(new_messages)
        print("==========================\n")
        return new_messages