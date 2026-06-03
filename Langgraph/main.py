# main.py
import copy
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
import traceback
import os
from graph import build_graph
from retrieval.vector_database import VectorDatabase
from orchestrator import DEFAULT_ORCHESTRATOR_MEMORY
from dotenv import load_dotenv
load_dotenv()
BASE_URL = os.getenv("LLM_BASE_URL")
API_KEY = os.getenv("LLM_API_KEY")
MODEL_NAME = os.getenv("LLM_MODEL_NAME")
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", 0.2))
db = VectorDatabase()

# ==========================================
# INITIALIZE LLM
# ==========================================

llm = ChatOpenAI(
    base_url=BASE_URL,
    api_key=API_KEY,
    model_name=MODEL_NAME,
    temperature=TEMPERATURE
)

# ==========================================
# BUILD GRAPH
# ==========================================

graph = build_graph(llm)


# ==========================================
# PERSISTENT STATE
# ==========================================


try:

    png_data = graph.get_graph().draw_mermaid_png()

    with open("graph.png", "wb") as f:
        f.write(png_data)

    print("Graph visualization saved as graph.png")

except Exception as e:

    print(f"Could not draw graph: {e}")

# ==========================================
# CHAT LOOP
# ==========================================

print("\nEnterprise Multi-Agent RAG System")
print("Type 'exit' or 'quit' to quit.\n")
print("Type (upload / switch / reset / exit) to interact with documents.\n")

while True:
    print("Command (upload / switch / reset / exit) or chat:")
    cmd = input("\nUser: ")

    if cmd.lower() == "exit":
        break

    elif cmd == "upload":
        path = input("PDF path: ")
        dept = input("department: ")
        document_type =  input("doc_type: ")
        year = input("year: ")
        db.add_pdf_document(
            pdf_path=path,
            metadata={"department": dept, "document_type": document_type, "year": year}
        )

    elif cmd == "switch":
        name = input("collection name: ")
        db.switch_collection(name)
    elif cmd == "create":
        name = input("new collection name: ")
        db.create_collection(name)

    elif cmd == "reset":
        confirm = input("ARE YOU SURE? (yes/no): ")
        if confirm == "yes":
            db.reset_database()
    else:
    # ==========================================
    # APPEND USER MESSAGE
    # ==========================================
        state = {
        "messages": [],
        "orchestrator": copy.deepcopy(DEFAULT_ORCHESTRATOR_MEMORY)
    }
        input_state = {
            "messages": state["messages"] + [HumanMessage(content=cmd)],
            "orchestrator": copy.deepcopy(DEFAULT_ORCHESTRATOR_MEMORY)
        }


        try:
            print("reach here")
            result = graph.invoke(input_state)
            print("reach here 2")
            state = {
                "messages": result["messages"],
                "orchestrator": copy.deepcopy(DEFAULT_ORCHESTRATOR_MEMORY)
            }
            # ==========================================
            # PRINT FINAL RESPONSE
            # ==========================================

            last_message = state["messages"][-1]

            print(f"\nAssistant: {last_message.content}\n")

        except Exception as e:
            print("\nSystem Error:")
            traceback.print_exc()