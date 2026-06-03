import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from dotenv import load_dotenv
load_dotenv()

# =========================
# CONFIG (ENV READY)
# =========================
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 200))
PERSIST_DIR = os.getenv("VECTOR_DB_PATH", "vector_store")
COLLECTION_NAME = os.getenv("VECTOR_COLLECTION", "stock_market")
class VectorDatabase:

    def __init__(
        self,
        embedding_model: str = EMBEDDING_MODEL,
        persist_directory: str = PERSIST_DIR,
        collection_name: str = COLLECTION_NAME,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP
    ):

        self.embedding_model = embedding_model
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # Initialize components
        self.embeddings = self._initialize_embeddings()
        self.text_splitter = self._initialize_text_splitter()


    def _initialize_embeddings(self):

        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL
        )

    def _initialize_text_splitter(self):

        return RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )

    def load_vector_database(self) -> Chroma:
        vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings,
            collection_name=self.collection_name
        )
        return vectorstore

    
    def create_vector_database(self,pdf_path: str, metadata: dict) -> Chroma:
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(
                f"PDF file not found: {pdf_path}"
            )
        # Load PDF
        loader = PyPDFLoader(pdf_path)

        documents = loader.load()

        # Add metadata , right now only doctype, department, year
        for doc in documents:
            doc.metadata.update({

                "source_file": pdf_path,

                **normalize_metadata(metadata)
            })

        # Split documents
        split_docs = self.text_splitter.split_documents(
            documents
        )
        # Create vector DB
        vectorstore = Chroma.from_documents(

            documents=split_docs,

            embedding=self.embeddings,

            persist_directory=self.persist_directory,

            collection_name=self.collection_name
        )

        return vectorstore
    
    def create_collection(self, collection_name: str):
        """
        Create empty collection (Chroma creates lazily)
        """
        self.collection_name = collection_name
        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings,
            collection_name=collection_name
        )
        print(f"Created collection: {collection_name}")
    def reset_database(self):
        """
        WARNING: deletes all stored vectors
        """
        import shutil

        if os.path.exists(self.persist_directory):
            shutil.rmtree(self.persist_directory)

        os.makedirs(self.persist_directory, exist_ok=True)

        self.vectorstore = self.load_vector_database()
        print("Vector database reset complete")

    def switch_collection(self, collection_name: str):
        """
        Switch active collection (no data loss)
        """
        self.collection_name = collection_name
        self.vectorstore = self.load_vector_database()
        print(f"Switched to collection: {collection_name}")

    def add_pdf_document(self,pdf_path: str, metadata :dict | None = None):
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        vectorstore = self.load_vector_database()

        # Load PDF
        loader = PyPDFLoader(pdf_path)

        documents = loader.load()

        # Add metadata
        for doc in documents:
            doc.metadata.update({

                "source_file": pdf_path,

                **normalize_metadata(metadata)
            })

        # Split documents
        split_docs = self.text_splitter.split_documents(
            documents
        )

        # Add to DB
        vectorstore.add_documents(split_docs)

        print(
            f"Added {len(split_docs)} chunks "
            f"from {pdf_path}"
        )

    # =========================
    # RETRIEVER
    # =========================

    def get_all_documents(self):

        collection = self.load_vector_database()

        data = collection.get()

        documents = []

        for content, metadata in zip(
            data["documents"],data["metadatas"]
        ):

            documents.append(Document(page_content=content,metadata=metadata))
        print(f"Pages loaded: {len(documents)}")
        return documents

def normalize_metadata(metadata: dict) -> dict:
    normalized = {}
    if "department" in metadata:

        department = metadata["department"].lower().strip()
        
        if department in ["finance","legal","hr","operations"]:
            normalized['department'] = department

    if "document_type" in metadata:
        doctype = metadata["document_type"].lower().strip()
        if doctype in ["annual_report","policy","contract"]:
            normalized['document_type'] = doctype

    if "year" in metadata:
        try:
            normalized["year"] = int(metadata["year"])
        except ValueError:
            pass

    return normalized