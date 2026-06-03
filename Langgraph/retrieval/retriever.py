from typing import Optional, Literal
from .rank_bm25 import BM25Okapi
from langchain_core.tools import tool
from .vector_database import normalize_metadata
from sentence_transformers import CrossEncoder
from retrieval.vector_database import VectorDatabase
import os
FINAL_TOP_K = int(os.getenv("FINAL_TOP_K", 5))
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", 10))
class RetrieverAgent:
    def __init__(
        self,
        vector_database: VectorDatabase,
    ):

        self.vector_database = vector_database
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    # =========================
    # RETRIEVAL LOGIC
    # =========================
    def _load_fresh_state(self):
        """
        Always reload vector DB state.
        Prevents stale corpus issues.
        """
        vectorstore = self.vector_database.load_vector_database()
        documents = self.vector_database.get_all_documents()

        if not documents:
            return vectorstore,[] ,None

        corpus = [doc.page_content.split() for doc in documents]
        bm25 = BM25Okapi(corpus)

        return vectorstore, documents,bm25

    def dense_retrieve(self, query: str, filters: Optional[dict] = None ) -> list:
        try:
            docs = self.vectorstore.similarity_search(
                query=query,
                k=RETRIEVAL_TOP_K,
                filter=filters if filters else None
            )
            return docs or []
        except Exception as e:
            print(f"Dense retrieval failed: {e}")
            return []
    
    def sparse_retrieve(self, query: str, filters: Optional[dict]= None, bm25= None) -> list:


        if bm25 is None:
            return []
        tokenized_query = query.split()
        scores = bm25.get_scores(tokenized_query)
        ranked_indices = sorted(range(len(scores)),key=lambda i: scores[i],reverse=True)[:RETRIEVAL_TOP_K]
        docs = [self.documents[i] for i in ranked_indices]
        filtered_docs=[]
        if filters:
            for doc in docs:
                matches = all( doc.metadata.get(k) == v for k, v in filters.items())
                if matches:
                    filtered_docs.append(doc)
        else:
            filtered_docs =  docs
        return filtered_docs
    # =========================
    # TOOL
    # =========================

    def hybrid_retrieve(self,query: str,filters: Optional[dict] = None) -> list:
        vectorstore, documents,bm25 = self._load_fresh_state()
        self.documents = documents
        self.vectorstore = vectorstore
        dense_docs = self.dense_retrieve(
            query,
            filters
        )

        sparse_docs = self.sparse_retrieve(
            query,
            filters,
            bm25
        )

        # =========================
    # MERGE
    # =========================

        combined_docs = (
            dense_docs + sparse_docs
        )

        # =========================
        # DEDUPLICATE
        # =========================

        unique_docs = {}

        for doc in combined_docs:
            unique_docs[doc.page_content] = doc
        merged_docs = list(unique_docs.values())
        if not merged_docs :
            return []
        pairs = [[query, doc.page_content] for doc in merged_docs]
        try:
            scores = self.reranker.predict(pairs)

        except Exception as e:
            print(f"Reranking failed: {e}")
            return merged_docs[:FINAL_TOP_K]

        scored_docs = list(zip(merged_docs, scores))

        scored_docs.sort(key=lambda x: x[1],reverse=True)
        results = []

        for i, (doc, score) in enumerate( scored_docs[:FINAL_TOP_K]):
            results.append({
                "chunk_id": i,
                "content": doc.page_content,
                "metadata": doc.metadata,
                "rerank_score": float(score)
            })
        print("\n===== RETRIEVER OUTPUT =====")
        print(results)
        print("==========================\n")

        return results
                      
    def as_tool(self):

        retriever_agent = self

        @tool("retriever_tool")
        def retriever_tool(query: str,department: Optional[Literal["finance","legal","hr","operations"]] = None,
            document_type: Optional[Literal["annual_report","policy","contract"]] = None,
            year: Optional[int] = None
            ) -> list:
            """
            Retrieve relevant document chunks
            from the enterprise vector database.

            Optional metadata filters:
            - department
            - date
            - document_type
            """
            metadata = {}
            if department:
                metadata["department"] = department
            if document_type:
                metadata["document_type"] = document_type
            if year:
                metadata["year"] = year
            normalized = normalize_metadata(metadata)
            return retriever_agent.hybrid_retrieve(
                query=query,
                filters= normalized)

        return retriever_tool