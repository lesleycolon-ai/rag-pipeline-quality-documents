"""Load a PDF, split it into chunks and retrieve with vector search, BM25 and a reranker."""
import os

# The BM25 library starts JAX if it is installed, and JAX reserves 75% of GPU memory. Keep it on the CPU.
os.environ["JAX_PLATFORMS"] = "cpu"

import fitz
from llama_index.core import Document, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.retrievers.bm25 import BM25Retriever
from sentence_transformers import CrossEncoder

PDF = "sample_document.pdf"
EMBEDDERS = {
    "MiniLM": "sentence-transformers/all-MiniLM-L6-v2",
    "BGE-small": "BAAI/bge-small-en-v1.5",
    "E5-small": "intfloat/e5-small-v2",
}
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# question -> strings that must all appear for the context or answer to count as complete
QUESTIONS = {
    "What is the recommended storage temperature?": ["15 to 25"],
    "What is the shelf life?": ["24 months"],
    "What is the gamma irradiation range for the MixPath Manifold?": ["27.0", "45.0"],
    "What are the autoclave conditions?": ["123", "20"],
    "What is the pressure hold limit for the MicroDose Kit?": ["0.8 bar"],
    "Which visual and package checks does the MicroDose Kit pass?": ["kinks", "Seal intact"],
}


def load_nodes(chunk_size, overlap):
    docs = [Document(text=p.get_text(), metadata={"page": i + 1},
                     excluded_embed_metadata_keys=["page"], excluded_llm_metadata_keys=["page"])
            for i, p in enumerate(fitz.open(PDF))]
    return SentenceSplitter(chunk_size=chunk_size, chunk_overlap=overlap).get_nodes_from_documents(docs)


def embedder(name):
    prefix = {"query_instruction": "query: ", "text_instruction": "passage: "} if name == "E5-small" else {}
    return HuggingFaceEmbedding(model_name=EMBEDDERS[name], **prefix)


class Retriever:
    def __init__(self, nodes, embed_name="BGE-small"):
        self.nodes = nodes
        self.index = VectorStoreIndex(nodes, embed_model=embedder(embed_name))
        self.reranker = None

    def vector(self, question, top_k):
        return self.index.as_retriever(similarity_top_k=top_k).retrieve(question)

    def hybrid(self, question, top_k):
        """Merge vector and keyword results with reciprocal rank fusion."""
        bm25 = BM25Retriever.from_defaults(nodes=self.nodes, similarity_top_k=min(top_k, len(self.nodes)))
        scores, found = {}, {}
        for results in (self.vector(question, top_k), bm25.retrieve(question)):
            for rank, r in enumerate(results):
                scores[r.node.node_id] = scores.get(r.node.node_id, 0) + 1 / (60 + rank)
                found[r.node.node_id] = r
        return [found[i] for i in sorted(scores, key=scores.get, reverse=True)[:top_k]]

    def rerank(self, question, results, top_n):
        self.reranker = self.reranker or CrossEncoder(RERANKER)
        scores = self.reranker.predict([(question, r.node.get_content()) for r in results])
        return [r for _, r in sorted(zip(scores, results), key=lambda x: -x[0])][:top_n]


def context_of(results):
    return "\n---\n".join(r.node.get_content() for r in results)


def complete(text, expected):
    flat = " ".join(text.split()).lower()
    return all(e.lower() in flat for e in expected)
