from pathlib import Path
from llama_index.readers.file import PyMuPDFReader
from llama_index.core.node_parser import SentenceSplitter, SemanticSplitterNodeParser
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core.vector_stores.types import BasePydanticVectorStore
from llama_index.core.vector_stores import (
    VectorStoreQuery,
    VectorStoreQueryResult,
)
from typing import List, Any, Optional, Dict, Tuple, Any, List, cast
from llama_index.core.schema import TextNode, BaseNode
from llama_index.core.bridge.pydantic import Field
from llama_index.core.vector_stores import VectorStoreQuery
import os
import numpy as np
from llama_index.core import QueryBundle
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.query_engine import RetrieverQueryEngine

#generate embeddings for attachments
def generate_file_embeddings(fp,embed_model):
    """fp : path to the uploaded file in pdf format.
        Note: Only pdf document is supported at present."""
    
    #load the documents
    loader = PyMuPDFReader()
    documents = loader.load(file_path=fp)

    #parse into nodes
    node_parser = SentenceSplitter(chunk_size=256)
    nodes = node_parser.get_nodes_from_documents(documents)

    #Generate embeddings for each node
    #embed_model = OpenAIEmbedding()
    for node in nodes:
        node_embedding = embed_model.get_text_embedding(
            node.get_content(metadata_mode="all")
        )
        node.embedding = node_embedding

    return nodes

#generate task descripton embeddings
def generate_task_description_embeddings(task_description,embed_model):
    """task_description : task description for the survey generation task."""
    
    node = TextNode(text=task_description, id="task_description")

    #Generate embeddings for each node
    node_embedding = embed_model.get_text_embedding(node.get_content(metadata_mode="all")
        )
    node.embedding = node_embedding

    return node

#define in memory vector store to store file embeddings in memory
class BaseVectorStore(BasePydanticVectorStore):
    """Simple custom Vector Store.

    Stores documents in a simple in-memory dict.

    """

    stores_text: bool = True

    def get(self, text_id: str) -> List[float]:
        """Get embedding."""
        pass

    def add(
        self,
        nodes: List[BaseNode],
    ) -> List[str]:
        """Add nodes to index."""
        pass

    def delete(self, ref_doc_id: str, **delete_kwargs: Any) -> None:
        """
        Delete nodes using with ref_doc_id.

        Args:
            ref_doc_id (str): The doc_id of the document to delete.

        """
        pass

    def query(
        self,
        query: VectorStoreQuery,
        **kwargs: Any,
    ) -> VectorStoreQueryResult:
        """Get nodes for response."""
        pass

class VectorStore2(BaseVectorStore):
    """VectorStore2 (add/get/delete implemented)."""

    stores_text: bool = True
    node_dict: Dict[str, BaseNode] = Field(default_factory=dict)

    def get(self, text_id: str) -> List[float]:
        """Get embedding."""
        return self.node_dict[text_id]

    def add(
        self,
        nodes: List[BaseNode],
    ) -> List[str]:
        """Add nodes to index."""
        for node in nodes:
            self.node_dict[node.node_id] = node

    def delete(self, node_id: str, **delete_kwargs: Any) -> None:
        """
        Delete nodes using with node_id.

        Args:
            node_id: str

        """
        del self.node_dict[node_id]

class MemVectorStore(VectorStore2):
    """Implements semantic/dense search."""


    def client():
        return         
     
    def query(
        self,
        query1: VectorStoreQuery,
        **kwargs: Any,
    ) -> VectorStoreQueryResult:
        """Get nodes for response."""

        query_embedding = cast(List[float], query1.query_embedding)
        doc_embeddings = [n.embedding for n in self.node_dict.values()]
        doc_ids = [n.node_id for n in self.node_dict.values()]

        similarities, node_ids = get_top_k_embeddings(
            query_embedding,
            doc_embeddings,
            doc_ids,
            similarity_top_k1=query1.similarity_top_k
        )
        result_nodes = [self.node_dict[node_id] for node_id in node_ids]

        return VectorStoreQueryResult(
            nodes=result_nodes, similarities=similarities, ids=node_ids
        )

def get_top_k_embeddings(
    query_embedding: List[float],
    doc_embeddings: List[List[float]],
    doc_ids: List[str],
    similarity_top_k1: int = 5,
) -> Tuple[List[float], List]:
    """Get top nodes by similarity to the query."""
    # dimensions: D
    qembed_np = np.array(query_embedding)
    # dimensions: N x D
    dembed_np = np.array(doc_embeddings)
    # dimensions: N
    dproduct_arr = np.dot(dembed_np, qembed_np)
    # dimensions: N
    norm_arr = np.linalg.norm(qembed_np) * np.linalg.norm(
        dembed_np, axis=1, keepdims=False
    )
    # dimensions: N
    cos_sim_arr = dproduct_arr / norm_arr

    # now we have the N cosine similarities for each document
    # sort by top k cosine similarity, and return ids
    tups = []
    for i in range(len(doc_ids)):
        if cos_sim_arr[i] > 0.8:
            tups = [(cos_sim_arr[i], doc_ids[i])]
    #tups = [(cos_sim_arr[i], doc_ids[i]) for i in range(len(doc_ids))]
    sorted_tups = sorted(tups, key=lambda t: t[0], reverse=True)

    sorted_tups = sorted_tups[:similarity_top_k1]

    result_similarities = [s for s, _ in sorted_tups]
    result_ids = [n for _, n in sorted_tups]
    return result_similarities, result_ids   

class VectorStoreRetriever(BaseRetriever):
    """Retriever over a custom vector store."""

    def __init__(
        self,
        vector_store: MemVectorStore,
        embed_model: Any,
        query_mode: str = "default",
        similarity_top_k: int = 2,
    ) -> None:
        """Init params."""
        self._vector_store = vector_store
        self._embed_model = embed_model
        self._query_mode = query_mode
        self._similarity_top_k = similarity_top_k
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        """Retrieve."""
        if query_bundle.embedding is None:
            query_embedding = self._embed_model.get_query_embedding(
                query_bundle.query_str
            )
        else:
            query_embedding = query_bundle.embedding

        vector_store_query = VectorStoreQuery(
            query_embedding=query_embedding,
            similarity_top_k=self._similarity_top_k,
            mode=self._query_mode,
        )
        query_result = self._vector_store.query(vector_store_query)

        nodes_with_scores = []
        for index, node in enumerate(query_result.nodes):
            score: Optional[float] = None
            if query_result.similarities is not None:
                score = query_result.similarities[index]
            nodes_with_scores.append(NodeWithScore(node=node, score=score))

        return nodes_with_scores

def main():

    embed_model = OpenAIEmbedding()
    nodes = generate_file_embeddings("/Users/ram/Documents/BeeSurvey_Project/Bee Survey - Requirements Document.pdf",embed_model)

    vector_store = MemVectorStore()
    vector_store.add(nodes)

    query_str = "What should be the content of a pre-registration document?"

    #query_embedding = embed_model.get_query_embedding(query_str)

    # construct vector store query

    #query_mode = "default"
    # query_mode = "sparse"
    # query_mode = "hybrid"

    #vector_store_query = VectorStoreQuery(
    #    query_embedding=query_embedding, similarity_top_k=2, mode=query_mode
    #)

    # returns a VectorStoreQueryResult
    #query_result = vector_store.query(vector_store_query)
    #query_result

    retriever = VectorStoreRetriever(vector_store, embed_model, query_mode="default", similarity_top_k=2)    

    query_engine = RetrieverQueryEngine.from_args(retriever)

    response = query_engine.query(query_str)

    print(str(response))

if __name__ == "__main__":
    main()