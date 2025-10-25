import sys
from pathlib import Path

# Add the parent directory to Python path so imports work when running directly
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import google.generativeai as genai
from config.settings import GOOGLE_API_KEY, GOOGLE_EMBEDDING_MODEL
from config.settings import CHROMA_DB_PATH, COLLECTION_NAME, TOP_K_RESULTS
import chromadb
from typing import List, Dict


class Retriever:
    """Retrieve using Gemini embeddings"""
    
    def __init__(self):
        print("Initializing Retriever with Gemini...")
        
        # Configure Gemini
        genai.configure(api_key=GOOGLE_API_KEY)
        self.embedding_model = GOOGLE_EMBEDDING_MODEL
        
        # ChromaDB
        self.client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        self.collection = self.client.get_collection(name=COLLECTION_NAME)
        
        print(f"Retriever ready. Documents: {self.collection.count()}")
    
    def search(self, query: str, top_k: int = TOP_K_RESULTS) -> List[Dict]:
        """Search using Gemini embeddings"""
        
        print(f"Searching for: '{query}'")
        
        result = genai.embed_content(
            model=self.embedding_model,
            content=query,
            task_type="retrieval_query"
        )
        query_embedding = result['embedding']
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=['documents', 'metadatas', 'distances']
        )
        
        # Format results
        retrieved_docs = []
        for i in range(len(results['ids'][0])):
            distance = results['distances'][0][i]
            similarity = (2 - distance) / 2
            
            retrieved_docs.append({
                'text': results['documents'][0][i],
                'metadata': results['metadatas'][0][i],
                'similarity': similarity,
                'rank': i + 1
            })
        
        print(f"Found {len(retrieved_docs)} results")
        return retrieved_docs


if __name__ == "__main__":
    # Test the retriever
    retriever = Retriever()
    
    # Test queries
    questions = [
    "How much does express shipping cost?",
    "What is the free storage period?",
    "What fees apply when returning opened items?",
    "I need $2000 order in 2 days, what's cheapest?",
    "How long to claim insurance on damaged shipment?"
]
    
    for q in questions:
        print(f"\n{'='*60}")
        print(f"Question: {q}")
        print('='*60)
        
        results = retriever.search(q, top_k=3)
        
        for doc in results:
            print(f"\n[Rank {doc['rank']}] Similarity: {doc['similarity']:.3f}")
            print(f"Source: {doc['metadata']['filename']}")
            print(f"Text: {doc['text'][:150]}...")