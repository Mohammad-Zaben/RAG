from typing import List, Dict
import numpy as np
import google.generativeai as genai
from config.settings import GOOGLE_API_KEY, GOOGLE_EMBEDDING_MODEL

class Embedder:
    
    def __init__(self):
        print(f"Initializing Gemini Embeddings: {GOOGLE_EMBEDDING_MODEL}")
        genai.configure(api_key=GOOGLE_API_KEY)
        self.model = GOOGLE_EMBEDDING_MODEL
        print("Gemini client ready")
    
    def embed_text(self, text: str) -> np.ndarray:
        """Convert a single text to embedding"""
        result = genai.embed_content(
            model=self.model,
            content=text,
            task_type="retrieval_document"
        )
        return np.array(result['embedding'])
    
    def embed_texts(self, texts: List[str]) -> List[np.ndarray]:
        """Convert multiple texts to embeddings"""
        print(f"Generating embeddings for {len(texts)} texts using Gemini...")
        embeddings = []
        
        for text in texts:
            result = genai.embed_content(
                model=self.model,
                content=text,
                task_type="retrieval_document"
            )
            embeddings.append(np.array(result['embedding']))
        
        print(f"Generated {len(embeddings)} embeddings")
        return embeddings
    
    def embed_chunks(self, chunks: List[Dict[str, str]]) -> List[Dict]:
        """Generate embeddings for chunks"""
        texts = [chunk['text'] for chunk in chunks]
        embeddings = self.embed_texts(texts)
        
        for i, chunk in enumerate(chunks):
            chunk['embedding'] = embeddings[i]
        
        return chunks