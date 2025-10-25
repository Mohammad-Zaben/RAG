"""
Step 6: Response Generator
Sends retrieved documents to LLM for intelligent response generation
"""

import sys
from pathlib import Path
from typing import List, Dict

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import google.generativeai as genai
from config.settings import (
    GOOGLE_API_KEY,
    LLM_MODELS,
    LLM_PROVIDER,
    LLM_TEMPERATURE,
    MAX_TOKENS
)


class ResponseGenerator:
    """Generate intelligent responses using LLM"""
    
    def __init__(self):
        print(f"Initializing Response Generator with {LLM_PROVIDER}...")
        
        if LLM_PROVIDER == "gemini":
            genai.configure(api_key=GOOGLE_API_KEY)
            self.model_name = LLM_MODELS.get("gemini", "gemini-2.5-flash")
            self.model = genai.GenerativeModel(self.model_name)
            print(f"✓ Gemini model '{self.model_name}' ready")
        else:
            raise ValueError(f"Unsupported LLM provider: {LLM_PROVIDER}")
    
    def format_context(self, retrieved_docs: List[Dict]) -> str:
        """Format retrieved documents as context for LLM"""
        context = "Here are relevant documents from our knowledge base:\n\n"
        
        for i, doc in enumerate(retrieved_docs, 1):
            context += f"--- Document {i} (from {doc['metadata']['filename']}) ---\n"
            context += doc['text']
            context += f"\n(Relevance: {doc['similarity']:.2%})\n\n"
        
        return context
    
    def generate_response(self, query: str, retrieved_docs: List[Dict]) -> str:
        """
        Generate response using LLM based on retrieved documents
        
        Args:
            query: User's question
            retrieved_docs: List of retrieved documents with metadata
            
        Returns:
            LLM-generated response
        """
        if not retrieved_docs:
            return "Sorry, I couldn't find relevant information to answer your question."
        
        # Format context from retrieved documents
        context = self.format_context(retrieved_docs)
        
        # Create prompt for LLM
        prompt = f"""You are a helpful assistant for TechFlow Solutions. 
Based on the following documents from our knowledge base, please answer the user's question clearly and accurately.

{context}

User's Question: {query}

Please provide a clear, concise, and helpful answer based on the documents above. 
If the documents don't contain the answer, say so clearly."""
        
        print(f"\n🤖 Sending to LLM...")
        
        try:
            # Generate response
            response = self.model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=LLM_TEMPERATURE,
                    max_output_tokens=MAX_TOKENS,
                )
            )
            
            answer = response.text
            print(f"✓ Response generated")
            return answer
            
        except Exception as e:
            print(f"✗ Error generating response: {e}")
            return f"Error generating response: {str(e)}"
    
    def generate_response_with_sources(self, query: str, retrieved_docs: List[Dict]) -> Dict:
        """
        Generate response and include source information
        
        Args:
            query: User's question
            retrieved_docs: List of retrieved documents
            
        Returns:
            Dictionary with answer and sources
        """
        answer = self.generate_response(query, retrieved_docs)
        
        sources = []
        for doc in retrieved_docs:
            sources.append({
                'filename': doc['metadata']['filename'],
                'similarity': doc['similarity'],
                'excerpt': doc['text'][:100] + "..."
            })
        
        return {
            'answer': answer,
            'sources': sources,
            'query': query
        }


if __name__ == "__main__":
    # Test the generator
    from step5_retriever import Retriever
    
    retriever = Retriever()
    generator = ResponseGenerator()
    
    # Test questions
    questions = [
        "How much does express shipping cost?",
        "What is the free storage period?",
        "What fees apply when returning opened items?",
        "I need $2000 order in 2 days, what's cheapest?",
        "How long to claim insurance on damaged shipment?"
    ]

    
    for q in questions:
        print(f"\n{'='*70}")
        print(f"Question: {q}")
        print('='*70)
        
        # Retrieve documents
        retrieved_docs = retriever.search(q, top_k=3)
        
        # Generate response
        result = generator.generate_response_with_sources(q, retrieved_docs)
        
        print(f"\n📝 Answer:")
        print(result['answer'])
        
        print(f"\n📚 Sources:")
        for i, source in enumerate(result['sources'], 1):
            print(f"  {i}. {source['filename']} (Relevance: {source['similarity']:.2%})")