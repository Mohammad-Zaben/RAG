"""
Query Pipeline
Interactive chat interface for RAG system
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from step5_retriever import Retriever
from step6_generator import ResponseGenerator


class QueryPipeline:
    
    def __init__(self):
        self.retriever = Retriever()
        self.generator = ResponseGenerator()
    
    def process_query(self, query: str, top_k: int = 3) -> dict:
        
        # Retrieve documents
        retrieved_docs = self.retriever.search(query, top_k=top_k)
        
        if not retrieved_docs:
            return {
                'answer': "Sorry, I couldn't find relevant information to answer your question.",
                'sources': [],
                'query': query
            }
        
        # Generate response using LLM
        result = self.generator.generate_response_with_sources(query, retrieved_docs)
        
        return result
    
    def run_interactive(self) -> None:
        print("TechFlow Solutions - RAG Chat")
        print("Type 'exit' to quit\n")
        
        while True:
            try:
                user_input = input("You: ").strip()
                
                if user_input.lower() in ['exit', 'quit', 'q']:
                    print("Goodbye!")
                    break
                
                if not user_input:
                    continue
                
                result = self.process_query(user_input)
                print(f"\nAssistant: {result['answer']}\n")
                
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}\n")


def main():
    """Main entry point"""
    try:
        pipeline = QueryPipeline()
        pipeline.run_interactive()
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()