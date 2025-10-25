"""
Indexing Pipeline
Processes documents and stores them in vector database
"""

from step1_loader import DocumentLoader
from step2_processor import TextProcessor
from step3_embedder import Embedder
from step4_storage import VectorStore


class IndexingPipeline:
    
    def __init__(self):
        print("Initializing Indexing Pipeline...")
        
        # Initialize components
        self.loader = DocumentLoader()
        self.processor = TextProcessor()
        self.embedder = Embedder()
        self.storage = VectorStore()
        
        print("Pipeline ready")
    
    def run(self):
        """Run the complete indexing pipeline"""
        print("\n" + "="*60)
        print("INDEXING PIPELINE - START")
        print("="*60)
        
        # Step 1: Load documents
        print("\n[Step 1] Loading documents...")
        documents = self.loader.load_all_files()
        
        if not documents:
            print("No documents found. Exiting.")
            return
        
        print(f"Loaded {len(documents)} documents")
        
        # Step 2: Process and split
        print("\n[Step 2] Processing and splitting documents...")
        chunks = self.processor.process_documents(documents)
        print(f"Created {len(chunks)} chunks")
        
        # Step 3: Generate embeddings
        print("\n[Step 3] Generating embeddings...")
        chunks_with_embeddings = self.embedder.embed_chunks(chunks)
        print(f"Generated {len(chunks_with_embeddings)} embeddings")
        
        # Step 4: Store in vector database
        print("\n[Step 4] Storing in vector database...")
        self.storage.store_chunks(chunks_with_embeddings)
        
        print("\n" + "="*60)
        print("INDEXING PIPELINE - COMPLETED")
        print("="*60)
        
        # Summary
        stats = self.storage.get_stats()
        print(f"\nSummary:")
        print(f"  Documents loaded: {len(documents)}")
        print(f"  Chunks created: {len(chunks)}")
        print(f"  Embeddings generated: {len(chunks_with_embeddings)}")
        print(f"  Stored in database: {stats['total_documents']}")
        
        return chunks_with_embeddings


if __name__ == "__main__":
    pipeline = IndexingPipeline()
    pipeline.run()