from typing import List, Dict
import chromadb
from config.settings import CHROMA_DB_PATH, COLLECTION_NAME


class VectorStore:
    """Store and retrieve embeddings using ChromaDB"""
    
    def __init__(self, db_path: str = CHROMA_DB_PATH, collection_name: str = COLLECTION_NAME):
        print(f"Initializing Vector Store at: {db_path}")
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(path=db_path)
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "RAG document embeddings"}
        )
        
        print(f"Collection '{collection_name}' ready")
        print(f"Current documents in collection: {self.collection.count()}")
    
    def store_chunks(self, chunks: List[Dict]) -> None:
        """Store chunks with their embeddings in the database"""
        if not chunks:
            print("No chunks to store")
            return
        
        print(f"Storing {len(chunks)} chunks...")
        
        # Prepare data for ChromaDB
        ids = []
        embeddings = []
        documents = []
        metadatas = []
        
        for i, chunk in enumerate(chunks):
            # Generate unique ID
            chunk_id = f"{chunk.get('filename', 'unknown')}_{chunk.get('chunk_id', i)}"
            ids.append(chunk_id)
            
            # Extract embedding
            embeddings.append(chunk['embedding'].tolist())
            
            # Store the text
            documents.append(chunk['text'])
            
            # Store metadata
            metadatas.append({
                'source': chunk.get('source', ''),
                'filename': chunk.get('filename', ''),
                'chunk_id': chunk.get('chunk_id', i),
                'total_chunks': chunk.get('total_chunks', 0)
            })
        
        # Add to ChromaDB
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )
        
        print(f"Successfully stored {len(chunks)} chunks")
        print(f"Total documents in collection: {self.collection.count()}")
    
    def get_stats(self) -> Dict:
        """Get statistics about the vector store"""
        count = self.collection.count()
        return {
            'total_documents': count,
            'collection_name': self.collection.name
        }
    
    def clear_collection(self) -> None:
        """Clear all data from the collection"""
        print(f"Clearing collection '{self.collection.name}'...")
        self.client.delete_collection(name=self.collection.name)
        self.collection = self.client.create_collection(
            name=COLLECTION_NAME,
            metadata={"description": "RAG document embeddings"}
        )
        print("Collection cleared")


if __name__ == "__main__":
    from step1_loader import DocumentLoader
    from step2_processor import TextProcessor
    from step3_embedder import Embedder
    
    # Load, process, and embed documents
    loader = DocumentLoader()
    documents = loader.load_all_files()
    
    if not documents:
        print("No documents found")
        exit()
    
    processor = TextProcessor()
    chunks = processor.process_documents(documents)
    
    embedder = Embedder()
    chunks_with_embeddings = embedder.embed_chunks(chunks)
    
    # Store in vector database
    store = VectorStore()
    store.store_chunks(chunks_with_embeddings)
    
    # Show stats
    stats = store.get_stats()
    print(f"\nVector Store Stats:")
    print(f"  Collection: {stats['collection_name']}")
    print(f"  Total documents: {stats['total_documents']}")