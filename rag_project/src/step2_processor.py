import sys
from pathlib import Path
from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config.settings import CHUNK_SIZE, CHUNK_OVERLAP


class TextProcessor:    
    def __init__(self, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=[
                        "\n\n",           # فواصل كبيرة
                        "\n\n1) ", "\n\n2) ", "\n\n3) ", "\n\n4) ", "\n\n5) ", "\n\n6) ", "\n\n7) ",  # الأرقام
                        "\n",             # سطر جديد
                        ". ",             # نهاية جملة
                        " ",              # مسافة
                        ""                # حرف
                            ]
        )
    
    def process_document(self, document: Dict[str, str]) -> List[Dict[str, str]]:
        content = document.get('content', '')
        
        if not content:
            return []
        
        chunks = self.splitter.split_text(content)
        
        processed_chunks = []
        for i, chunk in enumerate(chunks):
            processed_chunks.append({
                'text': chunk,
                'chunk_id': i,
                'source': document.get('source', ''),
                'filename': document.get('filename', ''),
                'total_chunks': len(chunks)
            })
        
        return processed_chunks
    
    def process_documents(self, documents: List[Dict[str, str]]) -> List[Dict[str, str]]:
        all_chunks = []
        
        for doc in documents:
            chunks = self.process_document(doc)
            all_chunks.extend(chunks)
        print("chunks:", all_chunks)
        return all_chunks

