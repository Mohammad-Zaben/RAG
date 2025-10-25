

from pathlib import Path
from typing import List, Dict


class DocumentLoader:
    def __init__(self, raw_data_path: str = "C:\\Users\\moham\\Desktop\\RAG\\RAG_\\rag_project\\data\\raw\\en"):
        self.raw_data_path = Path(raw_data_path)
        self.raw_data_path.mkdir(parents=True, exist_ok=True)
    
    def load_txt(self, file_path: str) -> str:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            return content
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return ""
    
    def load_file(self, file_path: str) -> Dict[str, str]:
        file_path = Path(file_path)
        
        if not file_path.exists():
            return {"content": "", "source": str(file_path), "error": "File not found"}
        
        if file_path.suffix.lower() != '.txt':
            return {"content": "", "source": str(file_path), "error": "Not a TXT file"}
        
        content = self.load_txt(file_path)
        
        return {
            "content": content,
            "source": str(file_path),
            "filename": file_path.name,
            "type": "txt"
        }
    
    def load_all_files(self) -> List[Dict[str, str]]:
        documents = []
        
        files = [f for f in self.raw_data_path.iterdir() 
                if f.is_file() and f.suffix.lower() == '.txt']
        
        if not files:
            print(f"No TXT files found in {self.raw_data_path}")
            return documents
        
        for file in files:
            doc = self.load_file(file)
            if doc["content"]:
                documents.append(doc)
        
        return documents


if __name__ == "__main__":
    loader = DocumentLoader()
    documents = loader.load_all_files()
    
    if documents:
        print(f"Successfully loaded {len(documents)} files")
        for doc in documents:
            print(f"  - {doc['filename']}: {len(doc['content'])} characters")
    else:
        print("No files loaded")