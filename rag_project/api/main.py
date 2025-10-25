# FastAPI main file
from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def read_root():
    pass

@app.post("/query")
def query_documents():
    pass

@app.post("/upload")
def upload_document():
    pass