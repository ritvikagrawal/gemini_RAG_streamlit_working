# rag_builder.py - FINAL GEMINI + PINECONE VERSION (Structural Fix)

import os
import glob
import re
import time 
from typing import List, Dict

# Imports for reading environment variables
from dotenv import load_dotenv

# Imports for RAG pipeline components
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# OFFICIAL Pinecone Client 
from pinecone import Pinecone, ServerlessSpec


# --- Configuration ---
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Pinecone Credentials from .env
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENVIRONMENT = os.getenv("PINECONE_ENVIRONMENT")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")

# Constants
VECTOR_DIMENSION = 768 


# --- Utility Function for Cleaning Documents ---

def clean_document_content(documents: List[Document]) -> List[Document]:
    """Cleans document text by removing noise (headers, footers, URLs) 
       that can confuse the embedding model."""
    print("Cleaning document content (removing headers/footers/URLs)...")
    cleaned_documents = []
    
    for doc in documents:
        content = doc.page_content
        
        # 1. Strip Confluence/PDF Noise 
        content = re.sub(r'\d{2}/\d{2}/\d{4}, \d{2}:\d{2}.*Confluence\.pdf', '', content)
        content = re.sub(r'https?://\S+', '', content) # Remove general URLs
        
        # 2. Remove excessive whitespace/newlines
        content = re.sub(r'\n{2,}', '\n', content).strip()
        
        # 3. Skip if content is too short
        if len(content) < 100:
            continue
            
        # Create a new document object with the cleaned content
        cleaned_doc = Document(page_content=content, metadata=doc.metadata)
        cleaned_documents.append(cleaned_doc)
        
    print(f"Cleaned and retained {len(cleaned_documents)} chunks for indexing.")
    return cleaned_documents


# 1. Document Loading Function
def load_documents(docs_dir="docs") -> List[Document]:
    print(f"Loading documents from {docs_dir}...")
    documents = []
    
    for file_path in glob.glob(os.path.join(docs_dir, '**', '*.pdf'), recursive=True):
        try:
            loader = PyPDFLoader(file_path)
            documents.extend(loader.load())
        except Exception as e:
            print(f"  - ERROR loading PDF {os.path.basename(file_path)}: {e}")

    for file_path in glob.glob(os.path.join(docs_dir, '**', '*.txt'), recursive=True):
        try:
            loader = TextLoader(file_path, encoding='utf-8')
            documents.extend(loader.load())
        except Exception as e:
            print(f"  - ERROR loading TXT {os.path.basename(file_path)}: {e}")
            
    print(f"Loaded {len(documents)} total documents/pages.")
    return documents


# 2. Document Chunking Function
def split_documents(documents: List[Document]) -> List[Document]:
    print("Splitting documents into manageable chunks (1500 char blocks)...")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500, # Increased chunk size for better context
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} text chunks.")
    return chunks


# 3. Embedding and Vector Upload Function (Pushes data to Pinecone)
def create_pinecone_index(chunks: List[Document]):
    print(f"Connecting to Pinecone index '{PINECONE_INDEX_NAME}'...")
    
    # 1. Initialize Pinecone Client
    pc = Pinecone(api_key=PINECONE_API_KEY, environment=PINECONE_ENVIRONMENT)
    
    # 2. Check and Create Index if necessary
    if PINECONE_INDEX_NAME in pc.list_indexes():
        print(f"Index '{PINECONE_INDEX_NAME}' not found. Creating index...")
        pc.create_index(
            name=PINECONE_INDEX_NAME, 
            dimension=VECTOR_DIMENSION, 
            metric='cosine',
            spec=ServerlessSpec(cloud='aws', region='us-east-1') 
        )
        print("Index created. Waiting for index to be ready...")
        while not pc.describe_index(PINECONE_INDEX_NAME).status['ready']:
            time.sleep(1) 
    
    # 3. Prepare Embeddings
    embeddings_model = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001", 
        google_api_key=GEMINI_API_KEY
    )
    
    # 4. Prepare Data Batches for Upsert
    index = pc.Index(PINECONE_INDEX_NAME) 
    batch_size = 100 
    
    # --- The Correct Loop Structure ---
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        
        # --- Data Extraction ---
        texts = [doc.page_content for doc in batch] 
        ids = [f"doc_{i+j}" for j in range(len(batch))]

        # --- Embedding (Cloud API Call) ---
        embed_results = embeddings_model.embed_documents(texts)
        
        # --- Format for Pinecone upsert ---
        vectors_to_upsert = []
        for j in range(len(batch)): 
            
            # Append the final tuple (ID, Vector, Metadata)
            vectors_to_upsert.append(
                (
                    ids[j],
                    embed_results[j], 
                    {"text": texts[j], "source": batch[j].metadata.get('source', 'unknown')} 
                )
            )
        
        # Upload to Pinecone
        index.upsert(vectors=vectors_to_upsert)
        
        # Print progress and verify count
        try:
            total_count = index.describe_index_stats().total_vector_count
        except Exception:
            total_count = "..." 
            
        print(f"Uploaded batch {i // batch_size + 1}. Total vectors: {total_count}")


    print(f"\nSuccessfully uploaded all vectors to Pinecone.")


# --- Main Execution ---
if __name__ == "__main__":
    
    # 1. Load the data
    documents = load_documents()
    
    if not documents:
        print("!! WARNING: No documents found. Please check the 'docs/' folder and file types.")
    else:
        try:
            # 2. Clean documents
            cleaned_documents = clean_document_content(documents)
            
            # 3. Split into chunks (THIS LINE DEFINES 'chunks')
            chunks = split_documents(cleaned_documents)
            
            # 4. Create index and upload data to Pinecone cloud (THIS LINE USES 'chunks')
            create_pinecone_index(chunks)
            print("\n\n--- CLOUD INDEXING COMPLETE! ---")
            
        except Exception as e:
            print(f"\nFATAL ERROR during execution: {e}")
            print("Check your API Keys, Environment, and Quota limits (429 errors).")