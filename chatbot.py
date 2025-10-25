# chatbot.py – FINAL VERSION for Pinecone v3 + Gemini + LangChain + Query Condensation

import os
from typing import List, Tuple
from dotenv import load_dotenv

# LangChain + Gemini
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document

# Pinecone v3 import
from pinecone import Pinecone, ServerlessSpec

# --- Load environment variables ---
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")

# --- 1. RAG Generation Prompt (Used for the final answer) ---
RAG_PROMPT_TEMPLATE = """
You are an expert Q&A chatbot specializing in the provided documents.
You should provide long answers if the context allows it.Very long answers.

Your goal is to rewrite the latest user question into a standalone question 
that can be understood and used for a precise search query, 
WITH or without the preceding conversation history depending on the context.

If the latest user question is a follow-up (e.g., using pronouns like 'it', 'he', 'they', or phrases like 'tell me more'), 
use the conversation history to fully integrate the topic into the new search query.

If the latest user question introduces a brand new topic,then simply return the new answer from your knowledge base.This answer can be completely no-related to the previuos history.

 If not found good answer, say:
"I'm sorry, I cannot find the answer in the provided documents."

--- Conversation History ---
{chat_history}

--- Context ---
{context}

Question: {input}
"""

# --- 2. Query Condensation Prompt (Used to clean up the search query) ---
CONDENSE_PROMPT_TEMPLATE = """
Your goal is to rewrite the latest user question into a standalone question 
that can be understood and used for a precise search query, 
WITH or without the preceding conversation history depending on the context.

If the latest user question is a follow-up (e.g., using pronouns like 'it', 'he', 'they', or phrases like 'tell me more'), 
use the conversation history to fully integrate the topic into the new search query.

If the latest user question introduces a brand new topic,then simply return the new answer from your knowledge base.This answer can be completely no-related to the previuos history.

--- Conversation History ---
{chat_history}

--- Latest Question ---
{input}

Standalone Search Query:
"""


# --- Generate response (FIXED with Query Condensation) ---
def generate_response(index, user_input: str, conversation_history: List[Tuple[str, str]]) -> str:

    # 1. Prepare history string
    history_string = "\n".join([f"User: {q}\nAI: {a}" for q, a in conversation_history])
    
    # 2. Condense the query using a dedicated LLM call
    # This prevents old context from contaminating the vector search
    condenser_llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.0, # Use low temperature for accurate rewriting
        google_api_key=GEMINI_API_KEY
    )
    
    condense_prompt = CONDENSE_PROMPT_TEMPLATE.format(
        chat_history=history_string,
        input=user_input
    )
    
    clean_search_query = condenser_llm.invoke(condense_prompt).content
    
    # 3. Create embeddings with Gemini using the CLEAN SEARCH QUERY
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=GEMINI_API_KEY
    )
    # The vector search is now based on the clean query, ensuring relevance to the current topic
    query_vector = embeddings.embed_query(clean_search_query) 

    # 4. Query Pinecone index
    query_results = index.query(vector=query_vector, top_k=5, include_metadata=True)
    matches = query_results.get("matches", [])

    context_text = "\n\n---\n\n".join(
        [m["metadata"]["text"] for m in matches if "metadata" in m and "text" in m["metadata"]]
    )

    # 5. Prepare the FINAL RAG prompt
    # The prompt still includes the full history and context for the final LLM generation
    final_prompt = RAG_PROMPT_TEMPLATE.format(
        context=context_text,
        input=user_input, # Use the original user input here for a natural answer
        chat_history=history_string
    )

    # 6. Gemini LLM response (for the final answer generation)
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=1,
        google_api_key=GEMINI_API_KEY,
        max_output_tokens=2048
    )

    response = llm.invoke(final_prompt)
    
    return response.content


# --- Initialize Pinecone (v3 compatible) ---
def initialize_pinecone_index():
    # ✅ Instantiate the Pinecone client
    pc = Pinecone(api_key=PINECONE_API_KEY)

    # Check existing indexes
    existing_indexes = [index["name"] for index in pc.list_indexes()]

    # Optionally create if missing
    if PINECONE_INDEX_NAME not in existing_indexes:
        print(f"Index '{PINECONE_INDEX_NAME}' not found. Creating one...")
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=1536,  # Gemini embedding dimension
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-west-2"),
        )
        print(f"✅ Created Pinecone index: {PINECONE_INDEX_NAME}")

    print(f"Connected to Pinecone index: {PINECONE_INDEX_NAME}")
    return pc.Index(PINECONE_INDEX_NAME)
