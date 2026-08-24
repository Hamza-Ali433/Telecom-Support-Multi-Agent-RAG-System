import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.tools import tool

load_dotenv()

# Embedding model
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Vector stores
pdf_store = Chroma(persist_directory="vectorstores/pdf_chroma", embedding_function=embeddings)
faq_store = Chroma(persist_directory="vectorstores/faq_chroma", embedding_function=embeddings)
ticket_store = Chroma(persist_directory="vectorstores/tickets_chroma", embedding_function=embeddings)

# Tools with hard character caps to stay far below the 8K TPM rate limit
@tool
def search_technical_guide(query: str) -> str:
    """Useful for telecom technical architecture, specifications (2G/3G/4G/5G, VoLTE, VoWiFi, roaming, SIM types)."""
    results = pdf_store.similarity_search(query, k=1)
    return results[0].page_content[:300] if results else "No relevant info found."

@tool
def search_faqs(query: str) -> str:
    """Useful for customer frequently asked questions, standard troubleshooting tips, and basic account guidelines."""
    results = faq_store.similarity_search(query, k=1)
    return results[0].page_content[:300] if results else "No relevant info found."

@tool
def search_historical_tickets(query: str) -> str:
    """Useful for past customer support tickets, resolved billing/network cases, and operational fixes."""
    results = ticket_store.similarity_search(query, k=1)
    return results[0].page_content[:300] if results else "No relevant info found."

def get_llm():
    return ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.0,
        max_tokens=200  # Strict cap on generated tokens
    )