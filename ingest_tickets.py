import sqlite3
import pandas as pd
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

DB_FILE = "data/tickets.db"
CHROMA_DIR = "vectorstores/tickets_chroma"

def ingest_tickets():
    print(f"Reading tickets from {DB_FILE}...")
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql_query("SELECT * FROM tickets", conn)
    conn.close()

    docs = []
    for _, row in df.iterrows():
        content = (
            f"Ticket ID: {row.get('ticket_id', '')}\n"
            f"Category: {row.get('category', '')}\n"
            f"Issue: {row.get('issue_type', '')}\n"
            f"Description: {row.get('description', '')}\n"
            f"Resolution: {row.get('resolution', '')}\n"
            f"Status: {row.get('status', '')}"
        )
        docs.append(Document(
            page_content=content,
            metadata={"ticket_id": str(row.get("ticket_id", ""))}
        ))

    print(f"Loaded {len(docs)} ticket records.")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )
    print(f"Tickets vector store created at: {CHROMA_DIR}")

if __name__ == "__main__":
    ingest_tickets()