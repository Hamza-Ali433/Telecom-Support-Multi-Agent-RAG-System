import pandas as pd
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

FAQ_PATH = "data/faq.csv"
DB_DIR = "vectorstores/faq_chroma"

def ingest_faq():
    print(f"Loading FAQs from {FAQ_PATH}...")
    df = pd.read_csv(FAQ_PATH)

    docs = []
    for _, row in df.iterrows():
        # Adjust column names according to your CSV format (e.g. question/answer)
        question = row.get("question", row.iloc[0])
        answer = row.get("answer", row.iloc[1])
        content = f"Question: {question}\nAnswer: {answer}"
        docs.append(Document(page_content=content, metadata={"source": "faq"}))

    print(f"Loaded {len(docs)} FAQ entries.")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=DB_DIR
    )
    print(f"FAQ vector store created at: {DB_DIR}")

if __name__ == "__main__":
    ingest_faq()