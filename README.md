# Telecom Multi-Agent RAG Support Assistant

A lightweight telecom support assistant that uses **Retrieval-Augmented Generation (RAG)** to answer customer-support questions from internal telecom documentation, FAQs, and historical support tickets.

The idea is simple: instead of asking an LLM to answer everything from its own knowledge, the assistant first looks through the project's knowledge sources and then generates a short answer based on the information it retrieved.

This makes it much more useful for telecom support scenarios where answers need to stay close to internal documentation.

## What it can do

The assistant currently searches across three different knowledge sources:

* **Technical Guide** — telecom concepts, connectivity troubleshooting, data plans, roaming, SIM technology, VoLTE/VoWiFi, billing, and security.
* **FAQs** — common customer questions and standard troubleshooting guidance.
* **Historical Tickets** — previously handled customer issues, including their descriptions, resolutions, categories, and status.

The technical guide is stored as a Chroma vector database and is queried semantically when a question requires technical information.

Historical tickets are also converted into searchable documents containing the ticket ID, category, issue, description, resolution, and status.

## How it works

At a high level, the flow looks like this:

```text
                         User Question
                               |
                               v
                    +---------------------+
                    |   Groq LLM          |
                    |   with Tools        |
                    +----------+----------+
                               |
              +----------------+----------------+
              |                |                |
              v                v                v
        Technical Guide      FAQs        Historical Tickets
              |                |                |
              v                v                v
        Chroma Store      Chroma Store    Chroma Store
              |                |                |
              +----------------+----------------+
                               |
                               v
                    Retrieved Information
                               |
                               v
                         Groq LLM
                               |
                               v
                       Short Answer
```

The application binds the three retrieval functions to the LLM. When a question needs external context, the model can call the appropriate search tool, receive the retrieved information, and then produce the final response.

The assistant is intentionally configured to keep responses concise and based on retrieved facts.

## Project structure

```text
.
├── agents.py
├── main.py
├── ingest_faq.py
├── ingest_pdf.py
├── ingest_tickets.py
├── requirements.txt
│
├── data/
│   ├── faq.csv
│   ├── telecom_guide.pdf
│   └── tickets.db
│
└── vectorstores/
    ├── faq_chroma/
    ├── pdf_chroma/
    └── tickets_chroma/
```

### `agents.py`

This is where the retrieval layer and LLM configuration live.

It:

* loads environment variables
* initializes the Hugging Face embedding model
* opens the three Chroma vector stores
* exposes the retrieval functions as LangChain tools
* creates the Groq chat model

The project uses `all-MiniLM-L6-v2` for embeddings and `openai/gpt-oss-20b` through Groq for generation.

### `main.py`

This is the command-line chat application.

It sends the user's question to the LLM, handles any tool calls, passes the retrieved information back to the model, and prints the final response. Each turn starts with fresh conversation context so previous questions don't unnecessarily increase the prompt size.

Run it with:

```bash
python main.py
```

Then simply type a question:

```text
User: Why is my mobile data not working?

Assistant:
...
```

Type `exit` or `quit` to close the application.

## Data ingestion

Before running the assistant, the source data needs to be converted into vector stores.

### 1. Ingest the telecom guide

The PDF loader reads the telecom guide and splits it into overlapping chunks before creating embeddings.

The current configuration uses a chunk size of `800` characters with `100` characters of overlap.

Run:

```bash
python ingest_pdf.py
```

This creates:

```text
vectorstores/pdf_chroma/
```

The supplied technical guide covers topics including 2G/3G/4G/5G, connectivity troubleshooting, data plans, roaming, SIM technology, VoLTE/VoWiFi, billing, and network security.

### 2. Ingest the FAQs

The FAQ ingestion script reads `data/faq.csv` with pandas and turns each question/answer pair into a LangChain document.

The resulting document format is:

```text
Question: <question>
Answer: <answer>
```

These documents are then embedded and stored in Chroma.

Run:

```bash
python ingest_faq.py
```

This creates:

```text
vectorstores/faq_chroma/
```

### 3. Ingest historical tickets

The ticket ingestion script reads the SQLite database and retrieves records from the `tickets` table.

Each ticket is converted into a searchable document containing:

```text
Ticket ID
Category
Issue
Description
Resolution
Status
```

Run:

```bash
python ingest_tickets.py
```

This creates:

```text
vectorstores/tickets_chroma/
```

## Installation

### Requirements

You'll need:

* Python 3.9+
* A Groq API key
* The Python dependencies listed in `requirements.txt`

Install the dependencies with:

```bash
pip install -r requirements.txt
```

The project relies on LangChain, Groq integration, Hugging Face embeddings, ChromaDB, PyPDF, pandas, and `python-dotenv`.

## Environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Keep your API key private and do not commit `.env` to Git.

A simple `.gitignore` entry is recommended:

```gitignore
.env
__pycache__/
*.pyc
```

## Running the project

A typical first-time setup looks like this:

```bash
# Install dependencies
pip install -r requirements.txt

# Build the PDF vector store
python ingest_pdf.py

# Build the FAQ vector store
python ingest_faq.py

# Build the ticket vector store
python ingest_tickets.py

# Start the assistant
python main.py
```

Once the vector stores have been created, you can run `main.py` without rebuilding them every time.

## Example questions

The assistant is designed for questions such as:

```text
Why is my mobile data not working?
```

```text
What should I check if my signal is weak?
```

```text
How does roaming work?
```

```text
What happens after I use all my high-speed data?
```

```text
What is the difference between eSIM and a physical SIM?
```

```text
Why might a customer have no service while roaming?
```

```text
Have we seen similar billing issues before?
```

For technical connectivity problems, the reference guide recommends a structured troubleshooting process covering signal strength, temporary network issues, APN configuration, SIM inspection, outages, device/SIM testing, and escalation.

## Why RAG?

A normal LLM can produce a convincing answer even when it doesn't actually know the company's internal procedures.

That isn't ideal for customer support.

This project takes a different approach:

1. The user asks a question.
2. The LLM decides which knowledge source is relevant.
3. The selected Chroma store performs a semantic search.
4. The retrieved information is passed back to the LLM.
5. The LLM produces a concise answer based on that context.

This gives the application access to project-specific information without having to train a model from scratch.

## Design choices

### Separate knowledge stores

The project keeps the technical guide, FAQs, and tickets in separate vector stores instead of combining everything into one database.

That makes the retrieval sources easier to reason about and allows the LLM to choose the source that best matches the question.

### Local embeddings

`all-MiniLM-L6-v2` is used to create embeddings for the documents and queries.

This keeps the embedding step relatively lightweight while still providing semantic search.

### Small retrieval results

Each search tool currently retrieves only the top matching document and limits the returned text to 300 characters.

This is deliberate: the application is designed to keep prompts small and responses fast.

### Short responses

The system prompt asks the assistant to answer in 2–3 sentences using retrieved facts.

That makes the current version better suited to quick support interactions than long-form explanations.

## A note about the "multi-agent" design

Despite the project name, this is currently closer to a **tool-using RAG agent** than a collection of independent autonomous agents.

There is one main LLM with three specialized retrieval tools:

```text
                 Telecom Support LLM
                         |
       +-----------------+-----------------+
       |                 |                 |
       v                 v                 v
 Technical Guide       FAQ Search       Ticket Search
```

That's actually a nice architecture for this use case: the model handles the conversation while the tools handle access to the different knowledge sources.


---

Made for telecom support, built with LangChain, Chroma, Hugging Face embeddings, and Groq.
