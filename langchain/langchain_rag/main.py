
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.tools import tool

from pathlib import Path
import hashlib

from dotenv import load_dotenv

load_dotenv()

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

CREATE_VECTOR_STORE = False

PDF_PATH = "documents/Makeup PDF.pdf"

COLLECTION_NAME = "makeup_docs"
PERSIST_DIRECTORY = "./chroma_db"

EMBEDDING_MODEL = "embeddinggemma"
LLM_MODEL = "qwen3:4b"


# --------------------------------------------------
# STRUCTURED OUTPUT SCHEMA
# --------------------------------------------------

class RAGResponse(BaseModel):

    answer: str = Field(
        description="A concise answer based only on the provided context."
    )

    found_in_document: bool = Field(
        description="Whether the retrieved context contains an answer."
    )

    source_pages: list[int] = Field(
        description="One-indexed PDF page numbers supporting the answer."
    )


# --------------------------------------------------
# INITIALIZE EMBEDDINGS
# --------------------------------------------------

embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL
)


# --------------------------------------------------
# INGESTION OR LOAD EXISTING VECTOR STORE
# --------------------------------------------------

if CREATE_VECTOR_STORE:

    print("Creating/updating vector store...")

    # 1. Load PDF
    loader = PyPDFLoader(PDF_PATH)

    documents = loader.load()

    documents = [
        doc for doc in documents
        if doc.page_content.strip()
    ]

    if not documents:
        raise ValueError("No usable text found in PDF.")

    print("Usable pages:", len(documents))

    # 2. Split documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No chunks generated.")

    print("Total chunks:", len(chunks))

    # 3. Generate deterministic IDs
    chunk_ids = []

    for index, chunk in enumerate(chunks):

        source = chunk.metadata.get("source", PDF_PATH)
        page = chunk.metadata.get("page", 0)

        unique_key = (
            f"{source}:{page}:{index}:{chunk.page_content}"
        )

        chunk_id = hashlib.sha256(
            unique_key.encode("utf-8")
        ).hexdigest()

        chunk_ids.append(chunk_id)

    # 4. Connect to Chroma
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIRECTORY
    )

    # 5. Fetch existing records
    existing_records = vector_store.get(
        where={"source": PDF_PATH}
    )

    existing_ids = set(existing_records["ids"])
    current_ids = set(chunk_ids)

    # 6. Identify obsolete chunks
    stale_ids = existing_ids - current_ids

    # 7. Upsert current chunks
    vector_store.add_documents(
        documents=chunks,
        ids=chunk_ids
    )

    # 8. Delete obsolete chunks
    if stale_ids:
        vector_store.delete(
            ids=list(stale_ids)
        )

    print("Synchronization completed!")
    print("Existing chunks:", len(existing_ids))
    print("Current chunks:", len(current_ids))
    print("Obsolete chunks deleted:", len(stale_ids))
    print("Total records:", vector_store._collection.count())

else:

    print("Loading existing vector store...")

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIRECTORY
    )

    if vector_store._collection.count() == 0:
        raise ValueError(
            "Vector store is empty. "
            "Set CREATE_VECTOR_STORE = True first."
        )

    print("Existing vector store loaded successfully!")

print("Total records:", vector_store._collection.count())


# --------------------------------------------------
# RETRIEVER
# --------------------------------------------------

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
).with_retry(
    stop_after_attempt=3,
    wait_exponential_jitter=True
)


# --------------------------------------------------
# LLM
# --------------------------------------------------

base_model = ChatOllama(
    model=LLM_MODEL,
    temperature=0,
    reasoning=False,
    keep_alive="30m",
    num_ctx=2048
)

# Convert regular chat model into structured-output model
structured_model = base_model.with_structured_output(
    RAGResponse,
    method="json_schema"
).with_retry(
    stop_after_attempt=3,
    wait_exponential_jitter=True
)


# --------------------------------------------------
# PROMPT
# --------------------------------------------------

prompt = ChatPromptTemplate.from_template("""
Answer the question using ONLY the provided context.

Rules:
1. Answer directly and concisely.
2. Do not show your reasoning or analysis.
3. Do not repeat the question.
4. If the answer is unavailable:
   - Set found_in_document to false.
   - Set answer to "The document does not specify this."
   - Set source_pages to an empty list.
5. If the answer is available:
   - Set found_in_document to true.
   - Include only page numbers that support the answer.
6. Page numbers are one-indexed.
7. Never invent facts or page numbers.

Context:
{context}

Question:
{question}
""")


# --------------------------------------------------
# FORMAT DOCUMENTS
# --------------------------------------------------

def format_docs(docs):

    if not docs:
        return "No relevant documents were retrieved."

    formatted_docs = []

    for doc in docs:

        source = Path(
            doc.metadata.get("source", "Unknown")
        ).name

        # PyPDFLoader uses zero-indexed page numbers
        page = doc.metadata.get("page", 0) + 1

        formatted_doc = f"""
[Source: {source}, Page: {page}]

{doc.page_content}
"""

        formatted_docs.append(formatted_doc)

    return "\n\n".join(formatted_docs)


# --------------------------------------------------
# RAG CHAIN
# --------------------------------------------------

rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | structured_model
)


# --------------------------------------------------
# QUERY
# --------------------------------------------------

# query = "What takes most time in doing makeup?"
# query = "What type of foundation suits better on oily skin?"
query = "How elderly women should do makeup to look younger?"
# query = "Tell me a technique to do eyemakeup to make eyes look bigger."
# query = "What to make sure while doing nude lips?"
response = rag_chain.invoke(query)


# --------------------------------------------------
# DISPLAY STRUCTURED RESPONSE
# --------------------------------------------------

print("\nAnswer:")
print(response.answer)

print("\nFound in document:")
print(response.found_in_document)

print("\nSource pages:")
print(response.source_pages)

print("\nFull Pydantic object:")
print(response)

print("\nDictionary:")
print(response.model_dump())
