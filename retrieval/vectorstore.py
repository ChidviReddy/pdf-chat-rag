# Chroma is LangChain's interface to ChromaDB
# it handles creating, saving, and searching the vector database
from langchain_community.vectorstores import Chroma

# HuggingFaceEmbeddings lets us use sentence-transformers locally
# it converts text into vectors (lists of numbers) that capture meaning
from langchain_community.embeddings import HuggingFaceEmbeddings

# os lets us check if the chroma_db folder already exists on disk
import os


# Path where ChromaDB will save its data on your disk
# this folder will be created automatically on first run
CHROMA_DB_PATH = "chroma_db"

# The embedding model we'll use to convert text to vectors
# all-MiniLM-L6-v2 is small, fast, and works well for RAG
# it will be downloaded automatically the first time you run this
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_embeddings():
    """
    Load the embedding model.
    This converts text into vectors so we can do similarity search.
    """

    # HuggingFaceEmbeddings loads the model locally on your machine
    # model_name tells it which model to download and use
    # model_kwargs: {"device": "cpu"} means run on CPU (not GPU)
    # this works fine for our use case
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"}
    )

    return embeddings


def store_chunks(chunks: list[dict], collection_name: str):
    """
    Takes chunks from chunker.py and stores them in ChromaDB.
    If this collection already exists, it skips embedding and just loads it.

    collection_name: a unique name for this PDF (e.g. the filename)
    this way each PDF gets its own separate space in ChromaDB
    """

    # Build the path where this specific collection will be saved
    # e.g. chroma_db/myfile_pdf/
    collection_path = os.path.join(CHROMA_DB_PATH, collection_name)

    # Load the embedding model
    embeddings = get_embeddings()

    # Check if this collection already exists on disk
    if os.path.exists(collection_path):

        # Collection already exists — just load it, no re-embedding needed
        print(f"✅ Loading existing vector store for '{collection_name}'")

        # Chroma.load() reads the existing data from disk
        vectorstore = Chroma(
            persist_directory=collection_path,
            embedding_function=embeddings,
            collection_name=collection_name
        )

    else:
        # Collection doesn't exist yet — embed everything and save it

        print(f"⚙️ Creating new vector store for '{collection_name}'...")

        # Extract just the text from each chunk
        # this is what gets embedded into vectors
        texts = [chunk["text"] for chunk in chunks]

        # Extract metadata for each chunk
        # metadata is stored alongside the vector so we can retrieve it later
        # we store page_number and chunk_id so we can show citations
        metadatas = [
            {
                "page_number": chunk["page_number"],
                "chunk_id": chunk["chunk_id"]
            }
            for chunk in chunks
        ]

        # Chroma.from_texts() does three things:
        # 1. converts each text into a vector using our embedding model
        # 2. stores the vectors + metadata in ChromaDB
        # 3. saves everything to disk at collection_path
        vectorstore = Chroma.from_texts(
            texts=texts,
            embedding=embeddings,
            metadatas=metadatas,
            persist_directory=collection_path,
            collection_name=collection_name
        )

        print(f"✅ Stored {len(chunks)} chunks in vector store")

    return vectorstore


def get_retriever(vectorstore, k: int = 4):
    """
    Converts the vectorstore into a retriever.
    A retriever is what we call during Q&A to fetch relevant chunks.

    k: how many chunks to retrieve per question
    4 is a good default — enough context without overwhelming the LLM
    """

    # as_retriever() wraps the vectorstore with a simple search interface
    # search_kwargs={"k": k} tells it to return top k most similar chunks
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    return retriever