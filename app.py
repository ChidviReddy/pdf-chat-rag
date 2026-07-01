import os
from dotenv import load_dotenv
load_dotenv()

# temporary check — delete this line after confirming it works
print("GROQ KEY LOADED:", os.getenv("GROQ_API_KEY") is not None)

# streamlit is our UI framework
# every st.something() call renders something in the browser
import streamlit as st


# import our own modules we built
from ingestion.parser import parse_pdf
from ingestion.chunker import chunk_pages
from retrieval.vectorstore import store_chunks, get_retriever
from chain.rag_chain import build_rag_chain, get_answer


def get_collection_name(filename: str) -> str:
    """
    Converts a filename into a safe collection name for ChromaDB.
    ChromaDB collection names can't have spaces or special characters.
    e.g. "My Document.pdf" → "My_Document_pdf"
    """

    # replace spaces with underscores
    # replace dots with underscores
    # this makes it a valid ChromaDB collection name
    return filename.replace(" ", "_").replace(".", "_")


# --- PAGE CONFIGURATION ---
# this must be the first streamlit command in the file
# sets the browser tab title and page layout
st.set_page_config(
    page_title="Chat with your PDF",
    page_icon="📄",
    layout="centered"
)

# --- TITLE AND DESCRIPTION ---
st.title("📄 Chat with your PDF")
st.markdown("Upload a PDF and ask questions about it. Answers include page citations.")

# --- SESSION STATE SETUP ---
# Streamlit reruns the entire script on every interaction
# session_state is a dictionary that persists across reruns
# without it, variables would reset every time the user types a question

# rag_chain: stores the built chain so we don't rebuild it every rerun
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

# chat_history: stores all previous questions and answers
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# current_pdf: tracks which PDF is currently loaded
if "current_pdf" not in st.session_state:
    st.session_state.current_pdf = None


# --- PDF UPLOAD SECTION ---
# file_uploader renders a drag-and-drop upload box
# type=["pdf"] restricts uploads to PDF files only
uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

# only process the PDF if a file was actually uploaded
if uploaded_file is not None:

    # get a safe collection name from the filename
    collection_name = get_collection_name(uploaded_file.name)

    # check if this is a NEW pdf (different from what's already loaded)
    # if it's the same pdf, skip reprocessing — chain is already built
    if st.session_state.current_pdf != uploaded_file.name:

        # save the uploaded file temporarily to disk
        # we need a real file path for PyMuPDF to open it
        # streamlit gives us bytes, not a file path
        temp_pdf_path = f"temp_{uploaded_file.name}"

        with open(temp_pdf_path, "wb") as f:
            # write the uploaded file's bytes to a temp file
            f.write(uploaded_file.read())

        # show a spinner while processing so user knows it's working
        with st.spinner("Reading and indexing your PDF... this may take a minute."):

            # Step 1: parse the PDF into pages
            pages = parse_pdf(temp_pdf_path)

            # Step 2: chunk the pages into smaller pieces
            chunks = chunk_pages(pages)

            # Step 3: store chunks in ChromaDB (or load if already stored)
            vectorstore = store_chunks(chunks, collection_name)

            # Step 4: get a retriever from the vectorstore
            retriever = get_retriever(vectorstore)

            # Step 5: build the RAG chain with the retriever
            st.session_state.rag_chain = build_rag_chain(retriever)

            # remember which PDF is loaded so we don't reprocess it
            st.session_state.current_pdf = uploaded_file.name

            # clear old chat history when a new PDF is loaded
            st.session_state.chat_history = []

        # remove the temp file after processing to keep things clean
        os.remove(temp_pdf_path)

        # show success message with how many pages were parsed
        st.success(f"✅ Ready! Indexed {len(pages)} pages from '{uploaded_file.name}'")


# --- CHAT SECTION ---
# only show the chat interface if a PDF has been loaded and chain is built
if st.session_state.rag_chain is not None:

    st.markdown("---")
    st.subheader("💬 Ask a question")

    # text_input renders a text box for the user's question
    # key="question_input" gives it a unique identifier
    question = st.text_input(
        "Type your question here",
        placeholder="e.g. What is the main topic of this document?",
        key="question_input"
    )

    # button renders a clickable button
    # returns True when clicked
    if st.button("Ask") and question.strip():

        # show a spinner while the LLM generates the answer
        with st.spinner("Thinking..."):
            answer = get_answer(st.session_state.rag_chain, question)

        # add this question and answer to chat history
        st.session_state.chat_history.append({
            "question": question,
            "answer": answer
        })

    # --- DISPLAY CHAT HISTORY ---
    # show all previous questions and answers
    # reversed() shows newest first
    if st.session_state.chat_history:

        st.markdown("---")
        st.subheader("🗂 Conversation History")

        for chat in reversed(st.session_state.chat_history):

            # st.info renders a blue highlighted box for questions
            st.info(f"**You:** {chat['question']}")

            # st.success renders a green highlighted box for answers
            st.success(f"**Answer:** {chat['answer']}")

else:
    # if no PDF is loaded yet, show a friendly prompt
    st.info("👆 Upload a PDF above to get started.")