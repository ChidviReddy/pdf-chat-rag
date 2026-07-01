# ChatGroq lets us connect to Groq's LLM API from LangChain
# updated imports — all from langchain_core
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# these two stay the same
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os


def build_rag_chain(retriever):
    """
    Builds and returns a complete RAG chain.
    Takes a retriever (from vectorstore.py) as input.
    Returns a chain that accepts a question and returns an answer with citations.
    """

    # Initialize the Groq LLM
    # model: llama-3.1-8b-instant is fast and free on Groq's free tier
    # temperature: controls creativity of responses
    # 0 means very factual and consistent — good for Q&A over documents
    # 1 would mean more creative/random — not what we want here
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY")  # reads key from .env file
    )

    # Define the prompt template
    # this is exactly what gets sent to the LLM every time
    # {context} will be replaced with retrieved chunks
    # {question} will be replaced with the user's question
    prompt_template = ChatPromptTemplate.from_template("""
    You are a helpful assistant that answers questions based on the provided document context.
    
    Rules:
    - Only answer using the context provided below
    - If the answer is not in the context, say "I couldn't find that in the document"
    - Always mention which page the answer came from
    - Keep your answer clear and concise
    
    Context:
    {context}
    
    Question:
    {question}
    
    Answer:
    """)

    def format_context(retrieved_docs):
        """
        Takes the list of retrieved chunks and formats them into a single string.
        Also includes the page number alongside each chunk so the LLM can cite it.

        retrieved_docs is a list of LangChain Document objects
        each Document has:
          - page_content: the chunk text
          - metadata: dict containing page_number, chunk_id
        """

        formatted = []

        for doc in retrieved_docs:
            # get the page number from the chunk's metadata
            page_num = doc.metadata.get("page_number", "unknown")

            # format each chunk as "Page X: chunk text"
            # this way the LLM knows which page each piece of info came from
            formatted.append(f"Page {page_num}:\n{doc.page_content}")

        # join all chunks with a separator so they're clearly distinct
        return "\n\n---\n\n".join(formatted)

    # Build the RAG chain using LangChain's pipe operator (|)
    # each | passes the output of one step as input to the next
    # this is called a "chain" — steps connected in sequence
    rag_chain = (
        {
            # "context": run the retriever on the question, then format the results
            # retriever takes the question → returns relevant chunks
            # format_context takes those chunks → returns a formatted string
            "context": retriever | format_context,

            # "question": pass the user's question through unchanged
            # RunnablePassthrough just forwards whatever it receives
            "question": RunnablePassthrough()
        }

        # pass context + question into the prompt template
        # prompt_template fills in {context} and {question} placeholders
        | prompt_template

        # pass the filled prompt to the Groq LLM
        # llm returns a response object
        | llm

        # convert the LLM response object into a plain Python string
        | StrOutputParser()
    )

    return rag_chain


def get_answer(rag_chain, question: str) -> str:
    """
    Takes a built RAG chain and a question string.
    Returns the LLM's answer as a plain string.
    """

    # invoke() runs the full chain with the given question
    # internally it: retrieves chunks → formats prompt → calls LLM → returns string
    answer = rag_chain.invoke(question)

    return answer