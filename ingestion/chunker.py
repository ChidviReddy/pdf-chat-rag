# RecursiveCharacterTextSplitter is LangChain's smartest text splitter
# It tries to split on paragraphs first, then sentences, then words, then characters
# This way it avoids cutting in the middle of a sentence when possible
# NEW — correct path for newer LangChain versions
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_pages(pages: list[dict]) -> list[dict]:
    """
    Takes the list of pages from parser.py and splits each page's text
    into smaller overlapping chunks.

    Returns a list of chunks like:
    [
        {
            "chunk_id": 0,
            "page_number": 1,
            "text": "some chunk of text..."
        },
        ...
    ]
    """

    # Create the text splitter with our settings
    # chunk_size: maximum number of characters per chunk (not words — characters)
    # 1000 characters is roughly 150-200 words, a good size for RAG
    # chunk_overlap: how many characters the next chunk shares with the previous one
    # 200 characters of overlap ensures ideas don't get cut off at chunk boundaries
    # add_start_index: adds the character position where each chunk starts in the original text
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True
    )

    # This list will hold all chunks across all pages
    all_chunks = []

    # A counter to give each chunk a unique ID across the whole document
    chunk_id = 0

    # Loop through every page we got from parser.py
    for page in pages:

        # page["text"] is the full text of this page
        # split_text() breaks it into a list of smaller text pieces
        chunks = splitter.split_text(page["text"])

        # Loop through each chunk we got from this page
        for chunk_text in chunks:

            # Store the chunk along with metadata
            # metadata is extra info we attach to each chunk
            # it helps us later tell the user WHICH page the answer came from
            all_chunks.append({
                # unique ID for this chunk across the whole document
                "chunk_id": chunk_id,

                # which page this chunk came from (for citations)
                "page_number": page["page_number"],

                # the actual text content of this chunk
                "text": chunk_text
            })

            # increment the chunk ID for the next chunk
            chunk_id += 1

    # Print how many chunks we created so we can see what's happening
    print(f"✅ Created {len(all_chunks)} chunks from {len(pages)} pages")

    # Return the full list of chunks
    return all_chunks