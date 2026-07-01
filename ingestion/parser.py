# fitz is the name of the PyMuPDF library
# PyMuPDF is used to open and read PDF files
import fitz

# pytesseract is a Python wrapper around the Tesseract OCR engine
# it lets us call Tesseract from Python to read text from images
import pytesseract

# PIL (Pillow) is a Python image library
# we use it to convert raw image bytes into an image object that pytesseract can read
from PIL import Image

# io lets us work with data in memory as if it were a file
# useful when we have image bytes but don't want to save them to disk
import io

# os lets us interact with the operating system
# we use it to check if a file exists and get the file name
import os


# Tell pytesseract where the Tesseract program is installed on Windows
# Without this line, Python won't know where to find Tesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def extract_text_from_page(page):
    """
    Try to extract text from a single PDF page.
    If the page has no readable text (i.e. it's scanned), use OCR instead.
    """

    # page.get_text() reads the digital text directly from the PDF page
    # .strip() removes any leading/trailing whitespace
    text = page.get_text().strip()

    # If we got more than 50 characters, the page has real readable text
    # 50 is a safe threshold to avoid treating nearly-empty pages as normal
    if len(text) > 50:
        return text  # return the text directly, no OCR needed

    # If we reach here, the page is likely scanned (image-based)
    # Step 1: convert the PDF page into an image at 200 DPI
    # higher DPI = better quality image = more accurate OCR
    pix = page.get_pixmap(dpi=200)

    # Step 2: convert the image to PNG bytes (raw binary data)
    img_bytes = pix.tobytes("png")

    # Step 3: wrap the bytes in a BytesIO object so PIL can read it
    # (PIL expects a file-like object, not raw bytes)
    img = Image.open(io.BytesIO(img_bytes))

    # Step 4: pass the image to Tesseract OCR to extract text
    text = pytesseract.image_to_string(img)

    # return the extracted text, stripping extra whitespace
    return text.strip()


def parse_pdf(pdf_path: str) -> list[dict]:
    """
    Main function: takes a path to a PDF file,
    extracts text from every page,
    and returns a list of dicts like:
    [
        {"page_number": 1, "text": "Introduction..."},
        {"page_number": 2, "text": "Chapter 1..."},
    ]
    """

    # Check if the file actually exists before trying to open it
    # if not, raise a clear error message instead of a confusing crash
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # Open the PDF file using PyMuPDF
    # fitz.open() returns a Document object representing the whole PDF
    doc = fitz.open(pdf_path)

    # This list will hold all the pages we extract
    pages = []

    # Loop through every page in the PDF
    # len(doc) gives the total number of pages
    for page_num in range(len(doc)):

        # Get the page object at index page_num
        page = doc[page_num]

        # Extract text from this page (handles both normal and scanned)
        text = extract_text_from_page(page)

        # Only add the page if it actually has text
        # some PDFs have blank pages — no point storing those
        if text:
            pages.append({
                # page_num starts at 0, so we add 1 to make it human-readable
                "page_number": page_num + 1,
                "text": text
            })

    # Close the PDF file to free up memory
    doc.close()

    # Print a success message so we know how many pages were parsed
    print(f"✅ Parsed {len(pages)} pages from {os.path.basename(pdf_path)}")

    # Return the full list of pages
    return pages