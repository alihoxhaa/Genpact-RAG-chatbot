import os
import argparse
import shutil
from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Constants
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "raw_pdfs"
STORAGE_DIR = BASE_DIR / "storage" / "chroma"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 200

def load_pdfs():
    """Load all PDFs from the data directory and return documents with metadata."""
    documents = []

    for industry in ["insurance", "finance", "supply_chain"]:
        industry_dir = DATA_DIR / industry
        if not industry_dir.exists():
            print(f"Warning: {industry_dir} does not exist.")
            continue

        for pdf_file in industry_dir.glob("*.pdf"):
            print(f"Loading {pdf_file}")
            loader = PyMuPDFLoader(str(pdf_file))
            docs = loader.load()

            for doc in docs:
                # Add metadata
                doc.metadata.update({
                    "source": pdf_file.name,
                    "industry": industry,
                    "page": doc.metadata.get("page", 0),  # PyMuPDF adds page
                })
                documents.append(doc)

    return documents

def split_documents(documents):
    """Split documents into chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )
    return text_splitter.split_documents(documents)

def create_vectorstore(chunks, rebuild=False):
    """Create or load Chroma vectorstore."""
    if rebuild and STORAGE_DIR.exists():
        shutil.rmtree(STORAGE_DIR)
        print("Removed existing Chroma store.")

    if STORAGE_DIR.exists() and any(STORAGE_DIR.iterdir()):
        print("Chroma store already exists. Use --rebuild to recreate.")
        return Chroma(persist_directory=str(STORAGE_DIR), embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"))

    print("Creating new Chroma vectorstore...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
        persist_directory=str(STORAGE_DIR)
    )
    return vectorstore

def main():
    parser = argparse.ArgumentParser(description="Ingest PDFs into Chroma vectorstore.")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the vectorstore from scratch.")
    args = parser.parse_args()

    # Check API key
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not found in environment variables.")
        return

    documents = load_pdfs()
    if not documents:
        print("No PDFs found.")
        return

    chunks = split_documents(documents)
    print(f"Created {len(chunks)} chunks.")

    # Assign unique chunk_id to each chunk
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i

    vectorstore = create_vectorstore(chunks, rebuild=args.rebuild)
    print("Ingestion complete.")

if __name__ == "__main__":
    main()