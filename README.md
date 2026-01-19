# RAG Chatbot

A Retrieval-Augmented Generation chatbot that answers questions based on curated genpact published PDF documents.
(there is also a doc with the list and link of pdfs. the gist of it is 7 insurance, 12 finance, 13 supplychain/managment, for a total of 32. (1570 chunks))

## Setup

1. Clone or download this repository.

2. Create a virtual environment:
   ```
   python -m venv venv
   ```

3. Activate the virtual environment:
   ```
   venv\Scripts\activate
   ```

4. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

5. Set up environment variables:
   - Add your OpenAI API key to `.env`:
     ```
     OPENAI_API_KEY=your_actual_key_here
     ```

6. PDF documents are in the following directories:
   - `data/raw_pdfs/insurance/`
   - `data/raw_pdfs/finance/`
   - `data/raw_pdfs/supply_chain/`

## Usage

1. Ingest the documents into the vector database:
   ```
   python rag/ingest.py --rebuild
   ```

2. Run the Streamlit app:
   ```
   streamlit run app/streamlit_app.py
   ```

3. Open the provided URL in your browser and start asking questions.

## Deployment

following the setup, app is meant to deploy locally
or through link: https://genpact-rag-chatbot-alihoxha.streamlit.app  

## Features

- Document ingestion from PDFs
- Vector search with optional industry filtering
- Answer generation grounded in retrieved context
- Citations with source references

- **Nice to haves:**
   - Metadata filters
   - Conversation memory
   - Guardrails for safety 
      (guardrails are of course not visible from the ui/app. you can find them on line 18 in rag/querry.py or the first function, and it is implemented inside get_answer in line 55)