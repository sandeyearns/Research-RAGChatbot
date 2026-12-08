# Research RAGChat

Chat with a research paper. Upload a PDF, ask questions, get answers with page numbers.

Stack: FastAPI (backend) + HTML/CSS/JS (frontend) + LangChain + FAISS + MiniLM embeddings + Groq (gpt-oss-120b) + Docker.

## Run with Docker (Windows)

    copy .env.example .env
    (open .env in Notepad and paste your Groq key after GROQ_API_KEY=)
    docker build -t research-ragchat .
    docker run --rm -p 8000:8000 --env-file .env --name ragchat research-ragchat

Open http://localhost:8000 and click "Try sample paper".

## Run without Docker (Windows, Command Prompt)

    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    copy .env.example .env
    uvicorn app.main:app --reload

Never upload your real .env file to GitHub.
