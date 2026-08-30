# Docker Deployment for Margin

Margin is fully containerized with a 2-tier architecture (FastAPI Backend + Nginx Frontend).

## Quickstart

### 1. Configure Environment
Ensure `.env` exists in the root directory with your OpenAI API key:
```ini
OPENAI_API_KEY=your_openai_key_here
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_CHAT_MODEL=gpt-4o-mini
```

### 2. Build and Start Services
```bash
docker compose up -d --build
```

### 3. Access the Application
- **Frontend SPA**: [http://localhost:3000](http://localhost:3000)
- **FastAPI Backend**: [http://localhost:8000](http://localhost:8000)
- **API Documentation**: [http://localhost:8000/docs](http://localhost:8000/docs)

### 4. Stop Services
```bash
docker compose down
```

To also delete the persistent ChromaDB volume:
```bash
docker compose down -v
```
