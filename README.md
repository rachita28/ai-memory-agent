
# AI Memory Agent

An intelligent AI-powered conversational agent that remembers user information across sessions and answers questions using uploaded documents.

Built using Python, Streamlit, LangGraph, NVIDIA NIM, ChromaDB, and Hugging Face embeddings.

## Features

- **Long-Term Memory:** Remembers useful user information across conversations.
- **Conversational Memory:** Maintains context across different sessions.
- **Retrieval-Augmented Generation (RAG):** Retrieves relevant information from uploaded documents before generating answers.
- **Document Upload:** Supports PDF, DOCX, and TXT files.
- **Semantic Search:** Uses Hugging Face embeddings to find relevant information based on meaning.
- **Persistent Storage:** Stores memories and document embeddings using ChromaDB.
- **AI-Powered Responses:** Uses NVIDIA NIM with optional Groq support.
- **Interactive Interface:** Provides a user-friendly chat interface built with Streamlit.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | User interface |
| LangChain | LLM integration and processing |
| LangGraph | AI agent workflow orchestration |
| NVIDIA NIM | LLM inference |
| ChromaDB | Vector database |
| Hugging Face | Text embeddings |
| Sentence Transformers | Semantic embeddings |
| PyPDF | PDF document processing |
| Python-docx | DOCX document processing |
| Docker | Application containerization |
| GitHub Actions | Continuous Integration |
| Pytest | Automated testing |

## Project Architecture

1. **User Input:** The user interacts with the agent through the Streamlit interface.
2. **Memory Retrieval:** The agent retrieves relevant stored information from ChromaDB.
3. **Document Retrieval:** The RAG system searches uploaded documents for relevant context.
4. **Response Generation:** LangGraph coordinates the workflow and sends relevant context to the language model.
5. **Memory Storage:** Useful information from conversations is stored for future interactions.
6. **Response Display:** The generated answer is displayed in the Streamlit interface.

## Project Structure

```text
ai-memory-agent/
│
├── .github/
│   └── workflows/
│       └── docker-build.yml
│
├── tests/
│   └── test_rag.py
│
├── .devcontainer/
│
├── app.py
├── agent_core.py
├── memory_system.py
├── rag_system.py
├── main.py
├── rag_manual_test.py
├── voice_processor.py
├── AI_Test_Document.txt
├── requirements.txt
├── packages.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/rachita28/ai-memory-agent.git
cd ai-memory-agent
```

### 2. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file in the project root directory.

Add your API credentials:

```env
NVIDIA_API_KEY=your_nvidia_api_key
LLM_PROVIDER=nvidia
NVIDIA_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b

GROQ_API_KEY=your_groq_api_key
```

Configure the credentials required by your selected LLM provider.

**Important:** Never share or upload your actual API keys. The `.env` file is excluded from Git using `.gitignore`.

### 4. Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your browser at the local URL displayed in the terminal.

## Docker Deployment

The application can run inside a Docker container.

### 1. Build the Docker Image

```bash
docker build -t ai-memory-agent:latest .
```

### 2. Run the Docker Container

Create a `.env` file containing your API credentials, then execute:

```bash
docker run -d \
  --name ai-memory-agent-app \
  -p 8501:8501 \
  --env-file .env \
  --restart unless-stopped \
  --memory=512m \
  --cpus=1.0 \
  -v ai_memory_chroma:/app/chroma_db \
  -v ai_memory_shortterm:/app/data \
  ai-memory-agent:latest
```

### 3. Access the Application

Open the following URL in your browser:

http://localhost:8501

### 4. Useful Docker Commands

Check running containers:

```bash
docker ps
```

View container logs:

```bash
docker logs ai-memory-agent-app
```

Monitor resource usage:

```bash
docker stats ai-memory-agent-app
```

Stop the container:

```bash
docker stop ai-memory-agent-app
```

Start the container:

```bash
docker start ai-memory-agent-app
```

Remove the container:

```bash
docker rm -f ai-memory-agent-app
```

## Persistent Storage

Docker named volumes are used to preserve application data:

| Volume | Container Path | Purpose |
|---|---|---|
| `ai_memory_chroma` | `/app/chroma_db` | Stores ChromaDB data |
| `ai_memory_shortterm` | `/app/data` | Stores short-term memory data |

Named volumes help retain application data when containers are restarted or recreated, provided the volumes are not deleted.

## Container Health Check

The Dockerfile includes a health check that monitors the Streamlit application.

It checks the following endpoint:

```text
http://127.0.0.1:8501/_stcore/health
```

Check container health using:

```bash
docker ps
```

The container status should display `healthy` when the health check succeeds.

## Automated Testing

The project uses Pytest for automated RAG testing.

Run the automated test suite:

```bash
python -m pytest tests/ -v
```

The current automated tests cover:

- TXT document extraction.
- Unsupported file type handling.
- Text splitting into chunks.
- Empty document handling.
- Retrieval from an empty collection.

The manual RAG integration test can be executed separately:

```bash
python rag_manual_test.py
```

The manual integration test requires the relevant dependencies, API credentials, and sample document.

## Continuous Integration (CI)

GitHub Actions is used to automate testing and Docker image validation.

The workflow is triggered when code is pushed to the `main` branch or when a pull request targets `main`.

### CI Pipeline Workflow

1. **Checkout Repository:** Retrieves the latest source code.
2. **Python Setup:** Configures Python 3.11.
3. **Dependency Installation:** Installs the required Python packages.
4. **Automated Testing:** Executes the Pytest test suite.
5. **Docker Build:** Builds the Docker image after the test job succeeds.

The Docker build job depends on the successful completion of the test job.

Workflow configuration:

```text
.github/workflows/docker-build.yml
```

The current pipeline validates the Docker image build but does not automatically publish it to Docker Hub.

## Live Application

[AI Memory Agent – Streamlit Application](https://ai-memory-agent-2gutqt9xla4k3j2qpav744.streamlit.app/)

## Author

**Rachita Rathore**

B.Tech Computer Science and Engineering

GitHub: [rachita28](https://github.com/rachita28)

Built to explore intelligent AI agents, persistent memory, Retrieval-Augmented Generation, and DevOps practices.
