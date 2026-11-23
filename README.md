AI Memory Agent 🧠

An intelligent AI-powered conversational agent that remembers user information across sessions and answers questions using uploaded documents. Built with LangGraph, NVIDIA NIM, ChromaDB, and Streamlit.

🚀 Features

Long-Term Memory: Remembers personal facts and useful information across different conversations and sessions.

Conversational Memory: Maintains conversation context to provide more relevant responses.

Retrieval-Augmented Generation (RAG): Retrieves relevant information from uploaded documents before generating answers.

Document Upload: Supports PDF, DOCX, and TXT files.

Semantic Search: Uses Hugging Face embeddings to find relevant information based on meaning.

Persistent Storage: Stores memories and document embeddings using ChromaDB.

AI-Powered Responses: Uses NVIDIA NIM for intelligent response generation.

Interactive Interface: Provides a user-friendly chat interface built with Streamlit.

🛠️ Technologies Used

Technology

Purpose

Python

Core programming language

Streamlit

User interface

LangChain

LLM integration and processing

LangGraph

AI agent workflow orchestration

NVIDIA NIM

LLM inference

ChromaDB

Vector database

Hugging Face

Text embeddings

Sentence Transformers

Semantic embedding model

PyPDF

PDF document processing

Python-docx

DOCX document processing

🏗️ Project Architecture

User Input: The user interacts with the agent through the Streamlit interface.

Memory Retrieval: The agent retrieves relevant stored information from ChromaDB.

Document Retrieval: The RAG system searches uploaded documents for relevant context.

Response Generation: LangGraph coordinates the workflow and sends the relevant context to the NVIDIA NIM language model.

Memory Storage: Important information from the conversation is stored for future interactions.

Response Display: The generated answer is displayed in the Streamlit interface.

📁 Project Structure

ai-memory-agent/
│
├── app.py
├── agent_core.py
├── memory_system.py
├── rag_system.py
├── main.py
├── test_rag.py
├── AI_Test_Document.txt
├── requirements.txt
├── .gitignore
└── README.md

⚙️ Installation and Setup

1. Clone the repository

git clone https://github.com/rachita28/ai-memory-agent.git

2. Navigate to the project directory

cd ai-memory-agent

3. Install dependencies

python -m pip install -r requirements.txt

4. Configure environment variables

Create a .env file in the project root directory.

Add your NVIDIA API key:

NVIDIA_API_KEY=your_nvidia_api_key
LLM_PROVIDER=nvidia
NVIDIA_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b

If using the optional Groq provider, configure its API key as well:

GROQ_API_KEY=your_groq_api_key

Important: Never share or upload your actual API keys.

5. Run the application

python -m streamlit run app.py

The application will open in your browser.

💬 How to Use

Open the application.

Start a conversation with the AI agent.

Share information you want the agent to remember.

Upload PDF, DOCX, or TXT documents using the sidebar.

Click Process Documents.

Ask questions related to your uploaded documents.

Change the session ID to test memory across conversations.

🧪 Testing

Run the standalone RAG test:

python test_rag.py

This test checks document processing, context retrieval, and AI-generated answers.

🔐 Security

Store API keys in your local .env file.

Do not commit .env or expose API credentials.

Keep local database files and other private data out of public repositories.

🔮 Future Enhancements

Improved memory management and memory summarization.

Support for additional document formats.

Enhanced source citations for document-based answers.

More advanced memory search and retrieval.

Deployment with a cloud hosting platform.

👩‍💻 Author

Rachita Rathore

B.Tech Computer Science and Engineering

GitHub: rachita28

Built to explore intelligent AI agents, persistent memory, and Retrieval-Augmented Generation.