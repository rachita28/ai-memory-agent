
from dotenv import load_dotenv
load_dotenv()

from agent_core import AIAgent

# Initialize the AI agent
agent = AIAgent()

# Read the sample document
with open("AI_Test_Document.txt", "rb") as file:
    file_bytes = file.read()

# Store document in ChromaDB
chunks = agent.rag.add_document(
    file_name="AI_Test_Document.txt",
    file_bytes=file_bytes,
    user_id="test_user"
)

print("\nDocument uploaded successfully!")
print("Chunks stored:", chunks)

# Ask a question about the document
question = "What does RAG stand for?"

print("\nQuestion:", question)

# Retrieve relevant document chunks
context = agent.rag.retrieve_context(
    query=question,
    user_id="test_user",
    k=4
)

print("\nRetrieved document context:")
for item in context:
    print("-", item)

# Ask the agent
print("\nAI Agent Answer:")
answer = agent.chat(
    question,
    user_id="test_user",
    session_id="rag_test_session"
)

print(answer)
