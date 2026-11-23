
"""
Streamlit Web Interface for AI Memory Agent
Features:
- Chat with AI
- Short-term and long-term memory
- PDF, DOCX and TXT document uploads
- RAG-based document question answering
- Voice input and output
"""

import os
import uuid
import streamlit as st

from agent_core import AIAgent


# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

IS_CLOUD = os.environ.get("STREAMLIT_SHARING_MODE") == "streamlit-community"

st.set_page_config(
    page_title="AI Memory Agent",
    page_icon="🧠",
    layout="wide"
)


# ─────────────────────────────────────────────
# Session State Initialization
# ─────────────────────────────────────────────

if "agent" not in st.session_state:
    st.session_state.agent = AIAgent()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "voice" not in st.session_state:
    st.session_state.voice = None

if "user_id" not in st.session_state:
    st.session_state.user_id = "user_001"

if "session_id" not in st.session_state:
    st.session_state.session_id = f"session_{uuid.uuid4().hex[:8]}"

if "listening" not in st.session_state:
    st.session_state.listening = False

if "voice_text" not in st.session_state:
    st.session_state.voice_text = None

if "processed_docs" not in st.session_state:
    st.session_state.processed_docs = {}

agent: AIAgent = st.session_state.agent


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────

with st.sidebar:

    st.header("⚙️ Settings")

    # User ID
    new_user_id = st.text_input(
        "👤 User ID",
        value=st.session_state.user_id
    )

    if new_user_id != st.session_state.user_id:
        st.session_state.user_id = new_user_id
        st.session_state.messages = []

    # Session ID
    new_session_id = st.text_input(
        "🔑 Session ID",
        value=st.session_state.session_id
    )

    if new_session_id != st.session_state.session_id:
        st.session_state.session_id = new_session_id
        st.session_state.messages = []

    st.divider()

    # ─────────────────────────────────────────
    # Document Upload (RAG)
    # ─────────────────────────────────────────

    st.subheader("📚 Knowledge Base")

    st.caption(
        "Upload documents and ask questions about their content."
    )

    uploaded_files = st.file_uploader(
        "Upload your documents",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        help="Supported formats: PDF, DOCX and TXT"
    )

    if st.button(
        "📥 Process Documents",
        use_container_width=True,
        disabled=not uploaded_files
    ):

        if not st.session_state.user_id.strip():
            st.error("Please enter a valid User ID.")

        else:
            successful_uploads = 0

            for uploaded_file in uploaded_files:

                try:
                    with st.spinner(
                        f"Processing {uploaded_file.name}..."
                    ):

                        chunks = agent.rag.add_document(
                            file_name=uploaded_file.name,
                            file_bytes=uploaded_file.getvalue(),
                            user_id=st.session_state.user_id
                        )

                    if chunks > 0:

                        successful_uploads += 1

                        user_docs = st.session_state.processed_docs.setdefault(
                            st.session_state.user_id, []
                        )

                        if uploaded_file.name not in user_docs:
                            user_docs.append(uploaded_file.name)

                        st.success(
                            f"✅ {uploaded_file.name}: {chunks} chunks stored"
                        )

                except Exception as e:
                    st.error(
                        f"Error processing {uploaded_file.name}: {e}"
                    )

            if successful_uploads:
                st.success(
                    f"Successfully processed {successful_uploads} document(s)!"
                )

    # Show processed documents in this browser session
    current_docs = st.session_state.processed_docs.get(
        st.session_state.user_id, []
    )

    if current_docs:
        with st.expander("📄 Processed Documents"):
            for document in current_docs:
                st.write(f"📄 {document}")

    st.caption(
        "Documents are stored in ChromaDB and retrieved using your User ID."
    )

    st.divider()

    # ─────────────────────────────────────────
    # Voice Mode
    # ─────────────────────────────────────────

    if IS_CLOUD:
        st.info("🔇 Voice mode disabled in cloud deployment")

    else:

        if st.button("🎙️ Toggle Voice Mode", use_container_width=True):

            if st.session_state.voice is None:

                with st.spinner("Loading voice model..."):

                    try:
                        from voice_processor import VoiceProcessor

                        st.session_state.voice = VoiceProcessor(
                            model_size="tiny"
                        )

                        st.success("🎙️ Voice mode ON!")

                    except Exception as e:
                        st.error(f"Voice error: {e}")
                        st.session_state.voice = None

            else:
                st.session_state.voice = None
                st.info("🔇 Voice mode OFF")

    st.divider()

    # ─────────────────────────────────────────
    # Memory Controls
    # ─────────────────────────────────────────

    st.subheader("🧠 Memory Controls")

    col1, col2 = st.columns(2)

    with col1:

        if st.button("🗑️ Clear Session", use_container_width=True):

            st.session_state.messages = []

            agent.memory.clear_short_term(
                st.session_state.session_id
            )

            st.success("Session cleared!")

    with col2:

        if st.button("💣 Wipe All Memory", use_container_width=True):

            agent.memory.delete_user_memories(
                st.session_state.user_id
            )

            agent.memory.clear_short_term(
                st.session_state.session_id
            )

            st.session_state.messages = []

            st.success("Chat memories cleared!")

            st.caption(
                "Uploaded knowledge documents are not deleted by this action."
            )

    st.divider()

    # ─────────────────────────────────────────
    # Memory Statistics
    # ─────────────────────────────────────────

    st.subheader("📊 Memory Stats")

    stats = agent.memory.get_memory_stats(
        user_id=st.session_state.user_id
    )

    st.metric("Episodic Memories", stats["episodic"])
    st.metric("Semantic Facts", stats["semantic"])

    # ─────────────────────────────────────────
    # Memory Viewer
    # ─────────────────────────────────────────

    st.divider()

    st.subheader("🔍 Memory Viewer")

    if st.button(
        "Show what I remember about you",
        use_container_width=True
    ):

        with st.spinner("Fetching memories..."):

            summary = agent.get_memory_summary(
                st.session_state.user_id
            )

        st.markdown(summary)


# ─────────────────────────────────────────────
# Main Chat Area
# ─────────────────────────────────────────────

st.title("🧠 AI Memory Agent")

st.caption(
    f"Chatting as **{st.session_state.user_id}** "
    f"· Session `{st.session_state.session_id}`"
)

st.info(
    "💡 You can chat normally, or upload documents in the sidebar "
    "and ask questions about their content."
)


# ─────────────────────────────────────────────
# Display Chat History
# ─────────────────────────────────────────────

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# ─────────────────────────────────────────────
# Voice Text Injection
# ─────────────────────────────────────────────

if st.session_state.voice_text:

    voice_input = st.session_state.voice_text

    st.session_state.voice_text = None

    st.session_state.messages.append({
        "role": "user",
        "content": voice_input
    })

    with st.spinner("Thinking..."):

        response = agent.chat(
            voice_input,
            st.session_state.user_id,
            st.session_state.session_id
        )

    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })

    if st.session_state.voice:
        st.session_state.voice.speak(response)

    st.rerun()


# ─────────────────────────────────────────────
# Text Chat Input
# ─────────────────────────────────────────────

if prompt := st.chat_input("Ask me anything..."):

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            response = agent.chat(
                prompt,
                st.session_state.user_id,
                st.session_state.session_id
            )

        st.markdown(response)

        if st.session_state.voice:
            st.session_state.voice.speak(response)

    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })


# ─────────────────────────────────────────────
# Voice Input Controls
# ─────────────────────────────────────────────

if st.session_state.voice and not IS_CLOUD:

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "🎤 Start Listening",
            use_container_width=True,
            disabled=st.session_state.listening
        ):

            st.session_state.listening = True
            st.rerun()

    with col2:

        if st.button(
            "⏹️ Stop",
            use_container_width=True,
            disabled=not st.session_state.listening
        ):

            st.session_state.listening = False
            st.rerun()

    if st.session_state.listening:

        with st.spinner("🎙️ Listening... Speak now!"):

            try:
                import time

                voice_text = st.session_state.voice.record_audio(
                    duration=5
                )

                st.success(f"✅ Heard: '{voice_text}'")

                st.session_state.voice_text = voice_text

                st.session_state.listening = False

                time.sleep(0.5)

                st.rerun()

            except Exception as e:

                st.error(f"❌ Voice error: {str(e)}")

                st.session_state.listening = False
