import streamlit as st
from typing import List, Tuple
# Import the functions from your fixed RAG module
from chatbot import initialize_pinecone_index, generate_response

# --- 1. CONFIGURATION AND INITIALIZATION ---

st.set_page_config(
    page_title="Gemini RAG Chatbot",
    layout="centered"
)

# Use Streamlit's resource caching to ensure Pinecone index is initialized only once
@st.cache_resource
def setup_chatbot():
    """Initializes the Pinecone index object."""
    try:
        # Calls the function in chatbot.py
        index = initialize_pinecone_index()
        return index
    except Exception as e:
        # Display initialization errors prominently
        st.error(f"Error initializing RAG components. Check your API keys and index configuration. Error: {e}")
        return None

# Initialize and cache the Pinecone Index
pinecone_index = setup_chatbot()

# --- 2. STREAMLIT UI SETUP ---

st.title("Conversational RAG Chatbot 💬")
st.caption("Powered by Google Gemini and Pinecone v3")

# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Hello! Ask me a question about the documents I was trained on."}
    ]

# --- 3. DISPLAY CHAT HISTORY ---

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# --- 4. HANDLE USER INPUT AND GENERATE RESPONSE ---

if prompt := st.chat_input("Ask a question about the documents..."):
    if not pinecone_index:
        st.warning("Chatbot is not fully initialized. Please fix the setup errors above.")
    else:
        # A. Add user message to session state and display
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        # B. Prepare history for the RAG call (as a list of (q, a) tuples)
        # We start from index 1 to skip the initial greeting message.
        history_for_rag: List[Tuple[str, str]] = []
        
        # Iterate through messages in pairs (user, assistant)
        # The last user message is the current prompt, so we stop before it.
        for i in range(1, len(st.session_state.messages) - 1, 2):
            user_msg = st.session_state.messages[i]
            ai_msg = st.session_state.messages[i + 1]
            history_for_rag.append((user_msg["content"], ai_msg["content"]))
        
        # C. Generate the model's response
        with st.chat_message("assistant"):
            with st.spinner("Thinking and retrieving context..."):
                try:
                    # Call your modified backend logic from chatbot.py
                    answer = generate_response(pinecone_index, prompt, history_for_rag)
                    st.write(answer)
                except Exception as e:
                    error_message = "An error occurred during response generation. Check your API keys and index connection."
                    st.error(f"{error_message} Details: {e}")
                    answer = error_message
        
        # D. Add assistant response to session state
        st.session_state.messages.append({"role": "assistant", "content": answer})