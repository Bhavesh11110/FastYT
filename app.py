import streamlit as st
import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage

st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="centered"
)

load_dotenv()

for key in ["GROQ_API_KEY", "GOOGLE_API_KEY"]:
    try:
        if key in st.secrets:
            os.environ[key] = str(st.secrets[key])
    except Exception:
        pass

from agent_langchain import get_chain


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None


# Sidebar
with st.sidebar:
    st.title("🤖 FastYT")

    st.subheader("YouTube Video")

    youtube_url = st.text_input(
        "Enter YouTube URL",
        placeholder="https://www.youtube.com/watch?v=..."
    )

    if st.button("Process Video", use_container_width=True):

        if not youtube_url.strip():
            st.warning("Please enter a YouTube URL.")

        else:
            try:
                with st.spinner("Extracting transcript and creating vector database..."):

                    st.session_state.rag_chain = get_chain(youtube_url.strip())

                    st.session_state.messages = []
                    st.session_state.video_url = youtube_url

                st.success("Video processed successfully!")

            except Exception as e:
                st.error(f"Error processing video: {e}")

    st.divider()

    if st.button("Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# Main interface
st.title("Chat with your Podcast 🎧")
st.caption("Ask questions about your YouTube video.")


# Show chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Chat only after video processing
if st.session_state.rag_chain is None:

    st.info("Enter a YouTube URL in the sidebar and click Process Video.")

else:

    user_input = st.chat_input("Ask something about the podcast...")

    if user_input:

        history = []

        for message in st.session_state.messages:
            if message["role"] == "user":
                history.append(HumanMessage(content=message["content"]))
            else:
                history.append(AIMessage(content=message["content"]))

        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):

            try:
                with st.spinner("Searching transcript and generating answer..."):

                    response = st.session_state.rag_chain.invoke({
                        "query": user_input,
                        "chat_history": history
                    })

                st.markdown(response)

                st.session_state.messages.append({
                    "role": "user",
                    "content": user_input
                })

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response
                })

            except Exception as e:
                st.error(f"Something went wrong: {e}")