from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from components.yt_transcript import transcript_text
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
)


def database(youtube_url):

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000)

    # Pass the URL to your YouTube transcript function
    documents = transcript_text(youtube_url)

    chunks = splitter.split_documents(documents)

    db = FAISS.from_documents(
        documents=chunks,
        embedding=embedding_model
    )

    db.save_local("faiss_index")


def load_database():

    db = FAISS.load_local(
        "faiss_index",
        embedding_model,
        allow_dangerous_deserialization=True
    )

    return db


if __name__ == "__main__":
    database("https://youtu.be/3pG8Hgq3Z8M")