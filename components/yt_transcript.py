from langchain_youtube import YouTubeVideoRetriever, YouTubeTranscriptRetriever
from dotenv import load_dotenv

load_dotenv()

retrieverYT = YouTubeTranscriptRetriever(
    languages=["en"],
    # chunk_size=1000,
)

def transcript_text(youtube_url):
    text = retrieverYT.invoke(youtube_url)
    return text