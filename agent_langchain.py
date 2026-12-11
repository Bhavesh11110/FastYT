from langchain_groq import ChatGroq
import re
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from components.vector_store_db import load_database, database
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-120b",
)

# embed_model_hf = HuggingFaceEmbeddings(
#     model='Qwen/Qwen3-Embedding-0.6B'
# )

DB_PATH = Path("faiss_index")
URL_FILE = DB_PATH / "youtube_url.txt"


def get_database(youtube_url):

    index_exists = (
        (DB_PATH / "index.faiss").exists()
        and (DB_PATH / "index.pkl").exists()
    )

    if (
        index_exists
        and URL_FILE.exists()
        and URL_FILE.read_text().strip() == youtube_url.strip()
    ):
        print("Loading existing database...")
        return load_database()

    else:
        print("Creating new database...")
        database(youtube_url)
        URL_FILE.write_text(youtube_url.strip())
        return load_database()


chat_history = []

prompt = ChatPromptTemplate([
    ('system', '''
      You are a helpful assistant.
      The user asks the query and you have to use the context to answer it If the user is asking related to this context .
      otherwise Just try to answer in a normal way.
      and particularly if the user talks about something other than general talk just say shortage of context or these things not things are not mentioned in the YouTube video ,
      Use the following context \n
      {context}
       to answer this query \n
       {query}'''),
    MessagesPlaceholder(variable_name='chat_history'),
    ('human','{query}')
])


def format_docs(docs):
    context = "\n\n".join(doc.page_content for doc in docs)
    return context


parser = StrOutputParser()


def clean_output(text):
    # Remove literal \n and replace with spaces
    text = text.replace("\\n", "\n")

    # Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)

    # Remove Markdown bold and italic markers
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
    text = re.sub(r'\*(.*?)\*', r'\1', text)

    # Remove extra spaces
    text = re.sub(r'[ \t]+', ' ', text)

    # Remove excessive newlines
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


clean_answer = RunnableLambda(clean_output)


def get_chain(youtube_url):

    db = get_database(youtube_url)

    retriever = MultiQueryRetriever.from_llm(
        retriever=db.as_retriever(
            search_kwargs={"k": 2},
            search_type="mmr"
        ),
        llm=model,
    )

    parallel_chain = RunnableParallel({
        'context': (lambda x: x['query']) | retriever | RunnableLambda(format_docs),
        'query': (lambda x: x['query']) | RunnablePassthrough(),
        'chat_history': (lambda x: x['chat_history'])
    })

    chain = parallel_chain | prompt | model | parser | clean_answer

    return chain