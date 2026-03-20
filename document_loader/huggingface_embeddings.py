from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
)

texts = [
    "Hello this is devendra",
    "Hello you are the chatGPT",
    "And you are very helpful"
]

vector = embeddings.embed_documents(texts)
