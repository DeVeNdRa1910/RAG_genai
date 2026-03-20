# load pdf
# split into chunks
# create the embeddings
# store into chroma

from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


# loading the pdf
pdf_loader = PyPDFLoader("document_loader/Sharma_logistics.pdf")

pdf_docs = pdf_loader.load()

# creating the chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)

chunks = splitter.split_documents(pdf_docs)

# Initializing the embedding model
huggingface_embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
)

# Storing the embedding in the chroma db
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=huggingface_embedding,
    persist_directory="chroma_db"
)