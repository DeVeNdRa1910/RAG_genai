from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

data = PyPDFLoader("document_loader/Sharma_logistics.pdf")

docs = data.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=10000,
    chunk_overlap=20,
)

chunks = splitter.split_documents(docs)

print(chunks)

# print(docs[0].page_content)
