from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

splitter = CharacterTextSplitter(
    separator="",
    chunk_size=100,
    chunk_overlap=1
)

data = TextLoader("document_loader/notes.txt", encoding="utf-8")

docs = data.load()

text_chunks = splitter.split_documents(docs)

print(len(text_chunks))

for text_chunk in text_chunks:
    print(text_chunk.page_content)
    print("\n")
