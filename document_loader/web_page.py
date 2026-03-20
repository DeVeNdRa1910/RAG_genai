from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import TokenTextSplitter

url = ["https://www.apple.com/in/macbook-pro/", "https://www.samsung.com/in/smartphones/galaxy-s25/"]

web_page_loader = WebBaseLoader(url)

web_page_docs = web_page_loader.load()

splitter = TokenTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 10
)

splitted_docs = splitter.split_documents(web_page_docs)

# print(web_page_docs[0].page_content)

# print(len(web_page_docs))     

print(splitted_docs)
print(len(splitted_docs))