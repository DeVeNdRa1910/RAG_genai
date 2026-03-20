from dotenv import load_dotenv
load_dotenv()

from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

# First we have to generate the embeddings

embedding_model = MistralAIEmbeddings(model="mistral-embed")

docs = [
    Document(
        page_content="Interstellar is a sci-fi movie about space exploration and survival.",
        metadata={"title": "Interstellar", "year": 2014, "genre": "Sci-Fi"}
    ),
    Document(
        page_content="The Dark Knight is a superhero movie focused on Batman and the Joker.",
        metadata={"title": "The Dark Knight", "year": 2008, "genre": "Action"}
    ),
    Document(
        page_content="3 Idiots is a comedy-drama about friendship and education in engineering college.",
        metadata={"title": "3 Idiots", "year": 2009, "genre": "Comedy-Drama"}
    )
]

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    persist_directory="chroma-db"
)

result = vectorstore.similarity_search("Genre of the 3 Idiots movie?", k=2)

for r in result:
    print(r.page_content)
    print(r.metadata)


retriver = vectorstore.as_retriever()

docs = retriver.invoke("Tell me about the Dark knight.")

for doc in docs:
    print(doc.page_content)