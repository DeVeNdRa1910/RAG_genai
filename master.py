from dotenv import load_dotenv
load_dotenv()

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

# Initialize the Embedding model
embeddings_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
)

# fetch created vector db
vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings_model
)

# creating the retriever
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwarg={
        "k": 4,
        "fetch_k": 10,
        'lambda_mult': 0.5
    }
)

# Initializing the LLM model
llm = ChatMistralAI(model="mistral-small-2506")

# creating the prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", """You are a helpful AI assistant.

        Use ONLY the provided context to answer the question.

        If the answer is not present in the context,
        say: "I could not find the answer in the document."
        """),
        ("human", """
        Context: {context}
         
        Question: {question}
        """)
    ]
)

print("Rag is created")

print("press 0 for exit")

while True:
    query = input("you: ")
    if query == "0":
        break
    docs = retriever.invoke(query)

    context = "\n\n".join([doc.page_content for doc in docs])

    final_prompt = prompt.invoke(
        {
            "context": context,
            "question": query
        }
    )

    response = llm.invoke(final_prompt)

    print(f"\n AI: {response.content}")