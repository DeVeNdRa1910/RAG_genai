from dotenv import load_dotenv
load_dotenv()

from langchain_mistralai import ChatMistralAI
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load the notes.txt file

text_loader = TextLoader("document_loader/notes.txt", encoding="utf-8")

text_docs = text_loader.load()

# Load Sharma_logistics.pdf

pdf_loader = PyPDFLoader("document_loader/Sharma_logistics.pdf")

pdf_docs = pdf_loader.load()

# Creating the text splitter or creating the chunks of the documens

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)

chunks = splitter.split_documents(pdf_docs)

# Creaeting the prompt using the prompt template

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an AI that summarizes the text"),
    ("human", "{data}")
])

final_prompt = prompt.invoke(
    {
        "data": chunks,
    }
)

# Invoking the llm

model = ChatMistralAI(model="mistral-small-2506")

response = model.invoke(final_prompt)

print(response.content)
