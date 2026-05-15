from langchain_community.document_loaders import PyPDFLoader
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.tools import tool

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
import uuid
globals()["uuid"] = uuid



def load_documents(folder_path):
    docs = []
    for file in os.listdir(folder_path):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(folder_path, file))
            docs.extend(loader.load())
    return docs

documents = load_documents("data")




text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(documents)
# print("Splitting documents...",chunks[:10000])



embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)
# print(embeddings.embed_query("Hello world!"))
vectorstore = FAISS.from_documents(chunks, embeddings)
# if os.path.exists("vectordb"):
#     vectorstore = FAISS.load_local("vectordb", embeddings)
# else:
#     vectorstore = FAISS.from_documents(chunks, embeddings)
#     vectorstore.save_local("vectordb")


retriever = vectorstore.as_retriever(search_kwargs={"k": 3})



llm = ChatOllama(
    model="llama3",
    temperature=0
)



@tool
def document_search(query: str) -> str:
    """Use this to answer questions from local PDFs or documents."""
    docs = retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
    Answer ONLY from the context below.
    If not found, say "I don't know".

    Context:
    {context}

    Question:
    {query}
    """

    return str(llm.invoke(prompt))