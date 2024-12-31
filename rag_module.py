from dotenv import load_dotenv
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import Chroma

 
# 사용 : docs = ensemble_retriever.invoke(question)
def create_retriever(docs_list,embedding_model):
    # vector 리트리버 metadatas=[{"source": 2}] * len(docs_list)
    chroma_vectorstore = Chroma.from_texts(
        docs_list, embedding_model, 
    )
    chroma_retriever = chroma_vectorstore.as_retriever(search_kwargs={"k": 1})
    # BM25 리트리버 metadatas=[{"source": 1}] * len(docs_list)
    bm25_retriever = BM25Retriever.from_texts(
        docs_list, 
    )
    bm25_retriever.k = 1
    # ensemble 리트리버 (앙상블 리트리버)
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, chroma_retriever], weights=[0.5, 0.5]
    )
    return ensemble_retriever