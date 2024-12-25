from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain.chains.query_constructor.schema import AttributeInfo
from langchain.retrievers.self_query.base import SelfQueryRetriever


def create_docs(json_docs_list,ollama_embeddings):
    print(f"json_docs_list: {json_docs_list}")
    docs = []
    for json_doc in json_docs_list:
        print(f"json_doc: {json_doc}")
        doc = Document(
            page_content=json_doc['description'],
            metadata={
                "filename": json_doc['filename'],
                "function_name": json_doc['function_name'],
                "parameters": json_doc['parameters'],
                "dependencies": ""
            }
        )
        docs.append(doc)
    print(f"Created documents: {docs}")
    # snowflake-arctic-embed2:latest, nomic-embed-text:latest 
    # ollama_embeddings = OllamaEmbeddings(model="snowflake-arctic-embed2:latest",)
    # persist_directory="chroma_self_query_store",
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=ollama_embeddings,
    )
    print(f"Created vectorstore: {vectorstore}")
    return vectorstore

def create_retrieval(vectorstore,llm):
    metadata_field_info = [
        AttributeInfo(
            name="filename",
            description="The absolute path of the file containing the function.",
            type="string",
        ),
        AttributeInfo(
            name="function_name",
            description="The name of the function.",
            type="string",
        ),
        AttributeInfo(
            name="parameters",
            description="The parameters of the function, including each parameter's name and type.",
            type="string",
        ),
        AttributeInfo(
            name="dependencies",
            description="A list of external libraries the function depends on.",
            type="string",
        ),
    ]
    document_content_description = "A brief description of the function."
    print(f"Metadata field info: {metadata_field_info}")
    print(f"Document content description: {document_content_description}")
    retriever = SelfQueryRetriever.from_llm(
        llm,
        vectorstore,
        document_content_description,
        metadata_field_info,
        verbose=False
    )
    
    #print(f"Created retriever: {retriever}")
    return retriever