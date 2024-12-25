from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings
import file_util
import str_util
import code_read_agent
import datetime
import os
from dotenv import load_dotenv
import code_query_rag

# Load environment variables
load_dotenv(override=True)

def log(msg):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {str(msg)}")

# Initialize LLM
base_url = os.getenv('BASE_URL')
code_read_llm = ChatOllama(base_url=base_url, model="llama3:latest", num_predict=32768, temperature=0)
code_json_llm = ChatOllama(base_url=base_url, model="llama3:latest", format='json', temperature=0)
code_read_agent = code_read_agent.get_code_read_chain(code_json_llm)
ollama_embeddings = OllamaEmbeddings(base_url=base_url, model="nomic-embed-text:latest")



def read_file(state):
    old_doc = state.get("project_doc", None)
    if old_doc is None:
        log("read_file old_doc is None")
        new_doc = []
        project_root = state["project_root"]
        source_file = state["source_file"]
        if len(source_file) == 0:
            log("read_file source_file is empty")
            return {"project_doc": new_doc}
        docs_file_name = str_util.replace_slashes(project_root)
        for file_path in source_file:
            log(file_path)
            file_str = file_util.read_file_to_string(file_path)
            file_str = str_util.remove_newlines(file_str)
            new_page = code_read_agent.invoke({"file_name": file_path, "file_text": file_str})
            log(len(new_page['functions']))
            for function_doc in new_page['functions']:
                new_doc.append(function_doc)
            
        #file_util.save_object(new_doc, docs_file_name)
        vectorestore = code_query_rag.create_docs(new_doc,ollama_embeddings)  
        retriever = code_query_rag.create_retrieval(vectorestore,code_read_llm)
        #test_q = "What is the source code that serves as the main program in this project?"
        test_q = "app.py"
        test_str = retriever.invoke(test_q)
        log(f"test_str : {test_str}")
        log(f"read_file New Create Docs File : {docs_file_name}")
        return {"project_doc": new_doc}
    else:
        log("read_file old_doc is not None")
        return {"project_doc": old_doc}

if __name__ == "__main__":
    # Test parameters
    project_root = os.getenv('PROJECT_PATH')  # 하드코딩된 프로젝트 경로 입력
    ignore_list = os.getenv('IGNORE_LIST', [])  # 필요한 경우 무시할 파일/폴더 목록 추가
    
    # Get source files
    source_files = file_util.get_all_source_files(project_root, ignore_list=ignore_list)
    log(f"Found source files: {source_files}")
    
    # Prepare test state
    test_state = {
        "project_doc": None,
        "project_root": project_root,
        "source_file": source_files
    }
    
    # Run read_file function
    result = read_file(test_state)
    
    # Print result
    log("Test Result:")
    log(result['project_doc'])
