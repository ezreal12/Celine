
from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings
from langgraph.graph import START,END, StateGraph
from typing_extensions import List,TypedDict
import file_util, str_util, log_util
import master_agent_module, code_listup_agent, new_code_agent, code_fix_agent,translator_agent_module
import code_read_agent, code_update_agent, rag_module

from dotenv import load_dotenv
import os

#### TODO !!!
# 1. 마스터 에이전트에 사용자 요구사항을 최우선시할것, 애매한 소스코드를 작성하지 말고 구체적으로 실제 있는 소스코드를 참고하여 플랜을 작성하도록 강요할것
# 2. 사용자에게 피드백 요청 전에 자체적으로 사용자 요구사항과 플랜을 비교하여 자체 피드백 or pass 구조를 1번 거치자.


# Load environment variables
load_dotenv(override=True)

def log(msg):
    log_util.log(msg,save_to_file=True)

# Define LLM 
# num_predict = 32768,
base_url = os.getenv('BASE_URL')
high_level_model = ChatOllama(base_url=base_url, model="gemma2:27b-instruct-q6_K", temperature=0, num_predict = 32768)
high_level_model_json = ChatOllama(base_url=base_url, model="gemma2:27b-instruct-q6_K", temperature=0, format='json')
low_level_model = ChatOllama(base_url=base_url, model="gemma2:2b", temperature=0)
low_level_model_json = ChatOllama(base_url=base_url, model="gemma2:2b", temperature=0, format='json')
#nomic-embed-text:latest
embedding_model = "snowflake-arctic-embed2:latest"
embedding = OllamaEmbeddings(base_url=base_url, model=embedding_model)

human_feedback = None
mode = None # 1 = Request , 2 = Error Debug

master_agent = master_agent_module.get_master_agent_chain(high_level_model)
master_replan_agent = master_agent_module.get_redefine_feedback_agent(high_level_model)
master_error_fix_agent = master_agent_module.get_error_fix_agent(high_level_model)

user_request_agent = master_agent_module.get_user_request_chain(low_level_model_json)
error_log_agent = master_agent_module.get_err_log_detail_chain(low_level_model_json)

code_compress_agent = code_read_agent.get_code_compress_chain(high_level_model)
code_listup_agent = code_listup_agent.get_code_list_agent(high_level_model_json)
new_code_agent = new_code_agent.get_new_code_agent_chain(high_level_model)
code_update_agent = code_update_agent.get_update_code_agent_chain(high_level_model)
code_fix_agent = code_fix_agent.get_fix_code_agent_chain(high_level_model)
code_read_agent = code_read_agent.get_code_read_chain(high_level_model)
translator_agent = translator_agent_module.get_translator_agent_chain(low_level_model)
# State Definition
class GraphState(TypedDict):
    project_doc: str
    project_root: str
    order: str
    order_detail: str
    order_detail_list: List[str]
    plan: str
    need_read_file: bool
    source_file: List[str]
    new_file: List[str]
    update_file: List[str]

def print_state(state):
    log("Current State Contents:")
    print("-" * 50)
    for key, value in state.items():
        print(f"📌 {key}:")
        if isinstance(value, list):
            if not value:
                print("   Empty list")
            else:
                for item in value:
                    print(f"   • {item}")
        else:
            if value:
                print(f"   {value}")
            else:
                print("   Empty")
    print("-" * 50)

def analyze_user_requests(state):
    order = state["order"]
    global mode
    log(f"analyze_user_requests 함수 시작, order: {order}, mode: {mode}")
    if mode == "1":
        user_request_list = user_request_agent.invoke({"user_requirement": order})
        log(f"user_request_list : {user_request_list}")
        user_request_str = str_util.format_string_list(user_request_list['requirement'])
        log(f"user_request_list 생성 완료, requirement: {user_request_list['requirement']}")
        return {"order_detail_list": user_request_list['requirement'], "order_detail": user_request_str}
    else:
        err_log = error_log_agent.invoke({"err_log": order})
        err_log_str = str_util.format_string_list(err_log['error_file_list'])
        log(f"err_log 생성 완료, error_file_list: {err_log['error_file_list']}")
        return {"order_detail_list": err_log['error_file_list'], "order_detail": err_log_str}
    

def read_file(state):
    order_detail_list = state["order_detail_list"]
    source_file = state["source_file"]
    project_root = state["project_root"]
    docs_file_name = str_util.replace_slashes(project_root)
    old_doc_list = file_util.load_object(docs_file_name)
    
    log("read_file 함수 시작")
    log(f"order_detail_list: {order_detail_list}")
    log(f"source_file: {source_file}")
    log(f"project_root: {project_root}")
    log(f"docs_file_name: {docs_file_name}")
    
    if len(source_file) == 0:
        log("source_file이 비어있습니다. 빈 project_doc 반환")
        return {"project_doc": ""}
    
    need_new_create_doc = True
    if old_doc_list != None and len(old_doc_list) > 0:
        log("이전에 작성된 프로젝트 문서가 있습니다.")
        user_input = input("문서를 갱신하시겠습니까? (y/n) : ").strip()
        if user_input.lower() != "y":
            need_new_create_doc = False
            log("사용자가 문서 갱신을 원하지 않습니다.")
            
    if (old_doc_list == None) and (need_new_create_doc == True):
        log("새로운 문서 생성 시작")
        docs_list = []
        save_doc_file_list = []
        for file_path in source_file:
            log(f"파일 처리 중: {file_path}")
            file_str = file_util.read_file_to_string(file_path)
            file_str = str_util.remove_newlines(file_str)
            llm_document = code_read_agent.invoke({"file_name": file_path, "file_text": file_str})
            new_doc = {'file_name': file_path, 'file_text': file_str, 'document': llm_document}
            docs_list.append(llm_document)
            save_doc_file_list.append(new_doc)
        retriver = rag_module.create_retriever(docs_list,embedding)
        file_util.save_object(save_doc_file_list,docs_file_name)
        log(f"새로운 문서 생성 완료, docs_list 길이: {len(docs_list)}")
    elif (old_doc_list != None) and (need_new_create_doc == True):
        log("부분 갱신 시작")
        docs_list = []
        save_doc_file_list = []
        for file_path in source_file:
            log(f"파일 처리 중: {file_path}")
            file_str = file_util.read_file_to_string(file_path)
            file_str = str_util.remove_newlines(file_str)
            old_doc = file_util.get_item_by_file_name(file_path, old_doc_list)
            if old_doc != None and old_doc['file_text'] == file_str:
                llm_document = old_doc['document']
                log(f"기존 문서와 동일하여 LLM 스킵, file_path: {file_path}")
            else:
                llm_document = code_read_agent.invoke({"file_name": file_path, "file_text": file_str})
                log(f"문서 갱신 필요, LLM 호출, file_path: {file_path}")
            new_doc = {'file_name': file_path, 'file_text': file_str, 'document': llm_document}
            docs_list.append(llm_document)
            save_doc_file_list.append(new_doc)
        retriver = rag_module.create_retriever(docs_list,embedding)
        file_util.save_object(save_doc_file_list,docs_file_name)
        log(f"부분 갱신 완료, docs_list 길이: {len(docs_list)}")
    else:
        log("기존 문서 사용")
        docs_list = []
        for old_doc in old_doc_list:
            docs_list.append(old_doc['document'])
        retriver = rag_module.create_retriever(docs_list,embedding)
        log(f"기존 문서 사용 완료, docs_list 길이: {len(docs_list)}")

    log("RAG 쿼리 시작")
    rag_doc_str = ""
    for query in order_detail_list:
        log(f"쿼리 처리 중: {query}")
        docs = retriver.invoke(query)
        log(f"docs : {docs}")
        for doc in docs:
            new_rag_doc_str = doc.page_content
            log(f"new_rag_doc_str : {new_rag_doc_str}")
            rag_doc_str = code_compress_agent.invoke({"doc1": rag_doc_str, "doc2": new_rag_doc_str})
            log(f"rag_doc_str : {rag_doc_str}")
    log(f"RAG 쿼리 완료, 최종 문서 길이: {len(rag_doc_str)}")
    log("read_file 함수 종료")
    return {"project_doc": rag_doc_str}
        

    
def input_master(state):
    global mode
    if mode == "1":
        result = mode_request(state)
    else:
        result = mode_error_fix(state)
    return result


def mode_error_fix(state):
    global human_feedback
    log("mode_error_fix")
    log_surmmury = state["order_detail"]
    project_doc = state["project_doc"]
    project_root = state["project_root"]
    plan = master_error_fix_agent.invoke({"err_log": log_surmmury, "project_doc": project_doc, "project_root": project_root})
    return {"plan": plan}


def mode_request(state):
    global human_feedback
    log("mode_request")
    order_detail = state["order_detail"]
    project_doc = state["project_doc"]
    project_root = state["project_root"]
    log(f"order_detail : {order_detail}")
    log(f"project_doc : {project_doc}")
    log(f"project_root : {project_root}")
    if human_feedback is None:
        plan = master_agent.invoke({"order": order_detail, "project_doc": project_doc, "project_root": project_root})
    else:
        old_plan = state.get("plan", "")
        log("피드백 발견 "+ human_feedback)
        plan = master_replan_agent.invoke({"order": order_detail, "project_doc": project_doc, "project_root": project_root, "feedback": human_feedback,"plan": old_plan})
    return {"plan": plan}


def check_master_plan(state):
    global human_feedback
    log("check_master_plan START ----------")
    plan = state["plan"]
    log(f"plan : {plan}")
    print("---------- 플랜 시작 ----------")
    trans_plan = translator_agent.invoke({"documents": plan})
    print(trans_plan)
    print("---------- 플랜 종료 ----------")
    user_input = input("피드백 입력(없을시 pass 입력) : ").strip()
    
    if user_input == "pass":
        human_feedback = None
        return "True"
    else:
        human_feedback = user_input
        return "False"


def code_listup(state):
    plan = state["plan"]
    project_root = state["project_root"]
    source_file = state["source_file"]
    log(plan)
    log("code_listup START ----------")
    code_list = code_listup_agent.invoke({"plan": plan, "project_root": project_root})
    log(source_file)
    log(code_list)
    result = file_util.categorize_files(source_file, code_list['file_list'])
    log("code_listup END ----------")
    log(result)
    return {"new_file": result['new_file'], "update_file": result['update_file']}

def update_code(state):
    log("update_code START ----------")
    order_detail = state["order_detail"]
    plan = state["plan"]
    update_file = state["update_file"]
    for file in update_file:
        log("update_code : " + file)
        file_text = file_util.read_file_to_string(file)
        new_code = code_update_agent.invoke({"file_name": file, "order": order_detail, "plan": plan,"file_text": file_text})
        log({file: new_code})
        if file_util.is_pass_source(new_code) is True:
            continue
        new_code = file_util.extract_text_between_backticks(new_code)
        file_util.write_source_file(file,new_code,False)
    log("update_code END ----------")
    return

def create_new_code(state):
    log("create_new_code START ----------")
    order_detail = state["order_detail"]
    plan = state["plan"]
    new_file = state["new_file"]
    for file in new_file:
        log("create_new_code : " + file)
        new_code = new_code_agent.invoke({"file_name": file, "order": order_detail, "plan": plan})
        log({file: new_code})
        new_code = file_util.extract_text_between_backticks(new_code)
        file_util.write_source_file(file,new_code,False)
    log("create_new_code END ----------")
    return

def fix_code(state):
    log("fix_code START ----------")
    order_detail = state["order_detail"]
    plan = state["plan"]
    sorce_list = state["new_file"] + state["update_file"]
    for file in sorce_list:
        file_text = file_util.read_file_to_string(file)
        new_code = code_fix_agent.invoke({"file_name": file, "order": order_detail, "plan": plan,"file_text": file_text})
        log({file: new_code})
        if file_util.is_pass_source(new_code) is True:
            continue
        new_code = file_util.extract_text_between_backticks(new_code)
        file_util.write_source_file(file,new_code,False)
    log("fix_code END ----------")
    return



# Workflow Configuration
workflow = StateGraph(GraphState)
workflow.add_node("analyze_user_requests", analyze_user_requests)
workflow.add_node("read_file", read_file)
workflow.add_node("input_master", input_master)
workflow.add_node("code_listup", code_listup)
workflow.add_node("create_new_code", create_new_code)
workflow.add_node("update_code", update_code)
workflow.add_node("fix_code", fix_code)
workflow.add_node("print_state", print_state)

workflow.add_edge(START,"analyze_user_requests")
workflow.add_edge("analyze_user_requests","read_file")
workflow.add_edge("read_file","input_master")
workflow.add_conditional_edges(
    "input_master",
    check_master_plan,
    {
        "True": "code_listup",
        "False": "input_master"
    }
)
workflow.add_edge("code_listup","create_new_code")
workflow.add_edge("create_new_code", "update_code")
workflow.add_edge("update_code", "fix_code")
workflow.add_edge("fix_code", "print_state")
workflow.add_edge("print_state", END)

bot = workflow.compile()

# Execution Function
def run_agent(order,file_list,project_root):
    log('run_agent')
    output = bot.invoke({"order": order,"source_file": file_list,"project_root": project_root})
    return output

# Test
if __name__ == "__main__":
#run_agent("What is Hello World?")
    project_path = os.getenv('PROJECT_PATH')
    ignore_list = os.getenv('IGNORE_LIST', [])
    log(f"base_url : {base_url}")
    log(f"project_path : {project_path}")
    log(f"ignore_list : {ignore_list}")
    file_list = file_util.get_all_source_files(project_path, ignore_list=ignore_list)
    log(f"file_list : {file_list}")
    mode = input("모드 입력(1: 요청, 2: 오류디버깅) : ").strip()
    switch_mode = {
        "1": "명령어 입력 : ",
        "2": "오류 스택 입력 : "
    }
    mode_str = switch_mode.get(mode, None)
    if mode_str is None:
        print("잘못된 모드입니다.")
        exit(1)
    if mode == "1":
        order_str = input(mode_str).strip()
    else:
        order_str = file_util.read_file_to_string("./error_log.txt")

    run_agent(order_str,file_list,project_path)
    #run_agent(order_str)
    