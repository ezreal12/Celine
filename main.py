
from langchain_community.chat_models import ChatOllama
from langgraph.graph import START,END, StateGraph
from typing_extensions import List,TypedDict
import file_util
import master_agent, code_listup_agent, new_code_agent
import datetime

def log(msg):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {str(msg)}")

# Define LLM
llama3 = ChatOllama(model="llama3", temperature=0)
llama3_json = ChatOllama(model="llama3", format='json', temperature=0)

master_agent = master_agent.get_master_agent_chain(llama3)
code_listup_agent = code_listup_agent.get_code_list_agent(llama3_json)
new_code_agent = new_code_agent.get_new_code_agent_chain(llama3)
# State Definition
class GraphState(TypedDict):
    project_root: str
    order: str
    list: str
    plan: str
    new_file: List[str]
    update_file: List[str]


def input_master(state):
    log("input_master")
    order = state["order"]
    list = state["list"]
    project_root = state["project_root"]
    plan = master_agent.invoke({"order": order, "list": list, "project_root": project_root})
    return {"plan": plan}

def code_listup(state):
    plan = state["plan"]
    project_root = state["project_root"]
    log(plan)
    log("code_listup START ----------")
    code_list = code_listup_agent.invoke({"plan": plan, "project_root": project_root})
    log(code_list)
    log("code_listup END ----------")
    return {"new_file": code_list['new_file'], "update_file": code_list['update_file']}

def create_new_code(state):
    log("create_new_code START ----------")
    order = state["order"]
    plan = state["plan"]
    new_file = state["new_file"]
    for file in new_file:
        log("create_new_code : " + file)
        new_code = new_code_agent.invoke({"file_name": file, "order": order, "plan": plan})
        file_util.create_source_file(file,new_code,False)
    log("create_new_code END ----------")
    return

# Workflow Configuration
workflow = StateGraph(GraphState)
workflow.add_node("input_master", input_master)
workflow.add_node("code_listup", code_listup)
workflow.add_node("create_new_code", create_new_code)

workflow.add_edge(START,"input_master")
workflow.add_edge("input_master","code_listup")
workflow.add_edge("code_listup","create_new_code")
workflow.add_edge("create_new_code", END)

bot = workflow.compile()

# Execution Function
def run_agent(order,list,project_root):
    log('run_agent')
    output = bot.invoke({"order": order, "list": list, "project_root": project_root})
    return output

# Test
if __name__ == "__main__":
#run_agent("What is Hello World?")
    #project_path = input("파일 경로 입력: ").strip()
    project_path = '/home/ubuntu/test_dir'
    py_files = file_util.get_all_source_files(project_path)
    file_list_str = file_util.group_py_files_by_directory(py_files)
    order_str = input("명령어 입력 : ").strip()
    run_agent(order_str,file_list_str,project_path)
    #run_agent(order_str)
    