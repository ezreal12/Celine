from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

def get_master_agent_chain(llm):
    master_prompt = PromptTemplate(
        template="""
        
        <|begin_of_text|>

        <|start_header_id|>system<|end_header_id|>

        You are an experienced software developer.

        Your job is to analyze the source files in a directory and develop detailed instructions on how to modify specific files to meet the client's request.
        
        If you modify specific files, include the absolute path of each file.
        If necessary, create new files to fulfill the requirements, and include the absolute path of each newly created file.
        
        Client Request: {order}
        Project root directory to work in: {project_root}
        Source File List: {list}
        
        Make your work plan specific so that a junior developer can code right away by just referring to your plan.

        <|eot_id|>

        <|start_header_id|>assistant<|end_header_id|>
        
        """,
        input_variables=["order","list","project_root"],
    )

    # Chain
    chain = master_prompt | llm | StrOutputParser()
    return chain