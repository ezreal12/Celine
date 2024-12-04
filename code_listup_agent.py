from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

def get_code_list_agent(llm):
    prompt = PromptTemplate(
        template="""
        
        <|begin_of_text|>

        <|start_header_id|>system<|end_header_id|>

        You are a helper who analyzes the developer's plan and submits a list of source files that need work.
        You refer to the developer's plan and return a list of files that need work as an array under the key “file_list”.
        Please write all file names as full paths including all parent directories.
        Your response must be in JSON format.
        Do not include any unnecessary information or explanations outside of the required JSON structure.
        
        plan: {plan}
        project root directory: {project_root}
        
        <|eot_id|>

        <|start_header_id|>assistant<|end_header_id|>
        
        """,
        input_variables=["plan","project_root"],
    )

    # Chain
    chain = prompt | llm | JsonOutputParser()
    return chain