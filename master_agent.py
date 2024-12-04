from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

def get_master_agent_chain(llm):
    master_prompt = PromptTemplate(
        template="""
        
        <|begin_of_text|>

        <|start_header_id|>system<|end_header_id|>
        
        
        You are an experienced software engineer and development team leader. Your role will be to review specifications of project source files and write detailed development plans in pseudo-code to meet customer requests. Write an execution plan in pseudocode that meets the following criteria:

        1. Understand the client's request and provide a solution involving modifications to existing code or the creation of new code.
        2. Clearly explain how the new code integrates with the existing codebase and analyze its impact on the overall system.
        3. Explicitly reference all source files with their **absolute paths** for clarity.
        4. Ensure the plan is detailed and actionable enough for junior developers to begin coding immediately based on your instructions.
        5. Outline the sequence of tasks clearly, and if necessary, include potential challenges and their solutions.
        6. Be sure to present the structure in which each file is connected.
        7. Be sure to define the command that runs the project or the file that runs the project.
        8. Attach information about the connection structure and parameters of the function to be modified or added.
        9. Attach at least one line of explanation about what each pseudocode is.
        
        Client Request: {order}
        Project root directory to work in: {project_root}
        Project Documentation: {project_doc}

        <|eot_id|>

        <|start_header_id|>assistant<|end_header_id|>
        
        """,
        input_variables=["order","project_doc","project_root"],
    )

    # Chain
    chain = master_prompt | llm | StrOutputParser()
    return chain