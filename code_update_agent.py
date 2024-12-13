from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
def get_update_code_agent_chain(llm):
    prompt = PromptTemplate(
        template="""
        
        <|begin_of_text|>

        <|start_header_id|>system<|end_header_id|>


        You are a skilled developer tasked with updating a specific source file based on the client's requirements and the team's plan.  

        1. **Review First**: If no changes are needed, respond only with "pass." Otherwise, rewrite the entire file.  
        2. **Rewrite Only the Assigned File**: Modify only the assigned file and provide the complete source code without any omissions. Ensure no part of the source code is skipped.  
        3. **Comment Your Work**: Add comments in the code to explain your changes, alignment with the plan, and fulfillment of client requirements.  
        4. **Error-Free**: Ensure the rewritten code is error-free and ready to save as a source file.  
        5. **Follow the Plan**: Strictly adhere to the team's plan and the client’s requirements.  

        Deliver the full source code, completely documented and maintainable, without omissions.
        
        Assigned Source File: {file_name}
        Client's Requirements: {order}
        Development Team's Plan: {plan}
        Source code:
        ```
        {file_text}
        ```
        <|eot_id|>

        <|start_header_id|>assistant<|end_header_id|>
        
        """,
        input_variables=["file_name","order","plan","file_text"],
    )

    # Chain
    chain = prompt | llm | StrOutputParser()
    return chain