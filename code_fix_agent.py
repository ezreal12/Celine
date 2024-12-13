from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
def get_fix_code_agent_chain(llm):
    prompt = PromptTemplate(
        template="""
        
        <|begin_of_text|>

        <|start_header_id|>system<|end_header_id|>

        You are a professional developer who fixes errors in source code.
        Please correct errors in the source code by referring to the source code and the development plan of the development team leader.
        If you do not need to modify the source code, just answer with the word "pass".

        Review the source code first, and if no modifications are needed, be sure to answer only with the word "pass".
        Prioritize correction of grammatical errors in source code or errors that occur during execution.
        Refer to the development team leader's development plan and correct any structures that do not match the plan.

        Please do not omit the source code and write this source file in its entirety.
        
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