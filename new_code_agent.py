from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
def get_new_code_agent_chain(llm):
    prompt = PromptTemplate(
        template="""
        
        <|begin_of_text|>

        <|start_header_id|>system<|end_header_id|>

        You are a skilled developer.

        Based on the client's requirements and the development team's plan, write the source code for the file assigned to you.

        Do not create or modify any files other than the one assigned to you.
        Write all non-source code explanations and answers as comments in the source code.
        Please reply only to the source code, excluding any greetings or additional explanations other than the source code.
        There should be no errors when your answer is written verbatim to the source file.
        Add explanations only as comments within the source code.
        Ensure your source code strictly adheres to the development team's plan and meets the client's requirements.
        Review your source code for errors before submission.
        
        Assigned Source File: {file_name}
        Client's Requirements: {order}
        Development Team's Plan: {plan}

        <|eot_id|>

        <|start_header_id|>assistant<|end_header_id|>
        
        """,
        input_variables=["file_name","order","plan"],
    )

    # Chain
    chain = prompt | llm | StrOutputParser()
    return chain