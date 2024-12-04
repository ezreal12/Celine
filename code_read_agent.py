from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

def get_code_read_chain(llm):
    master_prompt = PromptTemplate(
        template="""
        
        <|begin_of_text|>

        <|start_header_id|>system<|end_header_id|>

        You are an assistant who specialises in code documentation. 
        Modify the code documentation given to you to complete the code documentation to the following specifications.
        If something in the given code needs to be supplemented or updated, be sure to update it.
        If no code documentation is provided, create code documentation according to the following specifications.


        Filename: {file_name}
        Previously written document {doc_str}
        Source code:
        ```
        {file_text}
        ```
        
        Document Form
        ```
        FILE METADATA
        Filename: absolute_path/Filename


        DEPENDENCIES
        External Files: List all imported files/modules
        External Classes: List all external class dependencies
        Global Variables: Document all global-scope variables with types and purposes


        CODE STRUCTURE
        For each class:

        Class Name:
        Primary Purpose: (1-2 sentences)
        Responsibilities: (bullet points)

        For each function/method:

        Function Name:
        Parameters: (name, type, purpose)
        Return Type:
        Purpose: (1-2 sentences)
        Key Behaviors:
        ```
        
        <|eot_id|>

        <|start_header_id|>assistant<|end_header_id|>
        
        """,
        input_variables=["file_name","doc_str","file_text"],
    )

    # Chain
    chain = master_prompt | llm | StrOutputParser()
    return chain