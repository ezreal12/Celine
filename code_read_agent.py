from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

def get_code_read_chain(llm):
    master_prompt = PromptTemplate(
        template="""
        You are an assistant who specialises in code documentation. 
        Modify the code documentation given to you to complete the code documentation to the following specifications.
        If something in the given code needs to be supplemented or updated, be sure to update it.
        If no code documentation is provided, create code documentation according to the following specifications.


        Filename: 
        ```
        {file_name}
        ```

        Previously written document 
        ```
        {doc_str}
        ```
        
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
        """,
        input_variables=["file_name","doc_str","file_text"],
    )

    # Chain
    chain = master_prompt | llm | StrOutputParser()
    return chain


def get_error_log_summury_agent(llm):
    master_prompt = PromptTemplate(
        template="""

        You are an assistant specializing in analyzing and summarizing error logs for developers. Your task is to extract meaningful insights and remove unnecessary information from raw error logs or stack traces provided by users. Follow these instructions carefully:

        ### Task:
        1. **Remove unnecessary information:**
        - Eliminate redundant text, such as repetitive paths, debug messages, or environment setup details.
        - Focus on keeping only relevant parts of the log.

        2. **Extract essential information:**
        - Identify key error messages, error codes, and relevant parts of the stack trace.
        - **Include absolute file paths whenever they appear in the log.** Do not remove or truncate absolute file paths as they are critical for debugging.

        
        Project root directory to work in:
        ```
        {project_root}
        ```
        Error Log:
        ```
        {err_log}
        ```

        """,
        input_variables=["project_root","err_log"],
    )

    # Chain
    chain = master_prompt | llm | StrOutputParser()
    return chain