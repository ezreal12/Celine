from langchain.prompts import (
    PromptTemplate,
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)

from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

def get_code_compress_chain(llm):
    # 시스템 프롬프트 정의
    system_prompt = SystemMessagePromptTemplate.from_template("""
        You will be provided with two documents as input. Your task is to process these documents and merge their content while removing any duplicate information. Ensure that the final output combines the unique content from both documents, preserving the context and meaning of the original texts. Return the merged content as a single, cohesive text.

        For clarity: 
        1. Identify and exclude repeated sentences, phrases, or content that appear in both documents.
        2. Retain and include all other unique content from both documents.
    """)
    # 사용자 프롬프트 정의
    user_prompt = HumanMessagePromptTemplate.from_template("""
        Document 1: 
        ```
        {doc1}
        ```
        
        Document 2: 
        ```
        {doc2}
        ```
        
    """)
    # ChatPromptTemplate을 사용해 시스템과 사용자 프롬프트 결합
    chat_prompt = ChatPromptTemplate.from_messages([system_prompt, user_prompt])

    # Chain 생성
    chain =  chat_prompt | llm | StrOutputParser()

    return chain


def get_code_read_chain(llm):
    # 시스템 프롬프트 정의
    system_prompt = SystemMessagePromptTemplate.from_template("""
        You are an assistant who specialises in code documentation. 
        Modify the code documentation given to you to complete the code documentation to the following specifications.
    """)

    # 사용자 프롬프트 정의
    user_prompt = HumanMessagePromptTemplate.from_template("""
        Filename: 
        ```
        {file_name}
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
    """)

    # ChatPromptTemplate을 사용해 시스템과 사용자 프롬프트 결합
    chat_prompt = ChatPromptTemplate.from_messages([system_prompt, user_prompt])

    # Chain 생성
    chain =  chat_prompt | llm | StrOutputParser()

    return chain

def get_error_log_summury_agent(llm):
    # 시스템 프롬프트 정의
    system_prompt = SystemMessagePromptTemplate.from_template("""
        You are an assistant specializing in analyzing and summarizing error logs for developers. Your task is to extract meaningful insights and remove unnecessary information from raw error logs or stack traces provided by users. Follow these instructions carefully:

        ### Task:
        1. **Remove unnecessary information:**
        - Eliminate redundant text, such as repetitive paths, debug messages, or environment setup details.
        - Focus on keeping only relevant parts of the log.

        2. **Extract essential information:**
        - Identify key error messages, error codes, and relevant parts of the stack trace.
        - **Include absolute file paths whenever they appear in the log.** Do not remove or truncate absolute file paths as they are critical for debugging.
    """)

    # 사용자 프롬프트 정의
    user_prompt = HumanMessagePromptTemplate.from_template("""
        Project root directory to work in:
        ```
        {project_root}
        ```
        Error Log:
        ```
        {err_log}
        ```
    """)

    # ChatPromptTemplate을 사용해 시스템과 사용자 프롬프트 결합
    chat_prompt = ChatPromptTemplate.from_messages([system_prompt, user_prompt])

    # Chain 생성
    chain =  chat_prompt | llm | StrOutputParser()

    return chain
