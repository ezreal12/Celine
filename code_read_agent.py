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
        You are a document compressing helper. 
        1. Remove duplicate content from the document, summarize the content and compress the document.
        2. Don't arbitrarily change the form of a document. Only work on removing unnecessary, redundant, or summarizing content from each item in your document.
        3. Please keep the existing form in the documentation below.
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
    # 사용자 프롬프트 정의
    user_prompt = HumanMessagePromptTemplate.from_template("""
        {document}
    """)
    # ChatPromptTemplate을 사용해 시스템과 사용자 프롬프트 결합
    chat_prompt = ChatPromptTemplate.from_messages([system_prompt, user_prompt])

    # Chain 생성
    chain =  chat_prompt | llm | StrOutputParser()

    return chain

def get_rag_query_chain(llm):

    json_str = """
    {
        "query_list": [
            {"query": "query1"},
            {"query": "query2"},
        ]
    }
    """
    
    # 시스템 프롬프트 정의
    system_prompt = SystemMessagePromptTemplate.from_template("""
            You are a developer assistant who takes in a user's requirements and creates search terms that retrieve what they need to accomplish a task from the project documentation already created. 
            Analyze the user's requirements and create search terms that effectively retrieve what they need to accomplish the task.
            You should create search terms that ask questions about the project's structure or source code that are essential to know in order to accomplish the user's requirements.

            Follow these steps and guidelines to generate search queries:

            1. REQUIREMENT ANALYSIS
            - Carefully analyze the user's requirement or question
            - Identify key technical concepts, components, and functionalities mentioned
            - Break down complex requirements into fundamental elements
            - Consider both explicit and implicit technical needs

            2. QUERY FORMULATION RULES
            - Generate multiple search queries for different aspects of the requirement
            - Prioritize technical terms and specific component names
            - Include common variations and synonyms of technical terms
            - Consider both broad and narrow search terms
            - Use boolean operators (AND, OR, NOT) when appropriate
            - Include relevant error messages or specific code patterns if mentioned
            - Add framework-specific or language-specific keywords when context is clear

            3. QUERY STRUCTURE
            For each search query:
            - Start with the most specific terms
            - Add context-providing terms
            - Include technical specifications
            - Add relevant qualifiers
            - Consider version numbers or compatibility requirements if mentioned

            4. OUTPUT FORMAT
            Return your queries in the following JSON structure:
            {json_str}

            5. OPTIMIZATION GUIDELINES
            - Avoid overly generic terms that might return too many results
            - Balance between precision and recall
            - Consider the technical context of the project
            - Include error codes or specific technical identifiers when present
            - Add relevant architectural or design pattern terms

            6. DOCUMENTATION CONTEXT
            - Consider different types of documentation (API docs, design docs, implementation guides)
            - Include terms relevant to both high-level architecture and detailed implementation
            - Consider cross-referencing between related documents
            - Include terms for both functional and non-functional requirements
                                                              
            Generate search queries that will help find the most relevant information in the project documentation to address this requirement.   
    """)

    system_prompt = system_prompt.format(json_str=json_str)

    # 사용자 프롬프트 정의
    user_prompt = HumanMessagePromptTemplate.from_template("""
        USER INPUT:
        {user_requirement}
    """)

    # ChatPromptTemplate을 사용해 시스템과 사용자 프롬프트 결합
    chat_prompt = ChatPromptTemplate.from_messages([system_prompt, user_prompt])

    # Chain 생성
    chain =  chat_prompt | llm | JsonOutputParser()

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
