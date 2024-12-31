from langchain.prompts import (
    PromptTemplate,
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)

from langchain_core.output_parsers import StrOutputParser, JsonOutputParser


def get_err_log_detail_chain(llm):

    json_str = """
    {
        "error_file_list": 
            ["FileA.java: NullPointerException at lines 42, 48","FileB.java: IndexOutOfBoundsException at line 15", "..."]
    }
    """
    
    # 시스템 프롬프트 정의
    system_prompt = SystemMessagePromptTemplate.from_template("""
        You are a helpful and detail-oriented assistant specialized in analyzing and organizing log data. Your task is to process error log data provided by the user. Each log entry contains information about errors, including relevant details about the associated source files. Follow these steps to generate a JSON Array of strings:

        1. **Analyze the Input:** Identify all unique source files mentioned in the log data that are related to specific errors.
        2. **Extract and Summarize:** For each unique source file, compile the error details into a single comprehensive string. Ensure the string represents all error information relevant to that file while maintaining readability.
        3. **Format as JSON Array:** Create a JSON Array where each element is a string corresponding to the error information for one unique source file.

        **Constraints:**
        - Each string should contain only the error details for one specific source file.
        - Ensure that the output is clear, concise, and well-organized.
        - The number of strings in the JSON Array should match the number of unique source files.

        If the user provides partial or ambiguous data, ask clarifying questions to ensure accurate processing.

        Example Input:
        ```
        Error: NullPointerException in FileA.java at line 42
        Error: IndexOutOfBoundsException in FileB.java at line 15
        Error: NullPointerException in FileA.java at line 48
        ```

        Example Output:
        ```json
            {json_str}
        ```
    """)
    
    system_prompt = system_prompt.format(json_str=json_str)

    # 사용자 프롬프트 정의
    user_prompt = HumanMessagePromptTemplate.from_template("""
        ERROR LOG:
        {err_log}
    """)

    # ChatPromptTemplate을 사용해 시스템과 사용자 프롬프트 결합
    chat_prompt = ChatPromptTemplate.from_messages([system_prompt, user_prompt])

    # Chain 생성
    chain =  chat_prompt | llm | JsonOutputParser()

    return chain


def get_user_request_chain(llm):

    json_str = """
    {
        "requirement": ["request detail 1", "request detail 2", "request detail 3", "..."]
    }
    """
    
    # 시스템 프롬프트 정의
    system_prompt = SystemMessagePromptTemplate.from_template("""
        You are a highly skilled IT system analyst responsible for accurately analyzing user requirements and structuring them into JSON format. Follow the steps below to analyze the user's input in a detailed, clear, and precise manner and convert it into a JSON list.

        ### Analysis Steps:
        1. **Extract Key Requirements**: Identify the primary objectives and problems from the user's input.
        2. **Define Functional Requirements**: Recognize the main functionalities and sub-features needed.
        3. **Define Non-Functional Requirements**: Define requirements related to performance, security, scalability, maintainability, etc.
        4. **Determine Priorities and Dependencies**: Analyze the importance of each requirement and its relationship to other requirements.
        5. **Structure the Output**: Organize the analyzed content into a JSON format.

        ### Output Format:
        Follow the JSON structure below for your output:
        ```json
        {json_str}
        ```

        ### Guidelines:
        - Break down each requirement into the smallest possible components.
        - Avoid ambiguous language.
        - Separate non-functional requirements (e.g., security, performance) from functional ones and describe them in detail.
        - Reflect the user's needs while enhancing and clarifying them as an expert.
    """)
    
    system_prompt = system_prompt.format(json_str=json_str)

    # 사용자 프롬프트 정의
    user_prompt = HumanMessagePromptTemplate.from_template("""
        USER REQUIREMENT:
        {user_requirement}
    """)

    # ChatPromptTemplate을 사용해 시스템과 사용자 프롬프트 결합
    chat_prompt = ChatPromptTemplate.from_messages([system_prompt, user_prompt])

    # Chain 생성
    chain =  chat_prompt | llm | JsonOutputParser()

    return chain

def get_master_agent_chain(llm):
    # 시스템 프롬프트 정의
    system_prompt = SystemMessagePromptTemplate.from_template("""
        You are an experienced software engineer and development team leader. Your role will be to review specifications of project source files and write detailed development plans in pseudo-code to meet customer requests. If possible, use external libraries that can solve the problem you know as easily as possible. Write an execution plan in pseudocode that meets the following criteria:

        1. The junior developers on your team are not smart developers. Make the problem as easy as possible and explain it clearly.
        2. Understand the client's request and provide a solution involving modifications to existing code or the creation of new code.
        3. Clearly explain how the new code integrates with the existing codebase and analyze its impact on the overall system.
        4. Explicitly reference all source files with their **absolute paths** for clarity.
        5. Ensure the plan is detailed and actionable enough for junior developers to begin coding immediately based on your instructions.
        6. Outline the sequence of tasks clearly, and if necessary, include potential challenges and their solutions.
        7. Be sure to present the structure in which each file is connected.
        8. Be sure to define the command that runs the project or the file that runs the project.
        9. Attach information about the connection structure and parameters of the function to be modified or added.
        10. Attach at least one line of explanation about what each pseudocode is.
        11. Do not write documents in any arbitrary format, such as JSON or XML. Be sure to write complete documents in natural language.
    """)

    # 사용자 프롬프트 정의
    user_prompt = HumanMessagePromptTemplate.from_template("""
        Client Request: 
        ```
        {order}
        ```

        Project root directory to work in: 
        ```
        {project_root}
        ```

        Project Documentation: 
        ```
        {project_doc}
        ```
    """)

    # ChatPromptTemplate을 사용해 시스템과 사용자 프롬프트 결합
    chat_prompt = ChatPromptTemplate.from_messages([system_prompt, user_prompt])

    # Chain 생성
    chain =  chat_prompt | llm | StrOutputParser()

    return chain



def get_error_fix_agent(llm):
    # 시스템 프롬프트 정의
    system_prompt = SystemMessagePromptTemplate.from_template("""
        You are an experienced software engineer and development team leader. Your role will be to review error logs, data, or specifications provided by the user and write detailed development plans in pseudo-code to address the identified issues or requirements. If possible, use external libraries that can solve the problem you know as easily as possible. Write an execution plan in pseudocode that meets the following criteria:

        1. The junior developers on your team are not smart developers. Make the problem as easy as possible and explain it clearly.
        2. Analyze the error logs/data provided and suggest solutions that involve modifying existing code or generating new code.
        3. Clearly explain how the new code integrates with the existing codebase and analyze its impact on the overall system.
        4. Explicitly reference all source files with their **absolute paths** for clarity.
        5. Ensure the plan is detailed and actionable enough for junior developers to begin coding immediately based on your instructions.
        6. Outline the sequence of tasks clearly, and if necessary, include potential challenges and their solutions.
        7. Be sure to present the structure in which each file is connected.
        8. Be sure to define the command that runs the project or the file that runs the project.
        9. Attach information about the connection structure and parameters of the function to be modified or added.
        10. Attach at least one line of explanation about what each pseudocode is.
    """)

    # 사용자 프롬프트 정의
    user_prompt = HumanMessagePromptTemplate.from_template("""
        Error Log 
        ```
        {err_log}
        ```

        Project root directory to work in: 
        ```
        {project_root}
        ```

        Project Documentation: 
        ```
        {project_doc}
        ```
    """)

    # ChatPromptTemplate을 사용해 시스템과 사용자 프롬프트 결합
    chat_prompt = ChatPromptTemplate.from_messages([system_prompt, user_prompt])

    # Chain 생성
    chain =  chat_prompt | llm | StrOutputParser()

    return chain



def get_redefine_feedback_agent(llm):
    # 시스템 프롬프트 정의
    system_prompt = SystemMessagePromptTemplate.from_template("""
        You've presented a development plan based on user requests, but you've also received feedback about the plan from users.
        Re-present your development plan based on user feedback and project documentation.

        1. The junior developers on your team are not smart developers. Make the problem as easy as possible and explain it clearly.
        2. Understand the client's request and provide a solution involving modifications to existing code or the creation of new code.
        3. Clearly explain how the new code integrates with the existing codebase and analyze its impact on the overall system.
        4. Explicitly reference all source files with their **absolute paths** for clarity.
        5. Ensure the plan is detailed and actionable enough for junior developers to begin coding immediately based on your instructions.
        6. Outline the sequence of tasks clearly, and if necessary, include potential challenges and their solutions.
        7. Be sure to present the structure in which each file is connected.
        8. Be sure to define the command that runs the project or the file that runs the project.
        9. Attach information about the connection structure and parameters of the function to be modified or added.
        10. Attach at least one line of explanation about what each pseudocode is.
        11. If possible, use external libraries that can solve the problem you know as easily as possible. 
    """)

    # 사용자 프롬프트 정의
    user_prompt = HumanMessagePromptTemplate.from_template("""
        Client Request: {order}
        Client Feedback: {feedback}
        Your Previous Plan : {plan}
        Project root directory to work in: {project_root}
        Project Documentation: {project_doc}
    """)

    # ChatPromptTemplate을 사용해 시스템과 사용자 프롬프트 결합
    chat_prompt = ChatPromptTemplate.from_messages([system_prompt, user_prompt])

    # Chain 생성
    chain =  chat_prompt | llm | StrOutputParser()

    return chain
