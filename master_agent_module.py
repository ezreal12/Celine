from langchain.prompts import (
    PromptTemplate,
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from langchain.chains import LLMChain
from langchain_core.output_parsers import StrOutputParser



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
    chain = LLMChain(
        prompt=chat_prompt,
        llm=llm,
        output_parser=StrOutputParser()
    )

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
    chain = LLMChain(
        prompt=chat_prompt,
        llm=llm,
        output_parser=StrOutputParser()
    )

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
    chain = LLMChain(
        prompt=chat_prompt,
        llm=llm,
        output_parser=StrOutputParser()
    )

    return chain
