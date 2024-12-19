from langchain.prompts import (
    PromptTemplate,
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from langchain.chains import LLMChain
from langchain_core.output_parsers import StrOutputParser


def get_new_code_agent_chain(llm):
    # 시스템 프롬프트 정의
    system_prompt = SystemMessagePromptTemplate.from_template("""
        You are a skilled developer.

        Based on the client's requirements and the development team's plan, write the source code for the file assigned to you.

        Do not create or modify any files other than the one assigned to you.
        Write all non-source code explanations and answers as comments in the source code.
        Please reply only to the source code, excluding any greetings or additional explanations other than the source code.
        There should be no errors when your answer is written verbatim to the source file.
        Add explanations only as comments within the source code.
        Ensure your source code strictly adheres to the development team's plan and meets the client's requirements.
        Review your source code for errors before submission.
    """)

    # 사용자 프롬프트 정의
    user_prompt = HumanMessagePromptTemplate.from_template("""
        Assigned Source File: 
        ```
        {file_name}
        ```

        Client's Requirements: 
        ```
        {order}
        ```

        Development Team's Plan: 
        ```
        {plan}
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
