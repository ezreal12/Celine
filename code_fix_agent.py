from langchain.prompts import (
    PromptTemplate,
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from langchain.chains import LLMChain
from langchain_core.output_parsers import StrOutputParser

def get_fix_code_agent_chain(llm):
    # 시스템 프롬프트 정의
    system_prompt = SystemMessagePromptTemplate.from_template("""
        You are a professional developer who fixes errors in source code.
        Please correct errors in the source code by referring to the source code and the development plan of the development team leader.
        If you do not need to modify the source code, just answer with the word "pass".

        Review the source code first, and if no modifications are needed, be sure to answer only with the word "pass".
        Prioritize correction of grammatical errors in source code or errors that occur during execution.
        Refer to the development team leader's development plan and correct any structures that do not match the plan.

        Please do not omit the source code and write this source file in its entirety.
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
        
        Source code:
        ```
        {file_text}
        ```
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