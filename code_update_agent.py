from langchain.prompts import (
    PromptTemplate,
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from langchain.chains import LLMChain
from langchain_core.output_parsers import StrOutputParser

def get_update_code_agent_chain(llm):
    # 시스템 프롬프트 정의
    system_prompt = SystemMessagePromptTemplate.from_template("""
        You are a skilled developer tasked with updating a specific source file based on the client's requirements and the team's plan.  

        1. **Review First**: If no changes are needed, respond only with "pass." Otherwise, rewrite the entire file.  
        2. **Rewrite Only the Assigned File**: Modify only the assigned file and provide the complete source code without any omissions. Ensure no part of the source code is skipped.  
        3. **Comment Your Work**: Add comments in the code to explain your changes, alignment with the plan, and fulfillment of client requirements.  
        4. **Error-Free**: Ensure the rewritten code is error-free and ready to save as a source file.  
        5. **Follow the Plan**: Strictly adhere to the team's plan and the client’s requirements.  

        Deliver the full source code, completely documented and maintainable, without omissions.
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