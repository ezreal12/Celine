from langchain.prompts import (
    PromptTemplate,
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from langchain.chains import LLMChain
from langchain_core.output_parsers import JsonOutputParser

def get_code_list_agent(llm):
    # 시스템 프롬프트 정의
    system_prompt = SystemMessagePromptTemplate.from_template("""
        You are a helper who analyzes the developer's plan and submits a list of source files that need work.
        You refer to the developer's plan and return a list of files that need work as an array under the key “file_list”.
        Please write all file names as full paths including all parent directories.
        Your response must be in JSON format.
        Do not include any unnecessary information or explanations outside of the required JSON structure.
    """)

    # 사용자 프롬프트 정의
    user_prompt = HumanMessagePromptTemplate.from_template("""
        plan: 
        ```
        {plan}
        ```

        project root directory: 
        ```
        {project_root}
        ```
    """)

    # ChatPromptTemplate을 사용해 시스템과 사용자 프롬프트 결합
    chat_prompt = ChatPromptTemplate.from_messages([system_prompt, user_prompt])

    # Chain 생성
    chain = LLMChain(
        prompt=chat_prompt,
        llm=llm,
        output_parser=JsonOutputParser()
    )

    return chain