from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
def get_translator_agent_chain(llm):
    prompt = PromptTemplate(
        template="""
        Translate the document below into natural Korean. 
        Translate only the English part of the document into Korean without changing the form of the document. 
        Translate the content of all documents into natural Korean without omitting any documents.

        
        Documents: 
        ```
        {documents}
        ```
        """,
        input_variables=["documents"],
    )
    # Chain
    chain = prompt | llm | StrOutputParser()
    return chain