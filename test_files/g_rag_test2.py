
# https://medium.com/data-science-in-your-pocket/graphrag-using-langchain-31b1ef8328b9

from langchain_community.chat_models import ChatOllama
from dotenv import load_dotenv
import os
from langchain_experimental.graph_transformers import LLMGraphTransformer
import networkx as nx
from langchain.chains import GraphQAChain
from langchain_core.documents import Document
from langchain_community.graphs.networkx_graph import NetworkxEntityGraph

load_dotenv(override=True)
base_url = os.getenv('BASE_URL')
# gemma2:27b-instruct-q6_K, llama3:latest
# -----> GRAG에 임베딩 모델은 쓰면안됨. 챗기능 지원 필요 : snowflake-arctic-embed2:latest, nomic-embed-text:latest 
llm = ChatOllama(base_url=base_url, model="gemma2:27b-instruct-q6_K", temperature=0)

text1 = """
**FILE METADATA**

* Filename: /home/ubuntu/test_dir/app.py

**DEPENDENCIES**

* External Files:
	+ None
* External Classes:
	+ Flask (web framework)
* Global Variables:
	+ `app` (Flask app instance): holds the application configuration and routes.
	+ `session`: used to store user data.

**CODE STRUCTURE**

### Class: FlaskApp

* Primary Purpose: Create a web application using the Flask framework.
* Responsibilities:
	+ Define routes for the homepage, signup page, login page, and mypage.
	+ Handle form submissions and redirect users accordingly.

### Function: index()

* Function Name: `index`
* Parameters: None
* Return Type: `render_template('index.html')` (renders an HTML template)
* Purpose: Render the 'index.html' template for the homepage.
* Key Behaviors:
	+ Calls `render_template` to render the 'index.html' template.

### Function: signup()

* Function Name: `signup`
* Parameters: None
* Return Type: `redirect('/')` (redirects to the homepage) or `render_template('signup.html')` (renders the signup form)
* Purpose: Handle the signup form submission and redirect users accordingly.
* Key Behaviors:
	+ Checks if the request method is POST, indicating a form submission.
	+ Processes the form data (username, email, password).
	+ Redirects to the homepage after successful signup.

### Function: login()

* Function Name: `login`
* Parameters: None
* Return Type: `redirect('/mypage')` (redirects to mypage) or "Invalid username or password" (error message)
* Purpose: Handle the login form submission and redirect users accordingly.
* Key Behaviors:
	+ Checks if the request method is POST, indicating a form submission.
	+ Processes the form data (username, password).
	+ Verifies credentials against a database (not implemented in this example).
	+ Redirects to mypage after successful login.

### Function: mypage()

* Function Name: `mypage`
* Parameters: None
* Return Type: `render_template('mypage.html', username=username)` (renders an HTML template with the username)
* Purpose: Render the 'mypage.html' template for a logged-in user.
* Key Behaviors:
	+ Checks if the session contains a username, indicating a logged-in user.
	+ Redirects to the login page if not logged in.

### Function: __main__

* Function Name: `__main__`
* Parameters: None
* Return Type: None
* Purpose: Run the Flask app on port 5000 (debug mode).
* Key Behaviors:
	+ Calls `app.run(debug=True, port=5000)` to start the web server.Here is the completed code documentation:

"""
text2 = """
**FILE METADATA**

* Filename: /home/ubuntu/test_dir/templates/index.html

**DEPENDENCIES**

* External Files: None
* External Classes: None
* Global Variables:
	+ `title`: string, stores the title of the webpage (used in `<title>My Flask Website</title>`)

**CODE STRUCTURE**

There are no classes or functions in this HTML file. It is a standalone template for rendering an HTML page.

However, I can provide some general information about the code structure:

* The HTML file defines a basic web page with a title, heading, and body.
* The `<h1>` element displays a welcome message to visitors.
* The `<!-- Simple heading displayed on the webpage -->` comment provides a brief description of the purpose of the heading.

**KEY BEHAVIORS**

The code does not contain any functions or methods. It simply defines an HTML template that can be rendered by a web framework like Flask.Here is the completed code documentation:
"""

text3 = """
**FILE METADATA**

Filename: /home/ubuntu/test_dir/templates/mypage.html

**DEPENDENCIES**

External Files: None
External Classes: None
Global Variables:
* `username`: string, represents the logged-in user's username

**CODE STRUCTURE**

There are no classes or functions in this template file. It is a simple HTML template that uses Jinja2 templating syntax to render dynamic content.

**Template Code**

```
<h1>Welcome, {{ username }}!</h1>
<p>This is your My Page.</p>
```

This template expects the `username` variable to be passed from the application and renders a personalized greeting.Here is the completed code documentation for the given source code:
"""

text4 = """
**FILE METADATA**

* Filename: /home/ubuntu/test_dir/templates/signup.html

**DEPENDENCIES**

* External Files: None
* External Classes: None
* Global Variables: None

**CODE STRUCTURE**

There are no classes in this HTML template, so there is nothing to document.

However, I can provide a high-level overview of the form and its components:

* **Form**: The form is used for user sign-up. It has three input fields: username, email, and password.
	+ **Username**: A text input field for the user's desired username.
	+ **Email**: An email input field for the user's email address.
	+ **Password**: A password input field for the user to enter their desired password.

**KEY BEHAVIORS**

* The form is submitted when the "Sign Up" button is clicked, sending a POST request to the "/signup" endpoint.
* The form fields are validated and processed on the server-side (not shown in this code snippet).

Note that this documentation focuses on the HTML template itself, rather than any underlying logic or functionality. If you'd like me to document anything else, please let me know!Here is the completed code documentation for the given source code:
"""

text5 = """
**FILE METADATA**

* Filename: /home/ubuntu/test_dir/templates/login.html

**DEPENDENCIES**

* External Files: None
* External Classes: None
* Global Variables: None

**CODE STRUCTURE**

There are no classes in this HTML template, so there is nothing to document.

**FORM DOCUMENTATION**

The form in this HTML template has the following fields:

* **Username**: A text input field for entering a username.
	+ Parameters: `id="username"`, `name="username"`
	+ Return Type: None
	+ Purpose: To allow the user to enter their username.
	+ Key Behaviors: The value entered in this field will be used to authenticate the user.
* **Password**: A password input field for entering a password.
	+ Parameters: `id="password"`, `name="password"`
	+ Return Type: None
	+ Purpose: To allow the user to enter their password.
	+ Key Behaviors: The value entered in this field will be used to authenticate the user.
* **Login**: A submit button that, when clicked, submits the form data to the server for authentication.
	+ Parameters: None
	+ Return Type: None
	+ Purpose: To allow the user to log in to the system.
	+ Key Behaviors: The form data will be sent to the server for processing.

Note: This documentation is specific to the HTML template and does not include any backend code or dependencies.
"""


documents = [
        Document(page_content=text1),
        Document(page_content=text2),
        Document(page_content=text3),
        Document(page_content=text4),
        Document(page_content=text5),
    ]
llm_transformer = LLMGraphTransformer(llm=llm)
graph_documents = llm_transformer.convert_to_graph_documents(documents)

llm_transformer_filtered = LLMGraphTransformer(
    llm=llm,
    allowed_nodes=["File","Class","Function","GlobalVariable","Dependency","Metadata"],
    allowed_relationships=["CONTAINS_CLASS", "CONTAINS_FUNCTION"
                           , "CONTAINS_GLOBAL_VARIABLE","USES_GLOBAL_VARIABLE"
                           ,"USES_DEPENDENCY", "HAS_METADATA"
                           ],
)
graph_documents_filtered = llm_transformer_filtered.convert_to_graph_documents(
    documents
)

graph = NetworkxEntityGraph()

# Add nodes to the graph
for node in graph_documents_filtered[0].nodes:
    graph.add_node(node.id)

# Add edges to the graph
for edge in graph_documents_filtered[0].relationships:
    graph._graph.add_edge(
            edge.source.id,
            edge.target.id,
            relation=edge.type,
        )
    
chain = GraphQAChain.from_llm(
    llm=llm, 
    graph=graph, 
    verbose=True
)

question = """What is the role of index.html?"""
chain.run(question)

question = """What does the signup route do?"""
chain.run(question)

question = """How do I check user login status?"""
chain.run(question)