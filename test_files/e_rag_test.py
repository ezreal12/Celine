from dotenv import load_dotenv
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
import os

load_dotenv(override=True)
base_url = os.getenv('BASE_URL')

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



question = "What is the role of index.html?"

doc_list_1 = [
    text1,
    text2,
    text3,
    text4,
    text5
]
# snowflake-arctic-embed2:latest, nomic-embed-text:latest 
embedding = OllamaEmbeddings(base_url=base_url, model="nomic-embed-text:latest")
faiss_vectorstore = Chroma.from_texts(
    doc_list_1, embedding, metadatas=[{"source": 2}] * len(doc_list_1)
)
faiss_retriever = faiss_vectorstore.as_retriever(search_kwargs={"k": 2})
faiss_results = faiss_retriever.invoke(question)

print(f"####################### vector 검색 결과 #################")
for doc in faiss_results:
    print(doc.page_content)

bm25_retriever = BM25Retriever.from_texts(
    doc_list_1, metadatas=[{"source": 1}] * len(doc_list_1)
)
bm25_retriever.k = 2

bm25_result = bm25_retriever.invoke(question)
print(f"####################### bm25 검색 결과 #################")
for doc in bm25_result:
    print(doc.page_content)

ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, faiss_retriever], weights=[0.5, 0.5]
)

docs = ensemble_retriever.invoke(question)

print(f"####################### ensemble 검색 결과 #################")
for doc in docs:
    print(doc.page_content)
