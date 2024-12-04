import os
from collections import defaultdict

def categorize_files(file_list, compare_list):
    """
    Categorizes files into 'new_file' and 'update_file' based on their presence in the original file list.

    Args:
        file_list (list): List of existing files.
        compare_list (list): List of files to compare against.

    Returns:
        dict: A dictionary with keys 'new_file' and 'update_file'.
    """
    # Convert file_list to a set for faster lookup
    existing_files = set(file_list)

    # Categorize files
    result = {
        'new_file': [],
        'update_file': []
    }
    for file in compare_list:
        if file in existing_files:
            result['update_file'].append(file)
        else:
            result['new_file'].append(file)
    
    return result


def create_source_file(file_path, content, append=True):
    """
    Creates a new source file with the given content at the specified path.
    Ensures intermediate directories are created if they don't exist.
    If a directory is provided instead of a file path, only the directory is created.

    Args:
        file_path (str): The full path to the file (including directories).
        content (str): The content to write to the file.
        append (bool): If True, appends to the file if it exists. If False, overwrites the file.

    Returns:
        None
    """
    # Check if the file_path is a directory
    if os.path.isdir(file_path):
        if not os.path.exists(file_path):
            os.makedirs(file_path)
        print(f"The path '{file_path}' is a directory. Directory created if it did not exist.")
        return

    # Extract directory path from the full file path
    directory = os.path.dirname(file_path)

    # Create directories if they don't exist
    if not os.path.exists(directory):
        os.makedirs(directory)
    
    # Determine file mode based on append flag
    mode = 'a' if append else 'w'

    # Write content to the file
    with open(file_path, mode, encoding='utf-8') as file:
        file.write(content)

        
def group_py_files_by_directory(py_file_paths):
    """
    Groups .py files by their directories and returns a compact string representation.

    Args:
        py_file_paths (list): A list of full paths to .py files.

    Returns:
        str: A compact string representation of grouped .py files by directory.
    """
    # Group files by directory
    grouped_files = defaultdict(list)
    for file_path in py_file_paths:
        directory, file_name = os.path.split(file_path)
        grouped_files[directory].append(file_name)
    
    # Create compact string representation
    result = []
    for directory, files in grouped_files.items():
        # Combine directory with comma-separated file names
        result.append(f"{directory}/({', '.join(files)})")
    
    return "\n".join(result)


def get_all_py_files(directory_path):
    """
    Returns a list of all .py files in the given directory and its subdirectories.

    Args:
        directory_path (str): The full path to the directory to scan.

    Returns:
        list: A list of full paths to all .py files in the directory and its subdirectories.
    """
    if not os.path.isabs(directory_path):
        raise ValueError("The directory path must be an absolute path.")

    if not os.path.exists(directory_path):
        raise FileNotFoundError(f"The directory '{directory_path}' does not exist.")

    py_files = []
    for root, _, files in os.walk(directory_path):
        for file in files:
            if file.endswith('.py'):
                py_files.append(os.path.join(root, file))
    return py_files


def get_all_source_files(directory_path, extensions=None):
    """
    Returns a list of all source files with specified extensions in the given directory and its subdirectories.

    Args:
        directory_path (str): The full path to the directory to scan.
        extensions (list): A list of file extensions to search for. If None, it uses a comprehensive list of known source file extensions.

    Returns:
        list: A list of full paths to all matching source files in the directory and its subdirectories.
    """
    if not os.path.isabs(directory_path):
        raise ValueError("The directory path must be an absolute path.")

    if not os.path.exists(directory_path):
        raise FileNotFoundError(f"The directory '{directory_path}' does not exist.")

    # Comprehensive list of source code file extensions as of 2023
    if extensions is None:
        extensions = [
            # General programming and scripting
            '.py', '.js', '.ts', '.jsx', '.tsx', '.java', '.kt', '.dart', '.php', '.rb', '.go', '.cpp', '.c', '.cs',
            '.h', '.hpp', '.swift', '.rs', '.m', '.mm', '.pl', '.pm', '.sh', '.bat', '.ps1', '.lua', '.r', '.sql',
            '.groovy', '.scala', '.erl', '.ex', '.exs', '.clj', '.cljs', '.coffee', '.vb', '.vbs', '.asm', '.f', '.f90',

            # Web development
            '.html', '.htm', '.css', '.scss', '.sass', '.less', '.xml', '.xhtml', '.json', '.yml', '.yaml',

            # Data science and machine learning
            '.ipynb', '.rmd', '.stata', '.sas', '.do', '.m', '.mlx', '.julia',

            # Configuration and markup
            '.ini', '.conf', '.cfg', '.toml', '.env', '.md', '.markdown',

            # Build and package
            '.gradle', '.xml', '.xsd', '.pom', '.make', '.mk', '.cmake', '.am', '.build', '.json',

            # Testing
            '.spec.js', '.test.js', '.test.py', '.spec.ts', '.test.ts',

            # Embedded systems
            '.ino', '.hex', '.asm', '.s', '.ps',

            # Miscellaneous
            '.tex', '.bib', '.sty', '.dtx', '.cls', '.sql', '.csv', '.tsv'
        ]

    source_files = []
    for root, _, files in os.walk(directory_path):
        for file in files:
            if any(file.endswith(ext) for ext in extensions):
                source_files.append(os.path.join(root, file))
    return source_files
