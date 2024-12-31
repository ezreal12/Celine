
def remove_newlines(input_string):
    """
    Removes all newline (\n) and carriage return (\r) characters from the input string.

    Args:
        input_string (str): The input string to process.

    Returns:
        str: The string with all newline and carriage return characters removed.
    """
    return input_string.replace('\n', '').replace('\r', '')


def replace_slashes(input_string):
    """
    Replaces all '/' characters in the input string with '_'.

    Args:
        input_string (str): The input string to process.

    Returns:
        str: The string with all '/' replaced by '_'.
    """
    return input_string.replace('/', '_')


def format_string_list(strings):
    """
    Takes a list of strings and returns a formatted string
    where each item is prefixed with its index (starting from 1).

    Parameters:
        strings (list): A list of strings.

    Returns:
        str: A formatted string where each item is prefixed with "1. ", "2. ", etc.
    """
    if not isinstance(strings, list):
        raise ValueError("Input must be a list of strings.")

    for item in strings:
        if not isinstance(item, str):
            raise ValueError("All elements in the list must be strings.")

    return ", ".join(f"{i + 1}. {item}" for i, item in enumerate(strings))
