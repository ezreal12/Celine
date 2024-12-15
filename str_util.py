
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
