def verify(function) -> str:
  """ Indicates whether the assertions inside the given test function passed.

    Args:
    - function: Python function object
    Returns:
    - a short coloured string describing the outcome
  """
  try:
    function()
    return "\x1b[32m\"Correct\"\x1b[0m"
  except NotImplementedError:
    # Expected before you fill the function in. Reported rather than raised so that one
    # unimplemented function does not stop the rest of the cell from running.
    return "\x1b[33m\"Not implemented\"\x1b[0m"
  except AssertionError:
    return "\x1b[31m\"Wrong\"\x1b[0m"
  except Exception as e:
    # A half-built model usually fails with a shape or attribute error rather than a
    # failed assertion. Showing the error beats aborting the cell.
    return "\x1b[31m\"Error: {}: {}\"\x1b[0m".format(type(e).__name__, e)
