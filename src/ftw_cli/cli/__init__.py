"""The ``ftw`` command.

Only this package imports cyclopts and rich. Library modules never import from it.

Each command reads its arguments, calls the library, and prints the result. The
real work belongs in the library, not here.

When a command calls a public library function, it prints that result's
``to_dict()`` as it is. Scripts depend on that JSON, so don't rename or drop its
keys. The table shown in a terminal can leave columns out.
"""
