import os
import sys

# The two pre-existing files are manual scripts that POST at import time, not pytest tests.
collect_ignore = ["test_main.py", "test_embeddings.py"]

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
