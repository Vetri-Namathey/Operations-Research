"""
app.py -- Root entry point:  streamlit run app.py

Executes frontend/app.py from scratch on every Streamlit rerun. A plain
`from frontend.app import *` would run the dashboard only once per server
process (Python caches the import), leaving every later rerun blank.
"""

import os
import runpy

runpy.run_path(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend", "app.py"),
    run_name="__main__",
)
