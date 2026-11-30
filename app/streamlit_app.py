"""Entry point of the investigator desk: ``streamlit run app/streamlit_app.py``.

Where the project is not installed (Streamlit Community Cloud installs only
``app/requirements.txt``), the desk is imported from ``src/``; it needs nothing of the project
beyond the ``fincrime.desk`` package and runs in bundle mode on ``app/bundle``.
"""

import sys
from pathlib import Path

try:
    import fincrime.desk.app as desk
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import fincrime.desk.app as desk

desk.main()
