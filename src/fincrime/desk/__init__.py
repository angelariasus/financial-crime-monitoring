"""The investigator desk: a Streamlit app over the investigation service or a small bundle.

This package imports nothing heavier than the standard library at module level (the app adds
Streamlit, pandas and the graph view), so that the app can run where the rest of the project
is not installed: on Streamlit Community Cloud it reads the precomputed bundle only.
"""
