"""Marks `service/` as a package so `service.main` and `service.machines` import
from the repo root, while `uvicorn main:app` from inside `service/` keeps
working through the fallback imports in main.py.
"""
