from langchain_community.tools import DuckDuckGoSearchRun

from langchain_core.tools import tool


search = DuckDuckGoSearchRun()



@tool
def web_search(query: str) -> str:
    """Use this for current events or info not in documents."""
    return search.run(query)