import re
from typing import List
import wikipedia
from langchain.tools import tool
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from langchain_core.tools import StructuredTool

wikipedia.set_user_agent('WikiReader/1.0 (john@example.com)')
wikipedia.set_lang("en")
load_dotenv(override=True)

@tool
def get_wiki_article(title: str):
    """Get an article from Wikipedia given its title.
    
    Args:
        title: The title of the Wikipedia article to retrieve
        
    Returns:
        A dictionary containing the article summary and title, or None if not found
    """
    # Get page content
    pages = wikipedia.search(title)
    title = pages[0]
    page = wikipedia.page(title=title, auto_suggest=False)
    if page and page.summary:
        return {"article": page.summary, "title": page.title}


class RevealWordsInput(BaseModel):
    """Input for reveal_words tool"""
    article: str = Field(description="The full article text to check against")
    predicted_words: List[str] = Field(description="List of words predicted by AI")
    words: List[str] = Field(description="Lists of new words to check and reveal")


def reveal_words(article: str, predicted_words: List[str], words: List[str]):
    """Reveal a word in the article if it exists and return the masked article with revealed words.
    
    This tool checks if the predicted word exists in the article and returns an updated
    masked version showing all correctly guessed words.
    """
    
    words_in_article = re.findall(r'\b\w+\b', article.lower())
    words_lower = [w.lower() for w in words] 
    words = words_lower+predicted_words
    masked_list = []
    
    for W in words_in_article:
        if W in words:
            masked_list.append(W)
        else:
            masked_list.append("X")
    
    return {
        "article_in_progress": " ".join(masked_list),
        "predicted_words": words_lower
    }


async def get_tools():
    """
    Get tools
    """

    # tool_wiki_article = Tool(name = "wiki", func=get_wiki_article, description="""Get an article from wikipedia given its title""")
    tool_reveal_words = StructuredTool.from_function(func=reveal_words,name="reveal_words", description="""
                        Verify if a predicted word exists in the article and return the updated masked version with all correctly guessed words revealed. Requires: article (str),
                        predicted_words (list of str), words (list of str). Returns: dict with article_in_progress (masked text) and predicted_words (updated list).""",
                        args_schema=RevealWordsInput)
    
    return [tool_reveal_words, get_wiki_article]