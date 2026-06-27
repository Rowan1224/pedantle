import re
import random
from typing import List
import wikipedia
from dotenv import load_dotenv

wikipedia.set_user_agent("WikiReader/1.0 (john@example.com)")
wikipedia.set_lang("en")
load_dotenv(override=True)


def get_wiki_article(title: str):
    """Search Wikipedia and return a randomly chosen article
    from the top 5 results for the given title query.
    """
    pages = wikipedia.search(title)
    chosen = random.choice(pages[:5])
    page = wikipedia.page(title=chosen, auto_suggest=False)
    if page and page.summary:
        return {"article": page.summary, "title": page.title}


def reveal_words(
    article: str, predicted_words: List[str], words: List[str]
):
    """Return a masked version of the article with all correctly
    guessed words (new + previously predicted) revealed.
    Unguessed words are replaced with 'X'.
    """

    words_in_article = re.findall(r"\b\w+\b", article.lower())
    words_lower = [w.lower() for w in words]
    words = words_lower + predicted_words
    masked_list = []

    for W in words_in_article:
        if W in words:
            masked_list.append(W)
        else:
            masked_list.append("X")

    return {
        "article_in_progress": " ".join(masked_list),
        "predicted_words": words_lower,
    }
