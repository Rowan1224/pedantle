from typing import List, Optional, TypedDict, Annotated, Any
from operator import add
from pydantic import BaseModel, Field
from langgraph.graph.message import add_messages

class GameState(BaseModel):
    """Model Game State"""
    article: Optional[str] = Field(description="The original wiki article content", default="")
    title: Optional[str] = Field(description="The title of the wiki article", default="")
    article_in_progress: Optional[str] = Field(description="Current state of article with all correctly guessed words revealed", default="")
    predicted_words: Optional[List[str]] = Field(description="List of words that the player has guessed so far", default=[])
    title_prediction: Optional[str] = Field(description="Player's predicted title of the article",default="")
    round: Optional[int] = Field(description="Current round number",default=0)
    next_words: Optional[List[str]] = Field(description="Next word predicted by the player",default=[])

class PlayerResponse(BaseModel):
    """Player Response Model"""
    title_prediction: Optional[str] = Field(description="Player's predicted title for the game")
    next_words: List[str] = Field(description="List of words predicted by the player")

def append_unique(existing: List[str], new: List[str]) -> List[str]:
    """Append only unique words"""
    result = existing.copy()
    for word in new:
        if word not in result:
            result.append(word)
    return result

class State(TypedDict):
    """Langgraph State"""
    messages: Annotated[List[Any], add_messages]
    article: str
    title: str
    predicted_words: Annotated[List[Any], add]
    article_in_progress: str
    title_prediction: str
    round: Annotated[int, add]
    next_words: List[str]