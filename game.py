from typing import Dict, Any
import json
import uuid
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import AzureChatOpenAI
from langgraph.errors import GraphRecursionError
from game_tools import get_wiki_article, reveal_words
from models import GameState, MasterTopicResponse, PlayerResponse, State
from config import PLAYER_STRATEGY_PROMPT

load_dotenv(override=True)


class Game:
    """Orchestrates a Pedantle game session using a LangGraph
    agent loop: an AI player guesses words, a master node
    reveals them, and the loop ends when the title is correct.
    """

    def __init__(self, model="o4-mini", max_word_guess=10):
        self.model = model
        self.graph = None
        self.id = str(uuid.uuid4())
        self.memory = MemorySaver()
        self.player_llm = None
        self.master_llm = None
        self.max_word_guess = max_word_guess

    async def setup(self):
        """Initialise the player and master LLMs with structured output."""
        player_llm = AzureChatOpenAI(model=self.model)
        self.player_llm = player_llm.with_structured_output(PlayerResponse)
        master_llm = AzureChatOpenAI(model=self.model)
        self.master_llm = master_llm.with_structured_output(MasterTopicResponse)

    def player(self, state: State) -> Dict[str, Any]:
        """Ask the LLM to guess up to max_word_guess words or
        predict the article title based on the current masked state.
        """
        system_message = f"""You are an expert at identifying Wikipedia articles from partial information.
    Your task is to determine the article's title using the minimum number of word guesses.

    GAME RULES:
    - You will see a masked article where some words are hidden as [MASK]
    - Each turn, you can either:
    1. Guess a list of words (Max {self.max_word_guess}) that might appear in the article
    2. Predict the final title if you're confident
    
    {PLAYER_STRATEGY_PROMPT}

    RESPONSE FORMAT:
    - If guessing words: Provide a list of words (Max {self.max_word_guess}) in 'next_words'
    - If predicting title: Provide the complete title in 'title_prediction' and leave 'next_words' empty

    Remember: Each word reveals structure and context. Build understanding progressively from general to specific. \n\n"""

        system_message += f"\nCurrent State: \n{state.get('article_in_progress')} \n"
        system_message += f"\nSo Far You predicted: \n{state.get('predicted_words')} \n"

        response: PlayerResponse = self.player_llm.invoke(
            system_message
        )
        content = (
            f"Prediction for next word: {response.next_words}"
            if response.next_words
            else f"Title Prediction: {response.title_prediction}"
        )
        result = {
            "messages": [{"role": "ai", "content": content}]
        }

        if response.title_prediction or response.next_words:
            result["title_prediction"] = (
                response.title_prediction
            )
            result["next_words"] = response.next_words
            if response.title_prediction:
                result["next_words"] = None

            return result

        return result

    def master(self, state: State) -> Dict[str, Any]:
        """Advance game state: fetch the article on round 0,
        reveal guessed words each subsequent round, or pass
        through a title prediction unchanged.
        """
        message = [
            {
                "role": "assistant",
                "content": f"Round {state.get('round')} completed",
            }
        ]
        result = {"messages": message}

        if state.get("title_prediction"):
            # Player is making a title guess — nothing to reveal
            result = {
                "messages": message,
                "title_prediction": state.get(
                    "title_prediction"
                ),
            }

        elif state.get("next_words"):
            # Reveal guessed words directly without an LLM call
            tool_output = reveal_words(
                article=state.get("article"),
                predicted_words=state.get("predicted_words", []),
                words=state.get("next_words"),
            )
            result = {
                "messages": message,
                "article_in_progress": tool_output[
                    "article_in_progress"
                ],
                "predicted_words": tool_output[
                    "predicted_words"
                ],
                "round": 1,
            }

        elif state.get("round", 0) == 0:
            # Start of game — let the master LLM pick the topic
            master_response: MasterTopicResponse = self.master_llm.invoke(
                "You are a game master for a Wikipedia guessing game. "
                "Pick an interesting Wikipedia article title for the player to guess. "
                "Return only the article title, nothing else."
            )
            tool_output = get_wiki_article(master_response.topic)
            if tool_output:
                result = {
                    "messages": message,
                    "article": tool_output["article"],
                    "title": tool_output["title"],
                    "round": 1,
                }

        return result

    def route_based_on_state(self, state: State) -> str:
        """End the game if the title prediction is correct,
        otherwise send the player another round.
        """
        if (
            state.get("title_prediction")
            and state.get("title")
            and state.get("title").lower()
            == state.get("title_prediction").lower()
        ):
            return "END"
        return "player"

    async def build_graph(self):
        """Compile the two-node LangGraph: player → master,
        with a conditional edge back to player or END.
        """
        graph_builder = StateGraph(State)

        graph_builder.add_node("player", self.player)
        graph_builder.add_node("master", self.master)

        graph_builder.add_edge("player", "master")
        graph_builder.add_conditional_edges(
            "master",
            self.route_based_on_state,
            {"player": "player", "END": END},
        )
        graph_builder.add_edge(START, "master")

        self.graph = graph_builder.compile(
            checkpointer=self.memory
        )

    async def run_game(self):
        """Stream game state updates as JSON strings.
        Catches recursion limit errors and always emits a final
        game_over payload so the UI can clean up.
        """
        input_messages = {
            "messages": [
                {"role": "user", "content": "Start the game"}
            ]
        }
        config = {
            "configurable": {"thread_id": self.id},
            "recursion_limit": 150,
        }

        game_state = {}
        try:
            async for chunk in self.graph.astream(
                input=input_messages,
                config=config,
                stream_mode="updates",
            ):
                for key, values in chunk.items():
                    game_state["current_node"] = key
                    for k in GameState.model_fields.keys():
                        if values.get(k):
                            game_state[k] = values.get(k)

                yield json.dumps(game_state, indent=2)
        except GraphRecursionError:
            game_state["game_over"] = True
            yield json.dumps(game_state, indent=2)

        # Always emit a final game_over so the UI can clean up
        game_state["game_over"] = True
        yield json.dumps(game_state, indent=2)
