from typing import Dict, Any
import json
from json import JSONDecodeError
import uuid
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode
from game_tools import get_tools
from models import GameState, PlayerResponse, State
from langchain_openai import AzureChatOpenAI
from prompts import PLAYER_STRATEGY_PROMPT



load_dotenv(override=True)

class Game:
    """Pedantle game orchestrator using LangGraph."""

    def __init__(self, model= "o4-mini", max_word_guess=10):
        self.model = model
        self.tools = None
        self.graph = None
        self.id = str(uuid.uuid4())
        self.memory = MemorySaver()
        self.player_llm = None
        self.master_llm = None
        self.max_word_guess = max_word_guess

    async def setup(self):
        """Initialize LLMs and tools."""
        player_llm = AzureChatOpenAI(model=self.model)
        master_llm = AzureChatOpenAI(model=self.model)
        self.tools = await get_tools()
        self.master_llm = master_llm.bind_tools(tools=self.tools)
        self.player_llm = player_llm.with_structured_output(PlayerResponse)

    def player(self, state: State) -> Dict[str, Any]:
        """AI player that guesses words or predicts article title."""
        system_message = f"""You are an expert at identifying Wikipedia articles from partial information. Your task is to determine the article's title using the minimum number of word guesses.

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
        

        response: PlayerResponse = self.player_llm.invoke(system_message)        
        content = f"Prediction for next word: {response.next_words}" if response.next_words else f"Title Prediction: {response.title_prediction}"
        result = {"messages": [{"role": "ai", "content": content}]}
        
        if response.title_prediction or response.next_words:

            result["title_prediction"] = response.title_prediction
            result["next_words"] = response.next_words
            if response.title_prediction:
                result["next_words"] = None

            return result

        return result


    def master_tool(self, state: State) -> Dict[str, Any]:
        """Game master that calls tools based on game state."""

        system_messsage = """You are a game master conducting a word-guessing game where the player tries to predict a Wikipedia article title.

    Game Rules:
    - Each round, the player guesses a word or predicts the full title
    - After each guess, reveal the current state of the article with guessed words shown
    - At the start of the game, use the 'wiki' tool to select a new article
    - During the game, use the 'reveal_words' tool to retrieve and show the latest state of the article with correctly guessed words revealed
    - When the player attempts to predict the full title, verify if their prediction matches the actual title and confirm whether they are correct

    Your role is to facilitate the game flow and provide clear feedback to the player.
    \n\n
    """
        message = [{"role": "assistant", "content": f"Round {state.get('round')} completed"}]
        result = {"messages": message}

        if state.get("title_prediction"):
            result = {"messages": message, "title_prediction": state.get("title_prediction")}

        elif state.get("next_words"):
            system_messsage += f"""
            The player guessed: "{state.get("next_words")}"

            Current game state:
            - Article: {state.get('article')}
            - Already revealed words: {state.get('predicted_words', [])}'

            Use tool: 'reveal_words'
            """
            response = self.master_llm.invoke(system_messsage)
            result = {"messages": [response]}

        elif state.get("round", 0)==0:
            system_messsage += """Initiate Game, Use tool: 'wiki'"""
            response = self.master_llm.invoke(system_messsage)
            result = {"messages": [response]}
            
        return result
    
    def master_output(self, state: State) -> Dict[str, Any]:
        """Process tool outputs and update game state."""
        last_response = state.get("messages")[-1].content
 
        try:
            tool_output = json.loads(last_response)
        except JSONDecodeError:
            tool_output = {}

        response: GameState = GameState(**tool_output)
        game_round = state.get('round',0)

        if game_round==0:
            result = {
                "messages": [{"role": "assistant", "content": f"Round {game_round}: completed"}],
                "article": response.article,
                "title": response.title,
                "round": 1
            }
        else:
            result = {
                "messages": [{"role": "assistant", "content": f"Round {game_round}: completed"}],
                "predicted_words": response.predicted_words,
                "article_in_progress": response.article_in_progress,
                "round": 1
            }
        return result
    
    def route_based_on_state(self, state: State) -> str:
        """Route to END if title matches, otherwise continue to player."""
        if state.get('title_prediction') and state.get("title") == state.get("title_prediction"):
            return "END"
        return "player"
        
    async def build_graph(self):
        """Build LangGraph workflow."""
        graph_builder = StateGraph(State)

        graph_builder.add_node("player", self.player)
        graph_builder.add_node("tools", ToolNode(tools=self.tools))
        graph_builder.add_node("master_tool", self.master_tool)
        graph_builder.add_node("master_output", self.master_output)

        graph_builder.add_edge("master_tool", "tools")
        graph_builder.add_edge("tools", "master_output")
        graph_builder.add_edge("player", "master_tool")
        graph_builder.add_conditional_edges("master_output", self.route_based_on_state, {"player": "player", "END": END})
        graph_builder.add_edge(START, "master_tool")

        self.graph = graph_builder.compile(checkpointer=self.memory)

    async def run_game(self):
        """Run game and stream state updates as JSON."""

        input_messages = {"messages": [{"role": "user", "content": "State the game"}]}
        config = {"configurable": {"thread_id": self.id}, "recursion_limit": 150}

        game_state = {}
        async for chunk in self.graph.astream(input=input_messages, config=config, stream_mode="updates"):
            for key, values in chunk.items():
                game_state["current_node"] = key
                for k in GameState.model_fields.keys():
                    if values.get(k):
                        game_state[k] = values.get(k)

            yield json.dumps(game_state, indent=2)

