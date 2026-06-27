import json
import re
import gradio as gr
from gradio.themes import Soft
from game import Game
from config import AVAILABLE_MODELS


async def play_game(model, max_words):
    """Initialise and run a Game instance, yielding parsed state dicts."""
    game = Game(model=model, max_word_guess=max_words)
    await game.setup()
    await game.build_graph()

    async for state_json in game.run_game():
        state = json.loads(state_json)
        yield state


def format_masked_article(masked_article):
    """Render the masked article as HTML: revealed words in blue,
    hidden words as ▪️.
    """
    if not masked_article:
        return "⏳ Waiting for game to start..."

    words = masked_article.split()
    formatted = []
    for word in words:
        if word == "X":
            formatted.append("▪️")
        else:
            formatted.append(
                f'<span style="color: #2563eb; font-weight: bold;">{word}</span>'
            )

    return " ".join(formatted)


def format_predicted_words(next_words):
    """Format the AI's guessed words for display."""
    if not next_words:
        return ""
    return f"🤖 **AI is predicting:** {', '.join(next_words)}"


def format_title_prediction(title_prediction):
    """Format the AI's title prediction for display."""
    if not title_prediction:
        return ""
    return f"🎯 **AI predicts title:** {title_prediction}"


def check_winner(state):
    """Return a winner message if the title prediction matches, else empty string."""
    if state.get("title_prediction") and state.get("title"):
        if (
            state["title_prediction"].lower()
            == state["title"].lower()
        ):
            return f"🎉 **WINNER!** The article was: **{state['title']}**"
    return ""


def calculate_progress(masked_article):
    """Return the percentage of article words that have been revealed."""
    if not masked_article:
        return 0
    words = masked_article.split()
    if not words:
        return 0
    revealed = sum(1 for w in words if w != "X")
    return int((revealed / len(words)) * 100)


async def game_interface(model, max_words):
    """Drive the Gradio UI: consume game state updates and yield
    formatted component values on each round.
    """

    revealed_words = []
    article = None
    masked_article = None
    round_counter = 0

    async for state in play_game(model, max_words):
        # Get article on first round
        if state.get("article") and not article:
            article = state["article"]
            words_count = len(re.findall(r"\b\w+\b", article))
            masked_article = " ".join(["X"] * words_count)

        # Check if game is won
        is_winner = (
            state.get("title_prediction")
            and state.get("title")
            and state["title_prediction"].lower()
            == state["title"].lower()
        )

        if is_winner and article:
            # Reveal full article on win
            all_words = re.findall(r"\b\w+\b", article.lower())
            masked_article = " ".join(all_words)
        elif (
            state.get("next_words")
            and article
            and state.get("current_node", "") == "player"
        ):
            # Words were already revealed by master_tool directly; reflect predicted_words from state
            new_words = state.get("next_words", [])
            revealed_words = list(
                set(
                    [w.lower() for w in revealed_words]
                    + [w.lower() for w in new_words]
                )
            )
            # Rebuild masked article from state's article_in_progress if available, else recompute
            if state.get("article_in_progress"):
                masked_article = state["article_in_progress"]
            round_counter += 1

        # On game over with no winner, show the real title
        game_over = state.get("game_over", False)
        if game_over and not is_winner and state.get("title"):
            winner_text = f"🏳️ **Game over.** The article was: **{state['title']}**"
        else:
            winner_text = check_winner(state)

        article_display = format_masked_article(masked_article)
        predictions = format_predicted_words(
            state.get("next_words", [])
        )
        title_pred = format_title_prediction(
            state.get("title_prediction", "")
        )
        progress = calculate_progress(masked_article)

        word_history_text = (
            f"Words guessed: {len(revealed_words)}\n\n"
        )
        word_history_text += (
            ", ".join(sorted(revealed_words))
            if revealed_words
            else "None yet"
        )

        yield (
            article_display,
            predictions,
            title_pred,
            winner_text,
            f"**Round:** {round_counter}",
            word_history_text,
            f"**Progress:** {progress}% revealed",
        )


def create_ui():
    """Build and return the Gradio Blocks UI and its CSS string."""
    css = """
    .article-display {
        font-size: 1.1em;
        line-height: 1.8;
        padding: 20px;
        background: #f5f5f5 !important;
        border-radius: 8px;
        min-height: 300px;
    }
    .article-display * {
        color: #1f2937 !important;
    }
    .game-info {
        background: #e8f4f8 !important;
        padding: 15px;
        border-radius: 8px;
        margin-bottom: 10px;
    }
    .game-info * {
        color: #0c4a6e !important;
    }
    .progress-info {
        background: #86efac !important;
        padding: 10px;
        border-radius: 8px;
        text-align: center;
        font-weight: bold;
    }
    .progress-info * {
        color: #14532d !important;
    }
    """

    with gr.Blocks(title="Pedantle AI Game") as demo:
        gr.Markdown("# 🎮 Pedantle AI Game")
        gr.Markdown(
            "Watch as AI tries to guess the Wikipedia article!"
        )

        with gr.Row():
            model_dropdown = gr.Dropdown(
                choices=AVAILABLE_MODELS,
                value=AVAILABLE_MODELS[0],
                label="🤖 Select Model",
                interactive=True,
            )
            max_words_slider = gr.Slider(
                minimum=1,
                maximum=10,
                value=10,
                step=1,
                label="📊 Max Words per Guess",
                interactive=True,
            )

        with gr.Row():
            with gr.Column(scale=2):
                article_display = gr.Markdown(
                    value="⏳ Waiting for game to start...",
                    label="📄 Article",
                    elem_classes="article-display",
                )

            with gr.Column(scale=1):
                round_display = gr.Markdown(
                    "**Round:** 0", elem_classes="game-info"
                )
                progress_display = gr.Markdown(
                    "**Progress:** 0% revealed",
                    elem_classes="progress-info",
                )
                word_history = gr.Textbox(
                    label="📝 Guessed Words",
                    lines=10,
                    interactive=False,
                    value="Words guessed: 0\n\nNone yet",
                )

        with gr.Row():
            with gr.Column():
                predictions_display = gr.Markdown(
                    value="", label="🔮 Current Predictions"
                )
            with gr.Column():
                title_display = gr.Markdown(
                    value="", label="🎯 Title Prediction"
                )

        winner_display = gr.Markdown(value="", label="🏆 Result")

        with gr.Row():
            start_btn = gr.Button(
                "🎮 Start New Game", variant="primary", size="lg"
            )
            stop_btn = gr.Button(
                "⏹️ Stop Game", variant="stop", size="lg"
            )

        start_event = start_btn.click(
            fn=game_interface,
            inputs=[model_dropdown, max_words_slider],
            outputs=[
                article_display,
                predictions_display,
                title_display,
                winner_display,
                round_display,
                word_history,
                progress_display,
            ],
        )
        stop_btn.click(fn=None, cancels=[start_event])

    return demo, css


if __name__ == "__main__":
    demo, css = create_ui()
    demo.launch(
        share=False,
        server_name="0.0.0.0",
        server_port=7860,
        theme=Soft(),
        css=css,
    )

# Made with Bob
