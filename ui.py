import json
import re
import gradio as gr
from gradio.themes import Soft
from game import Game

async def play_game(model, max_words):
    """Generator that yields game state updates for Gradio"""
    game = Game(model=model, max_word_guess=max_words)
    await game.setup()
    await game.build_graph()
    
    async for state_json in game.run_game():
        state = json.loads(state_json)
        yield state

def reveal_words_locally(article, revealed_words, new_words):
    """
    Client-side word revealing logic.
    Reveals words in the article based on accumulated guesses.
    
    Args:
        article: Full article text
        revealed_words: List of previously revealed words
        new_words: List of newly guessed words
        
    Returns:
        Tuple of (masked_article, updated_revealed_words_list)
    """
    # Combine all revealed words (avoid duplicates)
    all_revealed = set([w.lower() for w in revealed_words] + [w.lower() for w in new_words])
    
    # Extract words from article
    words_in_article = re.findall(r'\b\w+\b', article.lower())
    
    masked_list = []
    for word in words_in_article:
        if word in all_revealed:
            masked_list.append(word)
        else:
            masked_list.append("X")
    
    return " ".join(masked_list), list(all_revealed)

def format_masked_article(masked_article):
    """Format the masked article for display with styling"""
    if not masked_article:
        return "⏳ Waiting for game to start..."
    
    words = masked_article.split()
    formatted = []
    for word in words:
        if word == "X":
            formatted.append("▪️")
        else:
            # Use span with color to ensure visibility
            formatted.append(f'<span style="color: #2563eb; font-weight: bold;">{word}</span>')
    
    return " ".join(formatted)

def format_predicted_words(next_words):
    """Format the AI's current word predictions"""
    if not next_words:
        return ""
    return f"🤖 **AI is predicting:** {', '.join(next_words)}"

def format_title_prediction(title_prediction):
    """Format the title prediction"""
    if not title_prediction:
        return ""
    return f"🎯 **AI predicts title:** {title_prediction}"

def check_winner(state):
    """Check if the game is won"""
    if state.get('title_prediction') and state.get('title'):
        if state['title_prediction'].lower() == state['title'].lower():
            return f"🎉 **WINNER!** The article was: **{state['title']}**"
    return ""

def calculate_progress(masked_article):
    """Calculate percentage of article revealed"""
    if not masked_article:
        return 0
    words = masked_article.split()
    if not words:
        return 0
    revealed = sum(1 for w in words if w != "X")
    return int((revealed / len(words)) * 100)

async def game_interface(model, max_words):
    """Main game interface that updates in real-time with local word revealing"""
    
    # Local UI state
    revealed_words = []
    article = None
    masked_article = None
    round_counter = 0
    
    async for state in play_game(model, max_words):
        # Get article on first round
        if state.get('article') and not article:
            article = state['article']
            # Initialize with all words masked
            words_count = len(re.findall(r'\b\w+\b', article))
            masked_article = " ".join(["X"] * words_count)
        
        # Check if game is won
        is_winner = (state.get('title_prediction') and state.get('title') and
                    state['title_prediction'].lower() == state['title'].lower())
        
        # If winner, reveal all words in article but don't update revealed_words list
        if is_winner and article:
            # Extract all words from article for display only
            all_words = re.findall(r'\b\w+\b', article.lower())
            masked_article = " ".join(all_words)
            # Don't update revealed_words - keep only the words AI actually guessed
        # Otherwise, when AI predicts new words, reveal them locally
        elif state.get('next_words') and article and state.get("current_node", "")=="player":
            masked_article, revealed_words = reveal_words_locally(
                article,
                revealed_words,
                state['next_words']
            )
            round_counter += 1
        
        # Format for display
        article_display = format_masked_article(masked_article)
        predictions = format_predicted_words(state.get('next_words', []))
        title_pred = format_title_prediction(state.get('title_prediction', ''))
        winner = check_winner(state)
        progress = calculate_progress(masked_article)
        
        # Build word history display - only show words AI actually guessed
        word_history_text = f"Words guessed: {len(revealed_words)}\n\n"
        if revealed_words:
            word_history_text += ', '.join(sorted(revealed_words))
        else:
            word_history_text += "None yet"
        
        # Yield all UI components
        yield (
            article_display,                    # Masked article
            predictions,                        # Current word predictions
            title_pred,                         # Title prediction
            winner,                             # Winner announcement
            f"**Round:** {round_counter}",      # Round counter (local tracking)
            word_history_text,                  # Word history (only guessed words)
            f"**Progress:** {progress}% revealed"  # Progress indicator
        )

def create_ui():
    """Create the Gradio interface"""
    
    # Available models
    MODELS = [
        "gpt-4o",
        "o4-mini",
    ]
    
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
    
    with gr.Blocks(title="Pedantle AI Game", theme=Soft(), css=css) as demo:
        gr.Markdown("# 🎮 Pedantle AI Game")
        gr.Markdown("Watch as AI tries to guess the Wikipedia article!")
        
        # Game configuration
        with gr.Row():
            model_dropdown = gr.Dropdown(
                choices=MODELS,
                value="gpt-4o-mini",
                label="🤖 Select Model",
                interactive=True
            )
            max_words_slider = gr.Slider(
                minimum=1,
                maximum=10,
                value=10,
                step=1,
                label="📊 Max Words per Guess",
                interactive=True
            )
        
        with gr.Row():
            with gr.Column(scale=2):
                # Main article display
                article_display = gr.Markdown(
                    value="⏳ Waiting for game to start...",
                    label="📄 Article",
                    elem_classes="article-display"
                )
            
            with gr.Column(scale=1):
                # Game info panel
                round_display = gr.Markdown("**Round:** 0", elem_classes="game-info")
                progress_display = gr.Markdown("**Progress:** 0% revealed", elem_classes="progress-info")
                word_history = gr.Textbox(
                    label="📝 Guessed Words",
                    lines=10,
                    interactive=False,
                    value="Words guessed: 0\n\nNone yet"
                )
        
        # AI predictions section
        with gr.Row():
            with gr.Column():
                predictions_display = gr.Markdown(
                    value="",
                    label="🔮 Current Predictions"
                )
            with gr.Column():
                title_display = gr.Markdown(
                    value="",
                    label="🎯 Title Prediction"
                )
        
        # Winner announcement
        winner_display = gr.Markdown(
            value="",
            label="🏆 Result"
        )
        
        # Start button
        start_btn = gr.Button("🎮 Start New Game", variant="primary", size="lg")
        
        # Wire up the game logic
        start_btn.click(
            fn=game_interface,
            inputs=[model_dropdown, max_words_slider],
            outputs=[
                article_display,
                predictions_display,
                title_display,
                winner_display,
                round_display,
                word_history,
                progress_display
            ]
        )
    
    return demo

if __name__ == "__main__":
    demo = create_ui()
    demo.launch(share=False, server_name="0.0.0.0", server_port=7860)

# Made with Bob
