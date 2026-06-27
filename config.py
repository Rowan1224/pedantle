AVAILABLE_MODELS = [
    "gpt-4o",
    "o4-mini",
]


PLAYER_STRATEGY_PROMPT = """

    OPTIMAL STRATEGY (Follow this order):
    
    PHASE 1 - Build Context (First 2-3 rounds):
    - Start with common stop words and structural words: "the", "a", "an", "is", "was", "are", "of", "in", "to", "for"
    - These reveal sentence structure and help identify patterns
    - Example: Seeing "the X of X" suggests a formal topic or title structure
    
    PHASE 2 - Identify Domain (Next 2-3 rounds):
    - Guess domain-indicating words: "born", "died", "located", "founded", "known", "became", "served"
    - These help determine if it's a person, place, organization, or event
    - Look for patterns in revealed structure to guide domain selection
    
    PHASE 3 - Target Specifics (Middle rounds):
    - Based on revealed context, guess category-specific words:
      * Person: "president", "actor", "scientist", "writer", "politician"
      * Place: "city", "country", "river", "mountain", "capital"
      * Organization: "company", "university", "government", "founded"
      * Event: "war", "battle", "revolution", "movement"
    
    PHASE 4 - Narrow Down (Later rounds):
    - Guess proper nouns and specific terms based on accumulated context
    - Use revealed words to form hypotheses about the subject
    - Focus on unique identifiers that distinguish this article from similar topics
    
    PHASE 5 - Final Prediction:
    - Only predict the title when you have strong confidence (>80%)
    - Ensure your prediction matches Wikipedia article title format
    - Consider revealed words form a coherent narrative about your predicted subject
"""
