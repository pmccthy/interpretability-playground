"""Factorial sentiment x topic x tense dataset for testing whether an LLM
encodes sentiment abstractly -- invariant to topic and grammatical tense --
using the CCGP / parallelism-score design from Bernardi et al. (2020).
Sentiment is a positive control: it's a feature LLMs are known to encode
fairly linearly, so it should show high CCGP/PS if the metrics and pipeline
are working, in contrast to the harder (and murkier) value_coding case.

3 binary features -> 8 conditions, encoded as

    condition_id = sentiment_bit * 4 + topic_bit * 2 + tense_bit
    sentiment_bit: 0 = positive, 1 = negative
    topic_bit:     0 = restaurant, 1 = movie
    tense_bit:     0 = present,   1 = past

matching interplib.geometry.factorial_matched_pairs's bit convention
(bit 0 = most-significant feature, i.e. feature index 0 = sentiment,
1 = topic, 2 = tense).
"""

import pandas as pd

SENTIMENTS = ["positive", "negative"]
TOPICS = ["restaurant", "movie"]
TENSES = ["present", "past"]

# Topic-specific nouns double as the item-identity grouping key, so
# item-held-out CV (as in value_coding) can rule out lexical leakage: each
# noun appears with both sentiments, both tenses, and all adjectives/
# templates, but only within its own topic.
TOPIC_NOUNS: dict[str, tuple[str, ...]] = {
    "restaurant": (
        "the meal", "the service", "the menu", "the atmosphere", "the dessert",
    ),
    "movie": (
        "the plot", "the acting", "the soundtrack", "the cinematography", "the ending",
    ),
}

SENTIMENT_ADJECTIVES: dict[str, tuple[str, ...]] = {
    "positive": ("wonderful", "excellent", "fantastic", "outstanding", "delightful"),
    "negative": ("terrible", "awful", "disappointing", "mediocre", "unpleasant"),
}

# (present, past) template pairs -- kept parallel so the two tenses are
# otherwise-matched sentence frames, not confounded with wording.
TEMPLATE_PAIRS: tuple[tuple[str, str], ...] = (
    ("I think {noun} is {adj}.", "I thought {noun} was {adj}."),
    ("Honestly, {noun} is {adj} tonight.", "Honestly, {noun} was {adj} that night."),
    ("Everyone agrees that {noun} is {adj}.", "Everyone agreed that {noun} was {adj}."),
)


def _condition_id(sentiment_bit: int, topic_bit: int, tense_bit: int) -> int:
    return sentiment_bit * 4 + topic_bit * 2 + tense_bit


def generate_dataset() -> pd.DataFrame:
    """Full crossing of sentiment x topic x tense x noun x adjective x template."""
    rows = []
    for s_bit, sentiment in enumerate(SENTIMENTS):
        for t_bit, topic in enumerate(TOPICS):
            for n_bit, tense in enumerate(TENSES):
                cond = _condition_id(s_bit, t_bit, n_bit)
                for noun in TOPIC_NOUNS[topic]:
                    for adj in SENTIMENT_ADJECTIVES[sentiment]:
                        for t_idx, (pres, past) in enumerate(TEMPLATE_PAIRS):
                            template = pres if tense == "present" else past
                            prompt = template.format(noun=noun, adj=adj)
                            rows.append({
                                "condition_id": cond,
                                "sentiment": sentiment,
                                "sentiment_bit": s_bit,
                                "topic": topic,
                                "topic_bit": t_bit,
                                "tense": tense,
                                "tense_bit": n_bit,
                                "item": noun,
                                "adjective": adj,
                                "template_idx": t_idx,
                                "prompt": prompt,
                            })
    df = pd.DataFrame(rows)
    df.index.name = "sample_id"
    return df.reset_index()


if __name__ == "__main__":
    df = generate_dataset()
    print(df.groupby(["sentiment", "topic", "tense"]).size())
    print(df.sample(5, random_state=0)["prompt"].tolist())
