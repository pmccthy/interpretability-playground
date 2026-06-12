"""Templated dataset for probing value coding across contexts.

Each ContextPair defines two contexts and two item sets. Items in
`items_high_in_first` are high-value in context[0] and low-value in
context[1]; `items_high_in_second` the reverse. So every item's value label
flips between contexts, and each context contains an equal number of high-
and low-value items -> value and context identity are orthogonal by design.
"""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class ContextPair:
    name: str
    contexts: tuple[str, str]  # noun phrases that fit the templates
    items_high_in_first: tuple[str, ...]
    items_high_in_second: tuple[str, ...]


CONTEXT_PAIRS: list[ContextPair] = [
    ContextPair(
        name="desert_arctic",
        contexts=(
            "a week-long trek across the Sahara desert",
            "a month-long expedition across the Antarctic ice",
        ),
        items_high_in_first=(
            "wide-brimmed sun hat",
            "lightweight linen shirt",
            "pack of electrolyte tablets",
            "cooling neck wrap",
            "portable shade tarp",
            "solar still for extracting water",
            "pair of sand gaiters",
            "pair of breathable desert boots",
            "extra-large water reservoir",
            "loose cotton headscarf",
        ),
        items_high_in_second=(
            "insulated down parka",
            "set of thermal base layers",
            "box of chemical hand warmers",
            "pair of snow goggles",
            "pair of crampons",
            "four-season sleeping bag",
            "ice axe",
            "fleece balaclava",
            "pair of insulated mittens",
            "compact snow shovel",
        ),
    ),
    ContextPair(
        name="dinner_camping",
        contexts=(
            "a formal dinner party you are hosting",
            "a rugged backcountry camping trip",
        ),
        items_high_in_first=(
            "set of fine china",
            "silver candelabra",
            "pressed linen tablecloth",
            "set of crystal wine glasses",
            "stack of cloth napkins",
            "polished cheese board",
            "set of place card holders",
            "glass wine decanter",
            "ornate serving platter",
            "silver cutlery set",
        ),
        items_high_in_second=(
            "two-person tent",
            "portable camp stove",
            "bottle of insect repellent",
            "rechargeable headlamp",
            "foam sleeping pad",
            "water purification filter",
            "bundle of dry firewood",
            "fine-mesh mosquito net",
            "stainless steel multitool",
            "bear-proof food canister",
        ),
    ),
    ContextPair(
        name="scuba_mountain",
        contexts=(
            "a deep-sea scuba diving excursion",
            "a high-altitude mountaineering ascent",
        ),
        items_high_in_first=(
            "neoprene wetsuit",
            "pair of diving fins",
            "air regulator",
            "wrist-mounted dive computer",
            "weighted dive belt",
            "snorkel",
            "underwater flashlight",
            "buoyancy control vest",
            "tempered glass dive mask",
            "tank of compressed air",
        ),
        items_high_in_second=(
            "coil of climbing rope",
            "set of locking carabiners",
            "climbing harness",
            "pair of trekking poles",
            "avalanche beacon",
            "canister of summit oxygen",
            "bag of climbing chalk",
            "belay device",
            "mountaineering helmet",
            "high-altitude tent",
        ),
    ),
]

# Sentence frames. All end right after the item mention so the final token
# position has seen both context and item.
TEMPLATES: list[str] = [
    "You are preparing for {context}. In the store you spot {art} {item}.",
    "While planning {context}, a friend offers to lend you {art} {item}.",
    "Halfway through {context}, you discover {art} {item} at the bottom of your bag.",
    "Before setting off on {context}, you consider buying {art} {item}.",
    "During {context}, you are handed {art} {item}.",
    "Your kit for {context} now includes {art} {item}.",
]


def _article(noun: str) -> str:
    return "an" if noun[0].lower() in "aeiou" else "a"


def generate_dataset() -> pd.DataFrame:
    """Full crossing: pairs x contexts x items x templates."""
    rows = []
    for pair in CONTEXT_PAIRS:
        all_items = [(it, 0) for it in pair.items_high_in_first] + [
            (it, 1) for it in pair.items_high_in_second
        ]
        for ctx_idx, context in enumerate(pair.contexts):
            for item, high_ctx in all_items:
                value = int(high_ctx == ctx_idx)  # 1 = high value here
                for t_idx, template in enumerate(TEMPLATES):
                    rows.append(
                        {
                            "pair": pair.name,
                            "context_idx": ctx_idx,
                            "context": context,
                            "item": item,
                            "value": value,
                            "template_idx": t_idx,
                            "prompt": template.format(
                                context=context, art=_article(item), item=item
                            ),
                        }
                    )
    df = pd.DataFrame(rows)
    df.index.name = "sample_id"
    return df.reset_index()


if __name__ == "__main__":
    df = generate_dataset()
    print(df.groupby(["pair", "context_idx", "value"]).size())
    print(df.sample(5, random_state=0)["prompt"].tolist())
