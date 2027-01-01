"""The prompts behind "select prompt": each set tests something different. Texts are cut to an exact number of tokens."""

SHORT, LONG = 20, 100

TEXTS = [
    "The old lighthouse keeper climbed the stairs every evening to light the lamp before the ships came home. He had done it for thirty years, through storms and quiet nights, and he knew every step by heart. One night in the middle of winter the lamp would not start. He checked the oil, cleaned the glass and tried again, but the room stayed dark. Far out on the water he could see a small light moving slowly toward the rocks. He ran down to the shed, pulled out an old metal bucket, filled it with dry wood and carried it back up to the top of the tower, where the wind was",
    "Scientists at the research station have been measuring the thickness of the ice since the early spring. Every morning two of them walk out with a drill, a long ruler and a notebook, and they write down the depth at ten different points. The numbers looked normal for the first few weeks, and then they began to change. By the end of the month the ice near the river was much thinner than anyone had expected, while the ice close to the mountain had not changed at all. The team met that evening to talk about what could cause such a difference, and the first idea was that the",
    "To make a good loaf of bread at home you only need flour, water, salt and a little yeast. Mix the flour and the water first and let them rest for half an hour, because this makes the dough much easier to work with. Then add the salt and the yeast and fold the dough over itself several times until it feels smooth. Cover the bowl with a cloth and leave it in a warm place for about three hours. When the dough has doubled in size, shape it into a ball, put it in a hot pan with a lid and bake it until the top is dark brown. After that you should",
    "The city council voted on Tuesday to build a new bridge across the river, ending a debate that had lasted for almost ten years. Supporters said the old bridge was too narrow for the number of cars that use it every day, and that repairs had become more expensive each winter. Opponents argued that the money should go to buses and trains instead, and asked for another study of the traffic. The final vote was seven to four. Work is expected to start next summer and to take about two years, and during that time drivers will have to use the road through the northern part of",
]

# key: title, what to look at, tokens in each request
SETS = {
    "short": ("short prompt", "little to read before the first token, small cache", [SHORT]),
    "long": ("long prompt", "more to read before the first token, bigger cache", [LONG]),
    "uniform-short": ("uniform short", "small caches, all the same size", [SHORT] * 4),
    "uniform-long": ("uniform long", "big caches, all the same size", [LONG] * 4),
    "mixed": ("mixed", "short and long, so the cache sizes differ", [SHORT, LONG, SHORT, LONG]),
}


def prompts(tokenizer, key):
    """The text of every request in a set."""
    texts = [tokenizer.decode(tokenizer.encode(text).ids[:n]) for text, n in zip(TEXTS, SETS[key][2])]
    assert [len(tokenizer.encode(t).ids) for t in texts] == SETS[key][2]
    return texts
