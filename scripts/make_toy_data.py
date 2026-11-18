"""Write a tiny synthetic dataset to data/toy/toy.csv for smoke-testing the
pipeline (configs/smoke.yaml). It is NOT real data: the 'AI' texts are
templated and trivially separable, so scores on it mean nothing."""
import random
from pathlib import Path

import pandas as pd

TOPICS = ["coffee", "bicycles", "rainforests", "chess", "volcanoes", "jazz", "bread baking",
          "the moon", "honeybees", "trains", "glaciers", "origami", "sharks", "tea", "deserts",
          "violins", "lighthouses", "mushrooms", "kites", "submarines"]
DOMAINS = ["essay", "review", "news"]

HUMAN = [
    "ok so i got into {t} last year and honestly its been a mess but a fun one. my friend kept saying "
    "i was doing it wrong, which, fair. anyway the thing nobody tells you about {t} is how much waiting there is.",
    "Went down a rabbit hole on {t} again. Half of what I read contradicted the other half? Still, I learned a "
    "couple things - mostly that I knew less than I thought. Might write more later if I can be bothered.",
    "My grandad had opinions about {t}. Loud ones. He'd bang the table about it at dinner and we'd all roll "
    "our eyes, but looking back he was right about most of it, which is annoying to admit.",
]
AI = [
    "{T} is a fascinating subject that offers a rich tapestry of history and innovation. Furthermore, it is "
    "important to note that {t} continues to evolve. In conclusion, {t} remains a vital and multifaceted topic.",
    "When we delve into the world of {t}, we uncover a remarkable landscape of ideas. Moreover, {t} plays a "
    "crucial role in many aspects of life. Ultimately, understanding {t} empowers us to appreciate its significance.",
    "In today's fast-paced world, {t} stands as a testament to human curiosity. Additionally, {t} fosters "
    "a deeper understanding of our surroundings. Overall, {t} is a compelling and ever-relevant area of interest.",
]
GENERATORS = ["toy-gen-a", "toy-gen-b", "toy-gen-c"]


def main(out="data/toy/toy.csv", seed=0):
    rng = random.Random(seed)
    rows = []
    for i, topic in enumerate(TOPICS):
        for j in range(3):
            group = f"topic{i}_{j}"
            domain = rng.choice(DOMAINS)
            rows.append({"text": rng.choice(HUMAN).format(t=topic) + f" ({j})", "label": 0,
                         "group": group, "generator": "human", "domain": domain})
            gen = GENERATORS[(i + j) % 3]
            rows.append({"text": rng.choice(AI).format(t=topic, T=topic.capitalize()) + f" ({j})",
                         "label": 1, "group": group, "generator": gen, "domain": domain})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {len(rows)} toy rows to {out}")


if __name__ == "__main__":
    main()
