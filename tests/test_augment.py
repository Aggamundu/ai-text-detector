import random

import pandas as pd

from detector.augment import augment_training_rows, insert_fillers, numbers_to_digits, strip_fillers


def test_numbers_to_digits_like_captions():
    assert numbers_to_digits("about twenty five people came") == "about 25 people came"
    assert numbers_to_digits("two hundred and ten miles.") == "210 miles."
    assert numbers_to_digits("Forty-two, then three thousand") == "42, then 3000"
    assert numbers_to_digits("ten years") == "10 years"
    assert numbers_to_digits("one of the two best") == "one of the two best"   # lone small numbers stay
    assert numbers_to_digits("and so on and on") == "and so on and on"


def test_strip_fillers_keeps_real_words():
    assert strip_fillers("so um we went uh there, you know, umbrella and summer") == \
        "so we went there, umbrella and summer"


def test_insert_fillers_adds_roughly_the_rate():
    text = " ".join(["word"] * 3000)
    out = insert_fillers(text, 1 / 20, random.Random(0)).split()
    added = len(out) - 3000
    assert 120 < added < 260     # ~150 fillers (some multi-word) + ~37 repeats


def test_augment_touches_only_train_rows():
    df = pd.DataFrame({
        "text": ["twenty five clean ai words here"] * 40 + ["um so uh a human said"] * 40,
        "label": [1] * 40 + [0] * 40,
        "split": (["train"] * 20 + ["test"] * 20) * 2,
    })
    out = augment_training_rows(df, seed=0, ai_filler_frac=1, ai_digit_frac=1, human_strip_frac=1)
    test_rows = out[out.split == "test"]
    assert (test_rows.text == df[df.split == "test"].text).all() and (test_rows.augment == "").all()
    ai_train = out[(out.split == "train") & (out.label == 1)]
    assert ai_train.text.str.startswith("25").all() and (ai_train.augment == "digits+fillers").all()
    hu_train = out[(out.split == "train") & (out.label == 0)]
    assert (hu_train.text == "so a human said").all()
