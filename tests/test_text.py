from detector.text import chunk_position, chunk_words, normalize_transcript


def _words(n):
    return " ".join(f"w{i}" for i in range(n))


def test_chunks_are_balanced_and_cover_everything():
    chunks, n = chunk_words(_words(1000), size=350)
    sizes = [len(c.split()) for _, c in chunks]
    assert n == 3 and len(chunks) == 3
    assert max(sizes) - min(sizes) <= 1                      # 333/333/334, not 350/350/300
    assert " ".join(c for _, c in chunks) == _words(1000)   # nothing lost or reordered


def test_short_text_is_one_chunk():
    chunks, n = chunk_words(_words(120), size=350)
    assert n == 1 and chunks == [(0, _words(120))]


def test_avoids_chunks_below_min_words():
    chunks, _ = chunk_words(_words(500), size=200, min_words=200)
    assert all(len(c.split()) >= 200 for _, c in chunks)


def test_cuts_at_sentence_ends_when_available():
    sentence = "this is one sentence of ten words in it now."   # ends with a period
    text = " ".join([sentence] * 70)                             # 700 words
    chunks, _ = chunk_words(text, size=350)
    assert chunks[0][1].endswith(".")


def test_max_chunks_keeps_evenly_spaced_original_indices():
    chunks, n = chunk_words(_words(3500), size=350, max_chunks=4)
    assert n == 10
    assert [i for i, _ in chunks] == [0, 3, 6, 9]


def test_empty_text():
    assert chunk_words("   ") == ([], 0)


def test_chunk_position():
    assert chunk_position(0, 1) == "full"
    assert chunk_position(0, 4) == "start"
    assert chunk_position(2, 4) == "middle"
    assert chunk_position(3, 4) == "end"
    assert chunk_position(float("nan"), None) == "full"


def test_manual_and_asr_captions_normalize_the_same():
    manual = "[Music] So, today we're going to talk about... WHY Rome fell! >> Right?"
    asr = "so today we're going to talk about why rome fell right"
    assert normalize_transcript(manual) == asr


def test_strips_tags_timestamps_and_notes():
    t = "♪ intro ♪ 0:05 Welcome back (applause) to the channel [Laughter] 01:02:03 okay"
    assert normalize_transcript(t) == "intro welcome back to the channel okay"


def test_keeps_contractions_but_not_quotes():
    assert normalize_transcript("He said 'it's fine' and didn’t care") == "he said it's fine and didn't care"


def test_html_entities_from_caption_json():
    assert normalize_transcript("it&#39;s &amp; that") == "it's that"


def test_ordinary_parentheses_are_kept():
    assert normalize_transcript("the treaty (signed in 1648) ended it") == "the treaty signed in 1648 ended it"


def test_idempotent():
    t = "[Music] Hello, World! 1:23 It's (pause) GREAT."
    once = normalize_transcript(t)
    assert normalize_transcript(once) == once
