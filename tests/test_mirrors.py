from detector.mirrors import (DEFAULT_STYLE, clean_script, clean_title, continue_messages,
                              repetition_ratio, script_from_title_messages, style_for, target_words,
                              title_messages)

BODY = ("the empire grew larger every single year until it could not hold its own borders. "
        "taxes rose, the army was stretched thin across three continents, and rival emperors "
        "fought over the throne while trade routes collapsed. by the fifth century the western "
        "half had splintered into kingdoms ruled by the very generals once hired to defend it")


def test_casual_prompt_only_when_asked():
    plain = script_from_title_messages(BODY, "Rome", "Education", 300)[-1]["content"]
    casual = script_from_title_messages(BODY, "Rome", "Education", 300, casual=True)[-1]["content"]
    assert "off the cuff" not in plain and "off the cuff" in casual
    assert casual.endswith(plain.split("long.")[-1])      # SPOKEN_ONLY still closes the prompt


def test_style_lookup():
    assert "storytelling" in style_for("Education", "narration")
    assert style_for("Education").startswith("an educational YouTube video, such as")
    assert style_for("cooking-shorts") == DEFAULT_STYLE
    assert style_for(None) == DEFAULT_STYLE


def test_target_words_rounds_and_caps():
    assert target_words("word " * 234) == 230
    assert target_words("word " * 10) == 50
    assert target_words("word " * 5000, cap=900) == 900


def test_double_prompt_structure():
    msgs = script_from_title_messages(BODY, "Why Rome Fell", "explainer", 300)
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[0] == title_messages(BODY)[0]
    assert "Why Rome Fell" in msgs[2]["content"] and "around 300 words" in msgs[2]["content"]
    assert "Do not include a title" in msgs[2]["content"]


def test_continue_prompt_uses_opening_words():
    msgs = continue_messages("one two three four five six", "Entertainment", 200, opening_words=3,
                             fmt="listicle")
    assert '"one two three"' in msgs[0]["content"]
    assert "an entertainment YouTube video, made as a countdown or list video" in msgs[0]["content"]


def test_middle_chunk_prompt_forbids_intro_and_signoff():
    for msgs in (continue_messages(BODY, "narration", 300, position="middle"),
                 script_from_title_messages(BODY, "Rome", "narration", 300, position="middle")):
        prompt = msgs[-1]["content"]
        assert "middle of the script" in prompt
        assert "do not include an introduction" in prompt


def test_full_prompt_has_no_part_instruction():
    prompt = continue_messages(BODY, "narration", 300)[0]["content"]
    assert prompt.startswith("Write the script for")
    assert "section" not in prompt


def test_clean_title():
    assert clean_title('Title: "Why Rome Really Fell."\nExtra line') == "Why Rome Really Fell"
    assert clean_title("**The Fall of Rome**") == "The Fall of Rome"


def test_clean_script_strips_tells():
    raw = ("Sure! Here's the script for your video:\n\n"
           "**The Fall of Rome**\n\n"
           "[INTRO MUSIC]\n"
           "Narrator: " + BODY + " (pause) and so it ended.\n\n"
           "Let me know if you'd like any changes!")
    text, reason = clean_script(raw)
    assert reason == "ok"
    assert text.startswith("the empire grew")
    for tell in ("Sure", "**", "[", "Narrator", "(pause)", "Let me know"):
        assert tell not in text


def test_truncated_last_word_dropped():
    text, _ = clean_script(BODY + " and the narr")
    assert text.endswith("and the")
    text, _ = clean_script(BODY + " and it ended.")
    assert text.endswith("it ended.")


def test_refusal_discarded():
    assert clean_script("I'm sorry, but I can't help with that request. " + BODY) == (None, "refusal")


def test_normal_speech_is_not_a_refusal():
    text, reason = clean_script("I can't believe how fast this happened. " + BODY)
    assert reason == "ok"


def test_residual_tell_discarded():
    text, reason = clean_script(BODY + " here is the script you asked for, word count: 400 " + BODY)
    assert text is None and reason == "residual_tell"


def test_too_short_discarded():
    assert clean_script("hello there friends") == (None, "too_short")


def test_repetition_ratio():
    assert repetition_ratio(BODY) == 0.0
    assert repetition_ratio("") == 0.0
    assert repetition_ratio("this edge first " * 30) > 0.9


def test_looping_output_discarded():
    loop = BODY + " so we're going to cut these two pieces and do this edge first" * 15
    assert clean_script(loop) == (None, "repetitive")


def test_normal_speech_repeats_are_kept():
    # real transcripts repeat short phrases ("you know", "I love") - that must stay "ok"
    text = BODY + " and you know I love it, I really love it, you know what I mean."
    assert clean_script(text)[1] == "ok"
