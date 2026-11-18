from detector.domains import TITLE_RULES, domain_for, format_from_title
from detector.mirrors import DEFAULT_STYLE, FORMATS, UNKNOWN_DOMAIN, style_for


def test_every_title_format_has_a_prompt_phrase():
    assert {f for f, _ in TITLE_RULES} <= set(FORMATS)


def test_domain_is_the_youtube_category():
    assert domain_for("Gaming") == "Gaming"
    assert domain_for(" howto & style ") == "Howto & Style"
    assert domain_for("unknown") == UNKNOWN_DOMAIN
    assert domain_for(None) == UNKNOWN_DOMAIN
    assert domain_for(float("nan")) == UNKNOWN_DOMAIN
    assert domain_for("Some New Category") == UNKNOWN_DOMAIN


def test_title_formats():
    # the real failure case: a Python tutorial filed under "Film & Animation"
    assert format_from_title("Introduction 6 | List methods, add method, & range") == "tutorial"
    assert format_from_title("iPhone 12 Review: worth the upgrade?") == "review"
    assert format_from_title("Lecture 3: How to solve recurrences") == "lecture"   # rule order
    assert format_from_title("Top 10 mistakes beginners make") == "listicle"
    assert format_from_title("Weekend VLOG: moving apartments") == "unscripted"
    assert format_from_title("Minecraft Let's Play #12") == "unscripted"
    assert format_from_title("The Story of the Titanic") == "narration"
    assert format_from_title("Jalen Hurts, Philadelphia Eagles: 2020 NFL Draft Analysis") is None
    assert format_from_title(None) is None


def test_no_false_hits_inside_words():
    assert format_from_title("Guidelines for newsletters") is None   # not "guide" / "news"


def test_prompt_combines_category_and_format():
    plain = style_for("Gaming")
    assert plain.startswith("a gaming YouTube video, such as") and "let's play" in plain
    combined = style_for("Gaming", "review")
    assert combined.startswith("a gaming YouTube video, made as a review")
    assert "such as" not in combined                      # explicit format replaces the typical list
    assert style_for("Film & Animation", "tutorial").startswith("a film and animation YouTube video, made as")
    assert style_for(UNKNOWN_DOMAIN) == DEFAULT_STYLE
    assert style_for(UNKNOWN_DOMAIN, "news").startswith("a YouTube video, made as a news report")
    assert style_for("Gaming", float("nan")) == plain     # blank format from a CSV
