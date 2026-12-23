import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "eval_style", Path(__file__).parent.parent / "tools" / "eval_style.py"
)
es = importlib.util.module_from_spec(spec)
spec.loader.exec_module(es)


def test_empty_list_reports_zero_count():
    assert es.style_stats([]) == {"count": 0}


def test_length_distribution_is_reported():
    stats = es.style_stats(["a", "abc", "abcdefghij"])
    assert stats["length_chars"] == {"min": 1, "median": 3, "p90": 10, "max": 10}


def test_emoji_rate_counts_emoji_code_points():
    stats = es.style_stats(["ok \U0001F600\U0001F600", "plain"])
    # 2 emoji among 10 characters in total ("ok" + space + 2 emoji = 5, "plain" = 5)
    assert stats["emoji_per_100_chars"] == round(100 * 2 / 10, 2)


def test_language_mix_separates_latin_and_cyrillic():
    stats = es.style_stats(["abc", "аб"])  # Latin letters and two Cyrillic letters
    assert stats["language_mix"] == {"cyrillic": 0.4, "latin": 0.6}


def test_empty_and_whitespace_replies_are_flagged():
    flags = es.flag_replies(["hi", "", "   ", "ok"])
    assert flags["empty"] == [1, 2]


def test_reply_repeating_context_is_flagged_case_and_space_insensitively():
    replies = ["Sure thing", "something new"]
    contexts = [["sure   THING"], ["unrelated"]]
    flags = es.flag_replies(replies, contexts)
    assert flags["repeats_context"] == [0]
    assert flags["empty"] == []


def test_output_never_contains_reply_text(capsys, tmp_path):
    replies_path = tmp_path / "r.json"
    replies_path.write_text('["synthetic secret phrase here", ""]', encoding="utf-8")
    assert es.main([str(replies_path)]) == 0
    out = capsys.readouterr().out
    assert "synthetic secret phrase" not in out
    assert '"empty": [' in out


def test_reply_contained_in_a_context_message_is_flagged():
    flags = es.flag_replies(["see you at the station"], [["hey, see you at the station, ok?"]])
    assert flags["repeats_context"] == [0]


def test_reply_sharing_a_run_of_eight_words_with_context_is_flagged():
    context = "the film was long and the hall was cold and we left before the end"
    reply = "we agreed the film was long and the hall was cold so yes"
    assert es.flag_replies([reply], [[context]])["repeats_context"] == [0]


def test_reply_sharing_only_short_phrases_with_context_is_not_flagged():
    flags = es.flag_replies(["the film was long but fine"], [["the film was long and the hall was cold"]])
    assert flags["repeats_context"] == []


def test_short_reply_inside_a_longer_word_is_not_flagged():
    # "yes" is a fragment of "yesterday", not a repeat of the context
    flags = es.flag_replies(["yes"], [["see you yesterday"]])
    assert flags["repeats_context"] == []
    flags = es.flag_replies(["no"], [["nothing to say here"]])
    assert flags["repeats_context"] == []


def test_whole_word_reply_inside_context_is_still_flagged():
    flags = es.flag_replies(["yes"], [["well, yes indeed"]])
    assert flags["repeats_context"] == [0]


def test_rates_of_empty_replies_do_not_divide_by_zero():
    # two empty replies have zero characters in total; the rates are 0, not an exception
    stats = es.style_stats(["", ""])
    assert stats["emoji_per_100_chars"] == 0.0
    assert stats["punctuation_per_100_chars"] == 0.0


def test_language_mix_divides_by_letters_not_by_all_characters():
    # 6 letters in 7 characters: the space is not a language
    assert es.style_stats(["abc def"])["language_mix"] == {"latin": 1.0}


def test_a_space_is_not_counted_as_an_other_script():
    assert es.style_stats(["a b"])["language_mix"] == {"latin": 1.0}


def test_terminal_punctuation_rate_divides_by_replies_and_only_counts_q_x_dot():
    # "ends:" ends with a colon (not terminal), "trails. " only ends with a dot after trimming
    assert es.style_stats(["ends:", "trails. "])["ends_with_terminal_punct_rate"] == 0.5


def test_punctuation_counts_unicode_punctuation_not_symbols():
    # "+" is a math symbol, not punctuation
    assert es.style_stats(["a+b"])["punctuation_per_100_chars"] == 0.0


def test_the_sun_symbol_is_counted_as_emoji():
    # U+2600 is in the 2600-27BF emoji range, outside the 1F000 blocks
    assert es.style_stats(["\u2600"])["emoji_per_100_chars"] == 100.0


def test_a_shared_run_of_exactly_eight_words_is_a_repeat():
    context = "one two three four five six seven eight nine ten"
    reply = "x one two three four five six seven eight y"
    assert es.flag_replies([reply], [[context]])["repeats_context"] == [0]


def test_a_shared_run_of_seven_words_is_not_a_repeat():
    context = "one two three four five six seven eight nine ten"
    reply = "x one two three four five six seven y"
    assert es.flag_replies([reply], [[context]])["repeats_context"] == []


def test_a_reply_of_exactly_eight_words_sharing_a_run_is_a_repeat():
    context = "a one two three four five six seven eight nine"
    reply = "one two three four five six seven eight"
    assert es.flag_replies([reply], [[context]])["repeats_context"] == [0]


def test_the_top_of_the_emoji_range_is_counted():
    # U+2728 and U+27BF are the last code points of the 2600-27BF range; U+2800 (braille) is past it
    assert es.style_stats(["\u2728"])["emoji_per_100_chars"] == 100.0
    assert es.style_stats(["\u27bf"])["emoji_per_100_chars"] == 100.0
    assert es.style_stats(["\u2800"])["emoji_per_100_chars"] == 0.0


def test_a_run_at_the_end_of_a_long_context_is_found():
    # the shared run is the last eight words of a long context: an exclusive range misses it. The reply is not a
    # substring of the context, so only the run rule can catch it.
    context = "a b c d e f g h i one two three four five six seven eight"
    reply = "one two three four five six seven eight nine"
    assert es.flag_replies([reply], [[context]])["repeats_context"] == [0]


def test_a_run_at_the_end_of_a_long_reply_is_found():
    # mirror case: the run ends the reply, and the reply is not a substring of the context
    context = "one two three four five six seven eight nine"
    reply = "a b c d e f g h i one two three four five six seven eight"
    assert es.flag_replies([reply], [[context]])["repeats_context"] == [0]
