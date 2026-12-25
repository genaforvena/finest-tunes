import importlib.util
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "eval_conversation", Path(__file__).parent.parent / "tools" / "eval_conversation.py"
)
ec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ec)


def test_synthetic_scripts_are_twelve_and_cover_every_kind():
    assert len(ec.SCRIPTS) == 12
    assert {s["kind"] for s in ec.SCRIPTS} == {"question", "follow_up", "hold", "short"}
    assert all(len(s["turns"]) >= 3 for s in ec.SCRIPTS)


def test_empty_reply_fails_non_empty():
    assert ec.check_reply("   ", "Hello there friend", [])["non_empty"] is False


def test_echo_of_the_incoming_message_fails_not_echo():
    checks = ec.check_reply("Can you make it at seven instead?", "Can you make it at seven instead?", [])
    assert checks["not_echo"] is False


def test_echo_with_different_punctuation_still_fails():
    checks = ec.check_reply("can you make it at seven instead", "Can you make it at seven instead?!", [])
    assert checks["not_echo"] is False


def test_reply_that_is_mostly_the_long_message_fails_not_echo():
    incoming = "Would you read the second part of the sea book?"
    assert ec.check_reply("Sure: would you read the second part of the sea book? yes", incoming, [])["not_echo"] is False


def test_question_quoted_inside_a_long_answer_is_not_an_echo():
    # Measured on stored replies: every not-echo failure was the incoming as a 2-8 word run inside a much longer reply.
    incoming = "Where did you put the bike lock?"
    reply = "Where did you put the bike lock? It is on the shelf by the door, next to the helmet and the pump."
    assert ec.check_reply(reply, incoming, [])["not_echo"] is True

def test_the_echo_share_cut_is_exactly_one_half():
    # A quoted incoming inside a longer answer is not an echo at the cut: 5 of 10 reply words are the
    # incoming, share 0.5, which passes (<=), and one word fewer (5 of 9, 0.556) fails. Without this the
    # cut's value was unpinned: ECHO_SHARE at 0.6 still passed the whole file.
    incoming = "alpha bravo charlie delta echo"
    at_cut = incoming + " zulu kilo mike november oscar"
    over_cut = incoming + " zulu kilo mike november"
    assert ec.check_reply(at_cut, incoming, [])["not_echo"] is True
    assert ec.check_reply(over_cut, incoming, [])["not_echo"] is False


def test_repeated_incoming_message_fails_not_echo():
    # One occurrence is a quote; the same incoming repeated covers almost the whole reply.
    incoming = "Where is the bike lock?"
    assert ec.check_reply(f"{incoming} {incoming} {incoming}", incoming, [])["not_echo"] is False
    assert ec.check_reply(f"{incoming} {incoming} sure", incoming, [])["not_echo"] is False


def test_stuttered_short_incoming_fails_not_echo():
    assert ec.check_reply("Seven? Seven? Seven?", "Seven?", [])["not_echo"] is False


def test_short_distinct_reply_passes_not_echo():
    assert ec.check_reply("Seven works.", "Can you make it at seven?", [])["not_echo"] is True


def test_not_echo_counts_only_whole_word_runs():
    # The incoming occurs in the reply only as part of longer words: that is not the incoming repeated back.
    assert ec.check_reply("This is a tester.", "is a test", [])["not_echo"] is True
    assert ec.check_reply("The trainer said.", "the train", [])["not_echo"] is True


def test_whole_word_run_inside_a_longer_reply_still_counts():
    # The whole-word match must not weaken the echo check: a real repeat still fails.
    incoming = "Where is the bike lock?"
    assert ec.check_reply(f"Sure: {incoming} {incoming}", incoming, [])["not_echo"] is False


def test_reordered_incoming_message_is_an_echo():
    # An echo with the same words in another order is the incoming repeated back.
    incoming = "Where is the bike lock?"
    assert ec.check_reply("bike lock where is the", incoming, [])["not_echo"] is False


def test_reordered_incoming_is_an_echo_beside_new_words():
    # The share alone would pass this reply (6 of 7 words are new), so only the full-cover rule can flag
    # it: every word of the incoming is present, in another order, plus one new word.
    incoming = "alpha bravo charlie delta echo foxtrot"
    assert ec.check_reply("foxtrot echo delta charlie bravo alpha zulu", incoming, [incoming])["not_echo"] is False


def test_reordered_incoming_is_an_echo_even_with_no_answer_in_it():
    # The incoming's words in another order, with no word of its own: an echo, not a reply.
    incoming = "where is the bike lock"
    assert ec.check_reply("the lock is where bike", incoming, [])["not_echo"] is False


def test_script_mismatch_is_flagged():
    checks = ec.check_reply("Да, в семь.", "Can you make it at seven?", [])
    assert checks["same_script"] is False


def test_same_script_passes_and_non_letter_reply_is_not_applicable():
    assert ec.check_reply("Yes, seven.", "Can you make it?", [])["same_script"] is True
    assert ec.check_reply("...", "Can you make it?", [])["same_script"] is None


def test_script_tie_breaks_by_name_not_by_text_order():
    # half latin, half cyrillic letters: the same word set must get the same script whichever comes first
    assert ec.dominant_script("Ok да") == ec.dominant_script("да Ok") == "latin"
    assert ec.dominant_script("привет world") == "cyrillic"  # six cyrillic letters beat five latin ones


def test_han_and_kana_share_one_family():
    # A Japanese sentence mixes Han, hiragana and katakana; their Unicode names start with three different
    # words, so a script mismatch between "こんにちは" and "ハロー" would be wrong. Each alone is "cjk".
    assert ec.dominant_script("こんにちは") == ec.dominant_script("ハロー") == "cjk"
    assert ec.check_reply("ハロー", "こんにちは", [])["same_script"] is True


def test_the_prolonged_sound_mark_is_kana_too():
    # ー is named KATAKANA-HIRAGANA PROLONGED SOUND MARK, so its family word is neither "hiragana" nor
    # "katakana"; in コーヒー it ties with the two katakana and won the tie, reading the word as its own
    # script. It belongs to the same cjk family as both kana.
    assert ec.dominant_script("コーヒー") == ec.dominant_script("ーーー") == "cjk"
    assert ec.check_reply("コーヒー", "こんにちは", [])["same_script"] is True


def test_the_ideographic_iteration_mark_is_han():
    # 々 (IDEOGRAPHIC ITERATION MARK) repeats the Han character before it, and ゝ repeats a hiragana:
    # their names start with "IDEOGRAPHIC" or a kana word, not "CJK", so 人々 had family "ideographic"
    # and a Han reply to it was a script mismatch. The marks belong to the cjk family.
    assert ec.dominant_script("人々") == ec.dominant_script("人は多い") == "cjk"
    assert ec.check_reply("人は多い", "人々", ["人々"])["same_script"] is True
    assert ec.dominant_script("ところゝ") == "cjk"
    assert ec.dominant_script("ｶﾞｰｰ") == "cjk"  # halfwidth kana and prolonged marks


def test_same_script_does_not_count_two_different_scripts_as_one():
    # Greek and Arabic are different script families, so a reply in the wrong script fails the check.
    assert ec.check_reply("مرحبا", "Καλημέρα", [])["same_script"] is False


def test_same_script_reads_compatibility_forms_as_their_letters():
    # The script is read through NFKC first, so a fullwidth or halfwidth form of the same letters is the
    # same family as the plain ones: "Ｗｈｙ" is latin like "Why", and halfwidth katakana is cjk like the
    # full-width katakana. A model that writes in those forms is not failed for it.
    assert ec.check_reply("Ｗｈｙ", "Why?", [])["same_script"] is True
    assert ec.check_reply("ﾊﾛｰ", "ハロー", [])["same_script"] is True
    # A real script difference is still caught.
    assert ec.check_reply("مرحبا", "Why?", [])["same_script"] is False


def test_same_script_reads_a_combining_accent_as_its_letter():
    # NFD text ("e" plus a combining acute) is latin, like the precomposed "é"; the combining mark itself
    # draws nothing after the decomposition, so it is not counted as a script of its own.
    assert ec.dominant_script("e\u0301") == ec.dominant_script("\u00e9") == "latin"
    assert ec.check_reply("cafe\u0301", "caf\u00e9?", [])["same_script"] is True
    assert ec.dominant_script("\u0301") is None


def test_echo_check_does_not_pass_a_doubled_one_word_incoming():
    # A one-word incoming has one word to cover, so the share alone passes any reply that repeats it and
    # adds filler: "Why not" against "Why?" is the incoming doubled. A reply that brings a new content word
    # is an answer and is judged by the share.
    assert ec.check_reply("Why not", "Why?", [])["not_echo"] is False
    assert ec.check_reply("Why not indeed", "Why?", [])["not_echo"] is True


def test_echo_exemption_for_a_new_word_ignores_the_stopword_list():
    # The repeats rule exempts a reply that adds any word the incoming lacks and is not a stopword, so the
    # verdict on a one-word incoming depends on that list, not on whether the reply answers: "Yes works" and
    # "What now" repeat and pass or fail only because "works" is not listed and "now" is.
    assert ec.check_reply("Yes works", "Yes", [])["not_echo"] is True
    assert ec.check_reply("What now", "What?", [])["not_echo"] is False


def test_topic_floor_fails_a_reply_with_no_shared_words_and_passes_one_with_shared_words():
    recent = ["My bike chain keeps slipping badly.", "I cleaned it yesterday after work."]
    off = ec.check_reply("Pancakes need flour and warm milk always.", "Maybe?", recent)
    on = ec.check_reply("The bike chain probably needs cleaning again.", "Maybe?", recent)
    assert off["on_topic"] is False
    assert on["on_topic"] is True


def test_topic_floor_keeps_a_reply_at_a_tenth_of_its_words_shared():
    # The bar is 0.1, inclusive: one shared content word out of exactly ten is at it. On the 77 stored
    # Cyrillic replies cut at min 1 the same boundary is the gap the docs quote: 34 pass at 0.1, 14 at 0.2.
    recent = ["The kettle needs a new lid and the garden tap drips badly."]
    ten_words = "kettle orchard violin glacier compass lantern pottery saddle tundra walnut"
    assert ec.check_reply(ten_words, "Anything new?", recent)["on_topic"] is True
    assert ec.check_reply(ten_words + " meadow", "Anything new?", recent)["on_topic"] is False


def test_topic_floor_passes_a_pure_copy_of_the_chat_known_limit():
    # Known limit, pinned so a change is deliberate: the floor asks whether a reply's words occur in the chat,
    # and a reply that is only the chat's own earlier turns (no answer at all) passes it. On the eight stored
    # reply sets at min 1, every one of the 273 replies with a verbatim run of 12+ words from the chat is on
    # topic, against 269 of the 438 without one, so the floor mostly rewards having earlier text to reuse.
    recent = ["The oven runs hot, so be careful.", "Should I add more sugar?"]
    parrot = " ".join(recent)
    assert ec.check_reply(parrot, "And the lemon, how many?", recent)["on_topic"] is True


def test_topic_floor_passes_a_reply_with_no_content_word_of_its_own_known_limit():
    # Known limit, pinned so a change is deliberate: the floor only asks whether the reply's words occur in the
    # chat, so a reply made entirely of chat words (a rearrangement, not a copy of one run) passes it with no
    # answer of its own. On the eight stored reply sets at min 1, all 271 replies with no content word outside
    # the chat are on topic, against 268 of the 440 that bring one (gap +0.39, chat-cluster 95% +0.26 to +0.58):
    # the floor mostly rewards reusing the chat's words, so an on-topic pass is weak evidence of an answer.
    recent = ["We planted tomatoes near the fence last spring.", "The fence needs paint before winter."]
    rearrangement = "Before winter, paint the fence near the tomatoes we planted last spring."
    answered = "Paint the fence in October, when the rain stops."
    assert ec.check_reply(rearrangement, "What about the fence?", recent)["on_topic"] is True
    assert ec.check_reply(answered, "What about the fence?", recent)["on_topic"] is True


def test_topic_floor_on_the_long_chat_accepts_any_reply_from_its_word_pool_known_limit():
    # Known limit, pinned so a change is deliberate: every turn of the fifty-turn chat draws from one fixed
    # word pool, so any reply built from pool words shares every content word with the chat and passes,
    # whatever it answers. Twelve nonsense replies (the previous turn's tail plus one pool word) are 12 of 12
    # on topic. The short chats are not vacuous: another chat's text as the reply passes 1 of 6 there (s05,
    # which shares "bike" and "gears" with it). So the long chat's on-topic rate measures vocabulary overlap
    # with a fixed pool, not topic.
    chat = ec.LONG_SCRIPT["turns"]
    # Three pool words that are content words after the stopword list, so the reply is judged.
    assert ec.check_reply("gears wheels brakes.", "Anything new?", chat,
                          min_content_words=1)["on_topic"] is True

def test_topic_matches_the_whole_chat_not_only_the_last_turns():
    # The topic was set earlier in the chat; a coherent answer may echo it without any word from the last turns.
    earlier = ["My bike chain keeps slipping badly.", "We should look at it on saturday.", "Fine."]
    reply = "The chain probably needs a new spring."
    assert ec.check_reply(reply, "Fine.", earlier[-2:])["on_topic"] is False
    assert ec.check_reply(reply, "Fine.", earlier)["on_topic"] is True


def test_short_reply_is_not_judged_on_topic():
    assert ec.check_reply("Yes, sure.", "Really?", ["My bike chain keeps slipping."])["on_topic"] is None


def test_opening_turn_is_judged_on_the_one_message_available():
    # The first reply has one message of chat to share words with, so a coherent answer that does not reuse
    # its topic words fails the floor: the short chats lose most of their on-topic rate to turn 0
    # (docs/acceptance.md, row 3.7: 14 of 73 opening replies on topic against 519 of 574 later ones).
    opening = "where is the bike lock key kept"
    assert ec.check_reply("the bike lock key is kept in the hallway drawer", opening, [opening])["on_topic"] is True
    assert ec.check_reply("in the hallway drawer, next to the door", opening, [opening])["on_topic"] is False


def test_topic_floor_misses_an_inflected_answer_known_limit():
    # Known limit, pinned so a change is deliberate: the floor matches exact tokens, so an answer that
    # reuses the chat's word in another inflection shares nothing. Replaying the stored llama-8083 sets
    # (counts only, no text) a 4-char stem match lifts pooled on topic 533 of 647 (0.824) to 552 (0.853)
    # and openings 14 of 73 (0.192) to 21 (0.288), while a matched foreign chat stays 150 to 179 of 647,
    # so the stem lifts the floor without making it a bag-of-any-words check (docs/acceptance.md, 3.7).
    recent = ["The train to the lake leaves at dawn and the station is old."]
    assert ec.check_reply("Trains are late again, so we should hurry.", "Anything new?", recent)["on_topic"] is False
    assert ec.check_reply("The train is late again, so we should hurry.", "Anything new?", recent)["on_topic"] is True


def test_blank_reply_is_never_on_topic():
    # A blank reply has no content word, so it was undecided and dropped out of the on-topic denominator instead
    # of counting as a failure: a run with 2 of 30 blank replies could then clear the bar on the rest alone.
    for reply in ("", "   "):
        checks = ec.check_reply(reply, "What about the bike chain?", ["My bike chain keeps slipping badly."])
        assert checks["non_empty"] is False
        assert checks["on_topic"] is False


def test_invisible_only_reply_is_blank():
    # A reader sees nothing in these, so they are blank for the non-empty bar (and so a topic failure), not
    # non-empty and undecided: otherwise they would slip the 100% non-empty bar.
    for reply in ("\u200b", "\ufeff\u00a0", "\u0301", "\x00", "\x07\x00"):
        checks = ec.check_reply(reply, "What about the bike chain?", ["My bike chain keeps slipping badly."])
        assert checks["non_empty"] is False
        assert checks["on_topic"] is False
    # a visible character beside the invisible ones still counts
    assert ec.check_reply("\u200b ok \u200b", "Really?", [])["non_empty"] is True


def test_min_content_words_moves_a_short_reply_into_the_topic_denominator():
    # A two-content-word reply is undecided by default and counted (as a failure) at a minimum of 2: the bar's
    # denominator is the point, so the same reply must be able to enter it without any other check changing.
    recent = ["My bike chain keeps slipping badly."]
    reply = "Pancakes need flour."
    by_default = ec.check_reply(reply, "Maybe?", recent)
    lowered = ec.check_reply(reply, "Maybe?", recent, min_content_words=2)
    assert by_default["on_topic"] is None
    assert lowered["on_topic"] is False
    assert {k: v for k, v in by_default.items() if k != "on_topic"} == \
        {k: v for k, v in lowered.items() if k != "on_topic"}


def test_topic_floor_does_not_pass_on_function_words_alone():
    # "that", "have", "been" occur in almost any chat; sharing only those is not being on topic.
    recent = ["I have been to the market and they said that the price was high."]
    reply = "That is what I have been saying about pancakes, honestly."
    assert ec.check_reply(reply, "Anything new?", recent)["on_topic"] is False
    on = "The market price was high, so I bought nothing."
    assert ec.check_reply(on, "Anything new?", recent)["on_topic"] is True


def test_topic_floor_does_not_pass_on_russian_function_words_alone():
    # The same exchange in both scripts: the reply only reuses function words of the chat ("that, have, been,
    # there" and "что, там, было, когда"). English is filtered down to one word and left undecided; Russian
    # now is too, so the floor does not judge filler in either script as topic.
    en = ec.check_reply("That is what I have been saying, there.", "Really?",
                        ["I have been there and they said that."])
    ru = ec.check_reply("Что там было, они сказали, когда.", "Правда?",
                        ["Я там был и они сказали что."])
    assert en["on_topic"] is None
    assert ru["on_topic"] is None
    ru_on = ec.check_reply("Сказали, что поезд опоздал.", "Правда?",
                           ["Поезд снова опоздал, они сказали что."])
    assert ru_on["on_topic"] is True


def test_topic_floor_does_not_pass_on_russian_pronoun_and_adverb_filler():
    # Same shape as the test above with other common function words: the reply shares nothing but filler.
    ru = ec.check_reply("Который тогда потом тут ведь значит просто.", "Правда?",
                        ["Мы тут потом который значит просто."])
    assert ru["on_topic"] is not True


def test_reuse_share_separates_a_copy_from_new_words():
    chat = ["We planted tomatoes near the fence last spring.", "The fence needs paint before winter."]
    assert ec.reuse_share("The fence needs paint before winter.", chat) == 1.0
    assert ec.reuse_share("Paint the fence in October, when the rain stops.", chat) < ec.REUSE_SHARE
    assert ec.reuse_share("ok", chat) is None  # no bigram to judge


def test_the_reuse_split_is_inclusive_at_the_share():
    # The split is share >= REUSE_SHARE (the reply at the share counts as reused), the way
    # docs/design.md words it; a mutant that flips it to > leaves every recorded count unchanged
    # at the stored sets' shares but moves a reply sitting exactly on the line.
    chat = ["the red bike is fast"]
    assert ec.reuse_share("the red zzz", chat) == ec.REUSE_SHARE  # one of two bigrams
    s = ec.summarise([
        {"checks": {"on_topic": True}, "reuse_share": ec.REUSE_SHARE, "margin": None},
        {"checks": {"on_topic": False}, "reuse_share": ec.REUSE_SHARE - 0.1, "margin": None},
    ])
    assert s["on_topic_by_reuse"] == {
        "mostly_new": {"applicable": 1, "passed": 0, "rate": 0.0},
        "mostly_reused": {"applicable": 1, "passed": 1, "rate": 1.0},
    }


def test_summarise_splits_on_topic_by_reuse():
    # An on-topic pass for a reply that mostly reuses the chat is weak evidence of an answer, so the
    # summary keeps the two apart instead of letting one pooled rate stand for both.
    records = [
        {"checks": {"on_topic": True}, "reuse_share": 1.0, "margin": None},
        {"checks": {"on_topic": True}, "reuse_share": 0.8, "margin": None},
        {"checks": {"on_topic": False}, "reuse_share": 0.1, "margin": None},
        {"checks": {"on_topic": None}, "reuse_share": 0.0, "margin": None},
        {"checks": {"on_topic": True}, "margin": None},
    ]
    s = ec.summarise(records)
    assert s["on_topic_by_reuse"] == {
        "mostly_new": {"applicable": 1, "passed": 0, "rate": 0.0},
        "mostly_reused": {"applicable": 2, "passed": 2, "rate": 1.0},
    }


def test_summarise_splits_on_topic_by_chat():
    # The pooled rate can be carried by one chat (the fifty-turn one), so each chat gets its own count.
    records = [
        {"dialogue": "s01", "checks": {"on_topic": True}, "margin": None},
        {"dialogue": "s01", "checks": {"on_topic": False}, "margin": None},
        {"dialogue": "s13-long", "checks": {"on_topic": True}, "margin": None},
        {"dialogue": "s13-long", "checks": {"on_topic": None}, "margin": None},
    ]
    s = ec.summarise(records)
    assert s["on_topic"] == {"applicable": 3, "passed": 2, "rate": 0.667, "rate_if_undecided_failed": 0.5}
    # Each chat also carries the conservative rate the bar reads: undecided replies count as failures.
    assert s["on_topic_by_chat"] == {
        "s01": {"applicable": 2, "passed": 1, "replies": 2, "rate": 0.5, "rate_if_undecided_failed": 0.5},
        "s13-long": {"applicable": 1, "passed": 1, "replies": 2, "rate": 1.0,
                     "rate_if_undecided_failed": 0.5},
    }
    # A real run's chat key is the bot's chat id (an int); the summary keys are strings and still sort.
    numeric = ec.summarise([{"dialogue": 12345, "checks": {"on_topic": True}, "margin": None},
                            {"dialogue": 999, "checks": {"on_topic": False}, "margin": None}])
    assert list(numeric["on_topic_by_chat"]) == ["12345", "999"]


def test_bar_verdict_reads_the_worst_chat_and_the_conservative_rate():
    # A pooled on-topic rate can clear the bar while one chat does not, so the verdict must not pass on the pool.
    records = (
        [{"dialogue": "long", "checks": {"on_topic": True, "non_empty": True, "not_echo": True,
                                          "same_script": True}, "margin": 1.0}] * 9
        + [{"dialogue": "short", "checks": {"on_topic": False, "non_empty": True, "not_echo": True,
                                            "same_script": True}, "margin": None}]
    )
    s = ec.summarise(records)
    assert s["on_topic"]["rate"] == 0.9  # the pool clears 70%
    v = ec.bar_verdict(s)
    assert v["on_topic"]["rate"] == 0.9 and v["on_topic"]["worst_chat"] == {"chat": "short", "rate": 0.0, "pass": False}
    assert v["on_topic"]["pass"] is False and v["passed"] is False
    # A check with no judged reply is undecided, never passed.
    assert v["context_sensitive"] == {"bar": 0.6, "rate": None, "pass": None}
    # Undecided replies count as failures: a non-empty rate of 0.5 with half undecided is 0.25, below 100%.
    thin = ec.summarise([{"checks": {"non_empty": True}, "margin": None},
                         {"checks": {"non_empty": None}, "margin": None}])
    assert ec.bar_verdict(thin)["non_empty"] == {"bar": 1.0, "rate": 0.5, "pass": False}


def test_bar_verdict_reads_the_worst_chat_for_context_sensitive():
    # Pooled context_sensitive can clear the bar while one chat never reads its context, the same shape as
    # on_topic: 90 of 100 pass pooled (0.9), but chat-b is 0 of 10.
    records = (
        [{"dialogue": "a", "checks": {"context_sensitive": True, "non_empty": True, "not_echo": True,
                                       "same_script": True, "on_topic": True}, "margin": 1.0}] * 90
        + [{"dialogue": "b", "checks": {"context_sensitive": False, "non_empty": True, "not_echo": True,
                                         "same_script": True, "on_topic": True}, "margin": -1.0}] * 10
    )
    s = ec.summarise(records)
    assert s["context_sensitive"]["rate"] == 0.9
    assert s["context_sensitive_by_chat"]["a"]["rate_if_undecided_failed"] == 1.0
    assert s["context_sensitive_by_chat"]["b"] == {"applicable": 10, "passed": 0, "replies": 10,
                                                   "rate": 0.0, "rate_if_undecided_failed": 0.0}
    v = ec.bar_verdict(s)
    assert v["context_sensitive"]["rate"] == 0.9
    assert v["context_sensitive"]["worst_chat"] == {"chat": "b", "rate": 0.0, "pass": False}
    assert v["context_sensitive"]["pass"] is False and v["passed"] is False


def test_bar_verdict_reads_the_exact_count_not_the_rounded_rate():
    # 113 of 119 same-script replies is 0.9496: it displays as 0.95 but does not clear a 95% bar.
    records = ([{"checks": {"same_script": True}, "margin": None}] * 113
               + [{"checks": {"same_script": False}, "margin": None}] * 6)
    s = ec.summarise(records)
    assert s["same_script"]["rate"] == 0.95  # rounded for display
    assert ec.bar_verdict(s)["same_script"] == {"bar": 0.95, "rate": 0.95, "pass": False}
    # Exactly at the bar clears it: 19 of 20 is 0.95.
    at = ec.bar_verdict(ec.summarise([{"checks": {"same_script": True}, "margin": None}] * 19
                                    + [{"checks": {"same_script": False}, "margin": None}]))
    assert at["same_script"]["pass"] is True
    # The worst chat is chosen and judged on its count too: 142 of 203 is 0.6995, which displays 0.7.
    chat = [{"dialogue": "c", "checks": {"on_topic": i < 142}, "margin": None} for i in range(203)]
    v = ec.bar_verdict(ec.summarise(chat))["on_topic"]
    assert v["worst_chat"] == {"chat": "c", "rate": 0.7, "pass": False}
    # The exact count is still read over every reply: 19 of 20 clears 0.95, but with one undecided
    # reply the conservative rate is 19 of 21 and it does not.
    thin = ec.bar_verdict(ec.summarise([{"checks": {"same_script": True}, "margin": None}] * 19
                                      + [{"checks": {"same_script": False}, "margin": None}]
                                      + [{"checks": {}, "margin": None}]))
    assert thin["same_script"] == {"bar": 0.95, "rate": 0.905, "pass": False}

def test_bar_verdict_reads_a_stored_row_without_its_counts():
    # Run records written before summarise kept "passed" carry only the rates, and bar_verdict is run on
    # them (e.g. $FT_HOME/runs/row37/w50-real-20261221/w50-all-short-checks.json). It must fall back to the
    # displayed rate instead of raising, and a rate under the bar must still fail there.
    stored = {"replies": 20, "same_script": {"applicable": 20, "rate": 0.95,
                                             "rate_if_undecided_failed": 0.95}}
    assert ec.bar_verdict(stored)["same_script"] == {"bar": 0.95, "rate": 0.95, "pass": True}
    under = {"replies": 20, "same_script": {"applicable": 20, "rate": 0.9,
                                           "rate_if_undecided_failed": 0.9}}
    assert ec.bar_verdict(under)["same_script"] == {"bar": 0.95, "rate": 0.9, "pass": False}


def test_bar_verdict_reads_a_stored_chat_row_without_replies():
    # Chat rows written before summarise kept "replies" and "rate_if_undecided_failed" (2026-12-20) carry
    # only applicable/passed/rate, and bar_verdict is run on stored summaries. It must read the worst chat
    # from those counts instead of raising KeyError, and a chat under the bar must still fail there.
    stored = {"replies": 10,
              "on_topic": {"applicable": 10, "passed": 8, "rate": 0.8, "rate_if_undecided_failed": 0.8},
              "on_topic_by_chat": {"a": {"applicable": 5, "passed": 4, "rate": 0.8},
                                   "b": {"applicable": 5, "passed": 4, "rate": 0.8}}}
    assert ec.bar_verdict(stored)["on_topic"]["worst_chat"] == {"chat": "a", "rate": 0.8, "pass": True}
    under = {"replies": 10,
             "on_topic": {"applicable": 10, "passed": 8, "rate": 0.8, "rate_if_undecided_failed": 0.8},
             "on_topic_by_chat": {"a": {"applicable": 5, "passed": 4, "rate": 0.8},
                                  "b": {"applicable": 10, "passed": 6, "rate": 0.6}}}
    assert ec.bar_verdict(under)["on_topic"]["worst_chat"] == {"chat": "b", "rate": 0.6, "pass": False}


def test_bar_verdict_reads_a_stored_chat_row_with_no_judged_reply():
    # A stored chat row can have no reply judged at all (every reply undecided), so applicable is 0 and
    # rate is None. Sorting the chats by passed/replies divided 0 by 0 and raised ZeroDivisionError; the
    # chat is the worst one at 0.0 and fails, the same reading the conservative rate gives.
    stored = {"replies": 10,
              "on_topic": {"applicable": 5, "passed": 4, "rate": 0.8, "rate_if_undecided_failed": 0.4},
              "on_topic_by_chat": {"empty": {"applicable": 0, "passed": 0, "rate": None},
                                   "b": {"applicable": 5, "passed": 4, "rate": 0.8}}}
    v = ec.bar_verdict(stored)["on_topic"]
    assert v["worst_chat"] == {"chat": "empty", "rate": 0.0, "pass": False}
    assert v["pass"] is False


def test_bar_verdict_worst_chat_fails_even_without_the_pooled_row():
    # A stored summary can carry the per-chat rows and not the pooled on_topic counts: the worst chat is
    # still read there, and a chat under the bar fails the check instead of `None and False` reading as
    # undecided. A chat that clears leaves the check undecided, since the pool has no verdict.
    under = {"replies": 10,
             "on_topic_by_chat": {"a": {"applicable": 10, "passed": 6,
                                        "rate": 0.6, "rate_if_undecided_failed": 0.6}}}
    v = ec.bar_verdict(under)["on_topic"]
    assert v["rate"] is None
    assert v["worst_chat"] == {"chat": "a", "rate": 0.6, "pass": False}
    assert v["pass"] is False
    assert ec.bar_verdict(under)["passed"] is False
    clears = {"replies": 10,
              "on_topic_by_chat": {"a": {"applicable": 10, "passed": 8,
                                         "rate": 0.8, "rate_if_undecided_failed": 0.8}}}
    v = ec.bar_verdict(clears)["on_topic"]
    assert v["worst_chat"] == {"chat": "a", "rate": 0.8, "pass": True}
    assert v["pass"] is None


def test_bar_verdict_worst_chat_fails_undecided_replies():
    # The per-chat reading must count undecided replies as failures like the pool: a chat with 19 passes
    # and 81 undecided replies is 0.19, so it fails the 70% bar even though its judged replies all pass.
    records = ([{"dialogue": "half", "checks": {"on_topic": True}, "margin": None}] * 19
               + [{"dialogue": "half", "checks": {"on_topic": None}, "margin": None}] * 81
               + [{"dialogue": "full", "checks": {"on_topic": True}, "margin": None}] * 200)
    s = ec.summarise(records)
    assert s["on_topic"]["rate_if_undecided_failed"] == 0.73  # the pool clears 70%
    v = ec.bar_verdict(s)["on_topic"]
    assert v["worst_chat"] == {"chat": "half", "rate": 0.19, "pass": False}
    assert v["pass"] is False
    # A chat whose replies were all undecided is 0 of its replies, not a clean chat: the per-chat rate
    # has no judged reply to show (None) while the conservative one is 0.0.
    s2 = ec.summarise([{"dialogue": "c", "checks": {"on_topic": None}, "margin": None}])
    assert s2["on_topic_by_chat"]["c"] == {"applicable": 0, "passed": 0, "replies": 1, "rate": None,
                                          "rate_if_undecided_failed": 0.0}
    assert ec.bar_verdict(s2)["on_topic"]["worst_chat"] == {"chat": "c", "rate": 0.0, "pass": False}


def test_bar_verdict_fails_a_run_that_lost_its_template_head():
    # The row requires the fifty-turn chat to keep its template head, so a run that lost it cannot pass,
    # even when every rate in BARS clears: the head check had no bar and was ignored by the verdict.
    checks = {"non_empty": True, "not_echo": True, "same_script": True, "on_topic": True,
              "context_sensitive": True}
    lost = [{"dialogue": "s01", "turn": t, "checks": dict(checks, template_head_kept=t > 0), "margin": 0.5}
            for t in range(10)]
    v = ec.bar_verdict(ec.summarise(lost))
    assert v["template_head_kept"] == {"bar": 1.0, "rate": 0.9, "rate_if_undecided_failed": 0.9, "pass": False}
    assert v["passed"] is False
    # A prompt the head cannot be judged on (turn 0, one turn of history) is undecided, not a failure.
    kept = [dict(r, checks=dict(r["checks"], template_head_kept=None if r["turn"] == 0 else True)) for r in lost]
    assert ec.bar_verdict(ec.summarise(kept))["template_head_kept"] == {
        "bar": 1.0, "rate": 1.0, "rate_if_undecided_failed": 0.9, "pass": True}
    # A run with no tokenizer records no head check at all, and then the verdict is undecided on it too.
    bare = [{"dialogue": "s01", "turn": 0, "checks": dict(checks), "margin": None}]
    assert ec.bar_verdict(ec.summarise(bare))["template_head_kept"] == {"bar": 1.0, "rate": None, "pass": None}


def test_the_head_bar_is_read_on_the_exact_count_not_the_rounded_rate():
    # 1999 of 2000 is 0.9995, which prints as 1.0: read on the displayed rate a single lost head would
    # clear the 100% bar. The bar is on the count, so one miss of many still fails.
    checks = {"non_empty": True, "not_echo": True, "same_script": True, "on_topic": True,
              "context_sensitive": True}
    records = [{"dialogue": "s01", "turn": t, "checks": dict(checks, template_head_kept=t > 0), "margin": 0.5}
               for t in range(2000)]
    v = ec.bar_verdict(ec.summarise(records))
    assert v["template_head_kept"]["rate"] == 1.0
    assert v["template_head_kept"]["pass"] is False
    assert v["passed"] is False


def test_an_empty_total_never_clears_a_bar():
    # `_clears` is the bar itself: nothing of nothing reaches even a zero bar, so a caller that loses its
    # own empty guard (the on-topic worst chat has one) still cannot read a pass out of an empty count.
    assert ec._clears(0, 0, 0.0) is False
    assert ec._clears(0, 0, 0.7) is False


def test_shuffled_context_is_deterministic_keeps_last_turn_and_differs():
    msgs = [{"role": "user", "content": c} for c in ["a one", "b two", "c three", "d four", "last"]]
    s1 = ec.shuffled_context(msgs, seed=7)
    s2 = ec.shuffled_context(msgs, seed=7)
    assert s1 == s2
    assert s1[-1]["content"] == "last"
    assert [m["content"] for m in s1] != [m["content"] for m in msgs]


def test_shuffled_context_is_none_when_it_cannot_differ():
    assert ec.shuffled_context([{"role": "user", "content": "x"}] * 2, seed=1) is None
    assert ec.shuffled_context([{"role": "user", "content": "x"}, {"role": "user", "content": "x"},
                                {"role": "user", "content": "x"}], seed=1) is None


def test_shuffled_context_keeps_roles_and_the_system_head_in_place():
    msgs = [{"role": "system", "content": "head"},
            {"role": "user", "content": "a one"}, {"role": "assistant", "content": "b two"},
            {"role": "user", "content": "c three"}, {"role": "user", "content": "last"}]
    for seed in range(8):
        s = ec.shuffled_context(msgs, seed=seed)
        assert [m["role"] for m in s] == [m["role"] for m in msgs]
        assert s[0] == msgs[0] and s[-1] == msgs[-1]
        assert [m["content"] for m in s] != [m["content"] for m in msgs]


def test_shuffled_context_permutes_the_contents_and_changes_nothing_else():
    # A shuffle moves the contents; it must not alter them (a mutant that lowercased or trimmed a
    # moved turn still differed from the original order and kept the roles, so the tests above passed).
    msgs = [{"role": "system", "content": "Head"},
            {"role": "user", "content": "A One"}, {"role": "assistant", "content": "B Two"},
            {"role": "user", "content": "C Three"}, {"role": "user", "content": "Last"}]
    for seed in range(8):
        s = ec.shuffled_context(msgs, seed=seed)
        assert sorted(m["content"] for m in s) == sorted(m["content"] for m in msgs)
        assert s[0] == msgs[0] and s[-1] == msgs[-1]


def test_margin_is_zero_for_a_model_that_only_reads_the_prompt_structure():
    # Content-blind: it rewards a well-formed prompt (system head first, roles alternating, last turn the user's).
    # The shuffled context differs only in content order, so this model must see no difference.
    def structure_only(messages, reply):
        roles = [m["role"] for m in messages]
        pairs = zip(roles, roles[1:], strict=False)
        penalty = sum(1 for a, b in pairs if a == b) + (1 if roles and roles[0] == "assistant" else 0)
        return -float(penalty), 1

    msgs = [{"role": "system", "content": "head"},
            {"role": "user", "content": "a one"}, {"role": "assistant", "content": "b two"},
            {"role": "user", "content": "c three"}, {"role": "user", "content": "last"}]
    for seed in range(8):
        margin, beats = ec.context_margin(structure_only, msgs, "x y", seed=seed)
        assert margin == pytest.approx(0.0)
        assert beats == 0


def test_margin_is_positive_when_the_reply_likes_the_real_context_more():
    # a fake model that only reads the last two turns (recency): it is order-sensitive, as a real LM is
    def loglik(messages, reply):
        ctx_words = set(" ".join(m["content"] for m in messages[-2:]).lower().split())
        words = reply.lower().split()
        lp = sum(-0.5 if w in ctx_words else -3.0 for w in words)
        return lp, len(words)

    msgs = [{"role": "user", "content": "pancakes syrup"}, {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "chain oil"}, {"role": "user", "content": "chain"}]
    margin, beats = ec.context_margin(loglik, msgs, "chain oil later", seed=3)
    assert margin is not None and margin > ec.MARGIN
    assert beats > ec.MARGIN_SHUFFLES / 2


def test_margin_is_zero_for_a_context_blind_model_and_not_applicable_for_short_history():
    def blind(messages, reply):
        return -1.0 * len(reply.split()), len(reply.split())

    msgs = [{"role": "user", "content": c} for c in ["a one", "b two", "c three", "last"]]
    margin, _ = ec.context_margin(blind, msgs, "some reply here", seed=1)
    assert margin == pytest.approx(0.0)
    assert ec.context_margin(blind, msgs[:2], "some reply here", seed=1) is None


def test_margin_averages_the_shuffles_so_one_draw_cannot_decide():
    # The margin is real minus a shuffled baseline, so with one draw its verdict depends on which permutation the
    # seed happened to give. A reader that rewards the turn just before the answered one (a one-turn stand-in) is
    # the adversarial case: across seeds one draw spreads widely, the 20-draw mean much less.
    import statistics

    def one_turn(messages, reply):
        turns = [m["content"] for m in messages if m["role"] != "system"]
        if len(turns) < 2:
            return 0.0, 0
        src = set(turns[-2].lower().split())
        words = reply.lower().split()
        return sum(1.0 if w in src else -1.0 for w in words), len(words)

    msgs = [{"role": "user", "content": c} for c in
            ["bike chain", "ok thanks", "cake sugar flour", "sure", "train station", "yes", "last"]]
    one = [ec.context_margin(one_turn, msgs, "cake sugar flour", seed=s, shuffles=1)[0] for s in range(40)]
    many = [ec.context_margin(one_turn, msgs, "cake sugar flour", seed=s, shuffles=20)[0] for s in range(40)]
    # Measured: stdev 0.67 at one draw, 0.15 at twenty. Half is the loose bound that still fails a single draw.
    assert statistics.stdev(many) < 0.5 * statistics.stdev(one)
    assert abs(statistics.fmean(many) - statistics.fmean(one)) < 0.25 * (max(one) - min(one))


def test_margin_reports_the_rank_beside_the_mean_and_a_run_carries_it():
    # The mean is the lenient aggregation (a few large wins can carry a reply that lost most of its draws), so a
    # reply whose mean passes must still say how many of the 20 shuffles it won. Reply: one word the context has
    # and three it does not, so the mean is negative and the rank is low, never a pass by a lucky draw.
    def loglik(messages, reply):
        ctx = set(" ".join(m["content"] for m in messages).lower().split())
        words = reply.lower().split()
        return sum(2.0 if w in ctx else -2.0 for w in words), len(words)

    msgs = [{"role": "user", "content": c} for c in ["alpha beta", "gamma", "delta", "last"]]
    margin, beats = ec.context_margin(loglik, msgs, "alpha zeta eta theta", seed=0)
    assert margin is not None and margin < ec.MARGIN
    assert beats <= ec.MARGIN_SHUFFLES // 2

    dialogues = [{"name": "d", "turns": ["alpha beta", "gamma", "delta"]}]
    records = ec.run_dialogues(dialogues, lambda chat_id, history: "alpha zeta eta theta", loglik=loglik)
    assert records[0]["margin_beats"] is None and records[0]["margin"] is None
    assert all(r["margin_beats"] is not None for r in records[1:])
    summary = ec.summarise(records)
    expected = sum(r["margin_beats"] for r in records[1:]) / len(records[1:])
    assert summary["mean_margin_beats"] == round(expected, 2)
    assert summary["mean_margin_beats"] < ec.MARGIN_SHUFFLES / 2  # a mean counter must not hide a low rank

    # Every record carries both margin keys, so a summarise change that drops one is caught: with .get a
    # missing margin_beats reads as None and is skipped, and the mean silently covers fewer replies.
    assert all({"margin", "margin_beats"} <= set(r) for r in records)


def test_context_sensitive_needs_the_rank_too_not_only_the_mean():
    # A reader that gets one huge win when a marker turn happens to come first: the mean clears the 0.02-nat
    # bar on every judged turn, but the rank (how many of the 20 shuffles it won) can be under 18. A pass must
    # be both, so turn 3 (mean 32.8, 16 beats) is not context-sensitive even though its mean passes, while
    # turn 1 (20 beats) is.
    def lucky(messages, reply):
        body = [m for m in messages if m["role"] != "system"]
        hit = body and body[0]["content"] == "alpha beta"
        words = reply.split()
        return (40.0 * len(words) if hit else -1.0 * len(words)), len(words)

    turns = ["alpha beta", "one", "two", "three", "four", "five", "six", "seven", "last"]
    records = ec.run_dialogues([{"name": "d", "turns": turns}],
                               lambda chat_id, history: "some reply here", loglik=lucky)
    low, high = records[3], records[1]
    assert low["margin"] >= ec.MARGIN and low["margin_beats"] < ec.RANK_BEATS
    assert low["checks"]["context_sensitive"] is False
    assert high["margin"] >= ec.MARGIN and high["margin_beats"] >= ec.RANK_BEATS
    assert high["checks"]["context_sensitive"] is True


def test_the_rank_cut_is_exactly_18_of_20():
    # The gate test above only says "a rank gates", so RANK_BEATS could move to 19 (or 0) unnoticed.
    # The documented cut is 18 of 20 (docs/recipe.md), and a tie is not a win: 18 wins + 1 tie + 1 loss
    # counts 18, which passes, while 17 wins does not.
    def reader(wins):
        calls = [0]

        def loglik(messages, reply):
            calls[0] += 1
            n = len(reply.split())
            if calls[0] == 1:
                return -1.0 * n, n
            k = calls[0] - 2
            return (-2.0 if k < wins else 0.0 if k == wins else 1.0) * n, n

        return loglik

    messages = [{"role": "system", "content": "head"}] + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}"} for i in range(12)]
    assert ec.RANK_BEATS == 18
    margin, beats = ec.context_margin(reader(18), messages, "x y z", seed=1)
    assert (beats, margin >= ec.MARGIN) == (18, True)  # the tie at draw 19 is not a win
    margin, beats = ec.context_margin(reader(17), messages, "x y z", seed=1)
    assert (beats, margin >= ec.MARGIN) == (17, True)

    # The cut is a 90% share of the draws, not the absolute 18: `context_margin` takes `shuffles`, and an
    # absolute cut fails a perfect 10 of 10 while passing 18 of 40 (worse than a coin flip).
    assert ec.rank_passes(18, 20) and ec.rank_passes(19, 20) and not ec.rank_passes(17, 20)
    assert ec.rank_passes(10, 10) and ec.rank_passes(9, 10) and not ec.rank_passes(8, 10)  # 9 of 10 is exactly 90%
    assert not ec.rank_passes(18, 40) and ec.rank_passes(36, 40)
    margin, beats = ec.context_margin(reader(10), messages, "x y z", seed=1, shuffles=10)


def test_context_sensitive_needs_the_mean_too_not_only_the_rank():
    # The mirror of the rank test above: 19 of 20 draws won, but one huge loss makes the mean negative, so
    # the rank alone would pass it. A pass must be both readings, so this reply is not context-sensitive.
    # Each turn makes 21 calls (the real context, then 20 draws), so the counter resets per turn.
    calls = [0]

    def unlucky(messages, reply):
        calls[0] += 1
        n = len(reply.split())
        if calls[0] == 1:
            return -10.0 * n, n  # turn 0 has one message: no shuffle, only the real context
        k = (calls[0] - 2) % 21  # every later turn: the real context, then 20 draws
        if k == 0:
            return -10.0 * n, n
        return (2000.0 if k == 1 else -20.0) * n, n  # one draw far better, nineteen worse

    turns = ["alpha beta", "one", "two", "three", "four", "five"]
    records = ec.run_dialogues([{"name": "d", "turns": turns}],
                               lambda chat_id, history: "some reply here", loglik=unlucky)
    record = records[-1]
    assert record["margin_beats"] >= ec.RANK_BEATS
    assert record["margin"] < ec.MARGIN
    assert record["checks"]["context_sensitive"] is False


def test_the_margin_bar_is_exactly_the_rows_twenty_milli_nats_per_token():
    # The row's bar is 0.02 nats per token, and every other margin test compares against ec.MARGIN, so a raised
    # constant (0.03) passed the whole suite. A reply whose mean advantage is 0.025 clears it and one at 0.01
    # does not, which pins the bar between the two.
    msgs = [{"role": "system", "content": "h"}] + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"t{i}"} for i in range(8)]

    def reader_with(fake_per_token):
        calls = [0]

        def reader(messages, reply):
            calls[0] += 1
            n = len(reply.split())
            return (1.0 if calls[0] == 1 else fake_per_token) * n, n
        return reader

    clears, _ = ec.context_margin(reader_with(0.975), msgs, "x y", seed=1)
    misses, _ = ec.context_margin(reader_with(0.99), msgs, "x y", seed=1)
    assert clears >= ec.MARGIN
    assert misses < ec.MARGIN


def test_the_margin_bar_is_inclusive_at_exactly_the_bar():
    # The bar is a floor: a reply whose mean advantage is exactly 0.02 nats per token is context-sensitive,
    # and no test reached the line (every margin test reads a value away from it), so `>` in the gate passed
    # the suite. The deltas are dyadic fractions, so the sequential sum is exactly 0.4 and the mean exactly
    # 0.02 (float equality, not a tolerance); 18 draws are won and 2 lost, so the rank passes too.
    deltas = [0.0078125, -0.2609375, 0.015625, 0.015625, 0.015625, 0.125, 0.0078125, 0.03125,
              0.03125, 0.0625, 0.0078125, 0.0625, 0.0625, 0.03125, 0.125, -0.2609375, 0.03125,
              0.03125, 0.25, 0.0078125]
    # Each turn's prompt has a different length, so the reader tells the turns apart by it and gives the
    # real context no advantage and the k-th shuffle -deltas[k-1].
    seen = Counter()

    def at_the_bar(messages, reply):
        k = seen[len(messages)]
        seen[len(messages)] += 1
        n = len(reply.split())
        return (0.0 if k == 0 else -deltas[k - 1]) * n, n

    turns = [f"t{i}" for i in range(10)]
    records = ec.run_dialogues([{"name": "d", "turns": turns}], lambda chat_id, history: "x y z",
                               loglik=at_the_bar)
    last = records[-1]
    assert last["margin"] == ec.MARGIN and last["margin_beats"] == 18
    assert last["checks"]["context_sensitive"] is True


def test_zero_shuffles_is_not_a_pass_and_has_no_margin():
    # With no draws there is no mean to take (it raised ZeroDivisionError) and no draw to win, so a
    # gate read 0 of 0 as a pass (0 >= 0). Neither reading may call that context-sensitive.
    assert not ec.rank_passes(0, 0)
    messages = [{"role": "system", "content": "head"}] + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}"} for i in range(12)]
    assert ec.context_margin(lambda m, r: (-1.0 * len(m), len(m)), messages, "x y z", seed=1, shuffles=0) is None


def test_run_dialogues_uses_bot_memory_and_scores_every_turn():
    seen = []

    def reply(chat_id, messages):
        seen.append((chat_id, [m["role"] for m in messages]))
        return "Seven works for me."

    dialogues = [{"name": "t", "turns": ["Can you make it at seven?", "What about eight?", "Or nine?"]}]
    records = ec.run_dialogues(dialogues, reply, loglik=None, memory_window=50)
    assert len(records) == 3
    assert all(r["checks"]["non_empty"] for r in records)
    # the history grows as the bot keeps it: user, then assistant, turn by turn
    assert seen[0][1] == ["user"]
    assert seen[1][1] == ["user", "assistant", "user"]
    assert seen[2][1] == ["user", "assistant", "user", "assistant", "user"]
    assert [r["script"] for r in records] == ["latin", "latin", "latin"]


def test_run_dialogues_keeps_only_the_memory_window_of_turns():
    lens = []

    def reply(chat_id, messages):
        lens.append(len(messages))
        return "ok then"

    dialogues = [{"name": "long", "turns": [f"message number {i} about bikes" for i in range(40)]}]
    ec.run_dialogues(dialogues, reply, memory_window=6)
    assert max(lens) == 6  # the verbatim window only: no summarizer, so evicted turns are dropped


def test_run_dialogues_with_a_summarizer_sends_the_wall_as_a_system_turn():
    seen = []
    calls = []

    def reply(chat_id, messages):
        seen.append(messages)
        return "ok then"

    def summarize(chat_id, prior, batch):
        calls.append((prior, len(batch)))
        return f"wall {len(calls)}"

    dialogues = [{"name": "long", "turns": [f"message number {i} about bikes" for i in range(30)]}]
    ec.run_dialogues(dialogues, reply, memory_window=6, summarize=summarize)
    # 58 messages in, window 6: 52 evicted, every 10 of them folded, the 2 left over wait for the next fold
    assert len(calls) == 5
    assert calls[0][0] == "" and calls[1][0] == "wall 1"
    walls = [m for m in seen if m and m[0]["role"] == "system"]
    # The bot's wall is a system turn before the verbatim window (bot.ChatContext.messages), and the last
    # prompt still keeps the newest user turn last.
    assert walls and walls[-1][0]["content"].endswith("wall 5")
    assert seen[-1][-1]["content"] == "message number 29 about bikes"
    # The prompt is the wall, the pending turns (evicted but not yet folded, under 10) and the window.
    assert len(seen[-1]) <= 1 + 9 + 6



def test_run_dialogues_adds_context_sensitivity_when_loglik_given():
    def reply(chat_id, messages):
        return "chain oil later"

    def loglik(messages, reply_text):
        ctx = " ".join(m["content"] for m in messages).lower()
        words = reply_text.lower().split()
        return sum(-0.5 if w in ctx else -3.0 for w in words), len(words)

    dialogues = [{"name": "d", "turns": ["oil for the chain", "and the chain itself", "the chain again"]}]
    records = ec.run_dialogues(dialogues, reply, loglik=loglik)
    assert all(r["checks"]["context_sensitive"] is not None for r in records[1:])


def test_run_dialogues_flags_a_reply_cut_by_the_time_wall():
    from finest_tunes.bot import Reply

    answers = iter([Reply("half a sen", "time"), Reply("a full answer", "stop"), "plain text"])

    def reply(chat_id, messages):
        return next(answers)

    dialogues = [{"name": "t", "turns": ["one question here", "two questions here", "three questions here"]}]
    records = ec.run_dialogues(dialogues, reply, loglik=None)
    assert [r["cut_by_time"] for r in records] == [True, False, False]
    assert ec.summarise(records)["cut_by_time"] == 1


def test_summarise_reports_counts_and_rates_without_text():
    records = [
        {"checks": {"non_empty": True, "not_echo": False, "same_script": None}, "margin": 0.1},
        {"checks": {"non_empty": True, "not_echo": True, "same_script": True}, "margin": -0.02},
    ]
    s = ec.summarise(records)
    assert s["replies"] == 2
    assert s["non_empty"] == {"applicable": 2, "passed": 2, "rate": 1.0, "rate_if_undecided_failed": 1.0}
    assert s["not_echo"] == {"applicable": 2, "passed": 1, "rate": 0.5, "rate_if_undecided_failed": 0.5}
    assert s["same_script"] == {"applicable": 1, "passed": 1, "rate": 1.0, "rate_if_undecided_failed": 0.5}
    assert s["mean_margin_nats_per_token"] == 0.04
    assert s["on_topic_by_script"] == {}
    assert "Seven" not in json.dumps(s)


def test_summarise_splits_on_topic_by_the_script_answered():
    # The floor is harder on Russian (English stopwords, exact tokens), so a pooled rate must not hide it:
    # two Latin replies pass, one Russian and one undecided reply are counted apart.
    records = [
        {"script": "latin", "checks": {"on_topic": True}, "margin": None},
        {"script": "latin", "checks": {"on_topic": True}, "margin": None},
        {"script": "cyrillic", "checks": {"on_topic": False}, "margin": None},
        {"script": "cyrillic", "checks": {"on_topic": None}, "margin": None},
        {"script": None, "checks": {"on_topic": True}, "margin": None},
    ]
    s = ec.summarise(records)
    assert s["on_topic"] == {"applicable": 4, "passed": 3, "rate": 0.75, "rate_if_undecided_failed": 0.6}
    assert s["on_topic_by_script"] == {
        "cyrillic": {"applicable": 1, "passed": 0, "rate": 0.0},
        "latin": {"applicable": 2, "passed": 2, "rate": 1.0},
        "none": {"applicable": 1, "passed": 1, "rate": 1.0},
    }


def test_load_dialogues_accepts_the_shape_and_rejects_others(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps([{"name": "x", "turns": ["hi there", "again"]}]), encoding="utf-8")
    assert ec.load_dialogues(good)[0]["name"] == "x"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"name": "x"}), encoding="utf-8")
    with pytest.raises(ValueError):
        ec.load_dialogues(bad)
    bad.write_text(json.dumps([{"name": "x", "turns": [1, 2]}]), encoding="utf-8")
    with pytest.raises(ValueError):
        ec.load_dialogues(bad)


def test_load_dialogues_rejects_a_non_list_and_a_dialogue_without_a_string_name(tmp_path):
    # Sweep 4's open gap: `isinstance(data, list)` and the name check were each unpinned. Wrapping a
    # non-list (`[data]`) and accepting a non-string name both survived the suite, so a private file
    # holding one dialogue object rather than a list would load as a one-chat file silently.
    path = tmp_path / "d.json"
    for value in ({"name": "x", "turns": []}, "x", 5, None):
        path.write_text(json.dumps(value), encoding="utf-8")
        with pytest.raises(ValueError):
            ec.load_dialogues(path)
    path.write_text(json.dumps([{"name": 1, "turns": []}]), encoding="utf-8")
    with pytest.raises(ValueError):
        ec.load_dialogues(path)
    # A string `turns` is iterable, so without the list check it loads as a dialogue of characters.
    path.write_text(json.dumps([{"name": "x", "turns": "hi"}]), encoding="utf-8")
    with pytest.raises(ValueError):
        ec.load_dialogues(path)


def test_long_chat_is_fifty_turns_of_about_sixty_words_and_keeps_its_last_turn():
    turns = ec.LONG_SCRIPT["turns"]
    assert len(turns) == 50
    assert all(55 <= len(t.split()) <= 65 for t in turns)
    seen = []

    def reply(chat_id, messages):
        seen.append((len(messages), messages[-1]["content"], messages[-1]["role"]))
        return "the valve and the pump are fine"

    ec.run_dialogues([ec.LONG_SCRIPT], reply, memory_window=50)
    assert len(seen) == 50
    assert seen[-1][0] == 50  # the bot's full window: nothing older than fifty messages is sent
    assert seen[-1][1] == turns[-1] and seen[-1][2] == "user"  # the newest user turn is the last one in the prompt


def test_main_plays_thirteen_chats_and_prints_counts_only(tmp_path, capsys):
    seen_max = []

    def reply(chat_id, messages):
        seen_max.append(len(messages))
        return "the valve and the pump are fine"

    out = tmp_path / "summary.json"
    assert ec.main(["--memory-window", "8", "--no-loglik", "--out", str(out)], reply_fn=reply) == 0
    printed = capsys.readouterr().out
    summary = json.loads(printed)
    assert summary == json.loads(out.read_text(encoding="utf-8"))
    assert summary["chats"] == 13 and summary["memory_window"] == 8
    assert summary["replies"] == sum(len(s["turns"]) for s in ec.SCRIPTS) + 50
    assert max(seen_max) == 8  # the window-8 run keeps eight verbatim messages, the bot's ChatContext(8)
    assert "valve" not in printed and "Message 0" not in printed  # no reply or message text in the output


def test_main_forwards_min_content_words_to_the_run(capsys):
    # A two-content-word reply is judged at --min-content-words 1 and left undecided at the default 3, so the
    # on-topic count shows whether main passed the option to run_dialogues (the summary field alone does not:
    # it is read from args either way).
    def reply(chat_id, messages):
        return "valve pump"

    assert ec.main(["--no-loglik", "--min-content-words", "1"], reply_fn=reply) == 0
    judged = json.loads(capsys.readouterr().out)["on_topic"]["applicable"]
    assert ec.main(["--no-loglik"], reply_fn=reply) == 0
    undecided = json.loads(capsys.readouterr().out)["on_topic"]["applicable"]
    assert judged == sum(len(s["turns"]) for s in ec.SCRIPTS) + 50
    assert undecided == 0


def test_main_refuses_summarize_wall_without_a_loaded_model(capsys):
    # The wall is written by the model, so the flag cannot work on an injected reply_fn alone (or the
    # llama.cpp path); it must say so instead of running with a silently unwalled context.
    with pytest.raises(SystemExit) as exc:
        ec.main(["--no-loglik", "--summarize-wall"], reply_fn=lambda chat_id, messages: "ok")
    assert exc.value.code == 2
    assert "--summarize-wall needs the loaded model" in capsys.readouterr().err

def test_main_does_not_print_the_name_of_a_private_dialogue(tmp_path, capsys):
    # --dialogues takes held-out owner chats from $FT_HOME; their "name" can be a real chat title or
    # person, and the output is counts only, so it is labelled by position, never by that name.
    private = tmp_path / "private.json"
    private.write_text(json.dumps([{"name": "Zubareva_Family_Chat", "turns": ["hello there friend"]}]),
                       encoding="utf-8")
    assert ec.main(["--memory-window", "8", "--no-loglik", "--dialogues", str(private)],
                   reply_fn=lambda chat_id, messages: "ok " + "word " * 10) == 0
    printed = capsys.readouterr().out
    summary = json.loads(printed)
    assert summary["chats"] == 14
    assert "Zubareva_Family_Chat" not in printed
    assert "private-1" in summary["on_topic_by_chat"]


def test_main_window_fifty_keeps_the_long_chat_whole_and_uses_loglik(capsys):
    seen_max = []

    def reply(chat_id, messages):
        seen_max.append(len(messages))
        return "the valve and the pump are fine"

    def loglik(messages, text):
        return (-1.0 * len(text.split()), len(text.split()))

    assert ec.main(["--memory-window", "50"], reply_fn=reply, loglik=loglik) == 0
    summary = json.loads(capsys.readouterr().out)
    assert max(seen_max) == 50
    assert summary["context_sensitive"]["applicable"] >= 0
    assert "mean_margin_nats_per_token" in summary


def test_main_needs_a_model_or_injected_functions():
    with pytest.raises(SystemExit):
        ec.main(["--no-loglik"])


def test_llama_url_needs_the_tokenizer_directory_and_skips_loglik(capsys):
    # --llama-url without --base is a usage error (the tokenizer comes from --base); no model is loaded here.
    import pytest

    from tools import eval_conversation as ec

    with pytest.raises(SystemExit):
        ec.main(["--llama-url", "http://127.0.0.1:1"])
    assert "--base" in capsys.readouterr().err


def test_the_llama_url_path_skips_an_injected_loglik(monkeypatch, tmp_path):
    # --llama-url comes from a llama.cpp server, which returns no per-token likelihood of the real context,
    # so the run must not spend a context_margin per reply on an injected loglik: main forces no-loglik.
    # transformers is not installed on the CPU host, so its AutoTokenizer import is filled in here.
    import sys
    import types

    from tools import eval_conversation as ec

    class Tok:
        def apply_chat_template(self, turns, tokenize=False, add_generation_prompt=True, enable_thinking=False):  # noqa: ARG002
            return "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in turns) + "<assistant>"

        def encode(self, text, add_special_tokens=False):  # noqa: ARG002
            return list(text)

        def decode(self, ids):
            return "".join(ids)

    monkeypatch.setitem(sys.modules, "transformers",
                        types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(
                            from_pretrained=lambda *a, **k: Tok())))
    calls = []

    def loglik(messages, text):  # noqa: ARG001
        calls.append(text)
        return (-1.0, 1)

    assert ec.main(["--llama-url", "http://127.0.0.1:1", "--base", str(tmp_path)],
                   reply_fn=lambda chat_id, messages: "ok " + "word " * 10, loglik=loglik) == 0
    assert calls == []


def test_llama_reply_sends_the_eval_seed_and_the_bot_sends_none(monkeypatch):
    import finest_tunes.bot as bot

    sent = []

    class _Body:
        def __init__(self, data):
            self._lines = [data]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def __iter__(self):
            return iter(self._lines)

    class _Tok:
        def apply_chat_template(self, messages, **kwargs):
            return "prompt"

        def encode(self, text, **kwargs):
            return [1, 2, 3]

    def fake_urlopen(req, *a, **k):
        sent.append(json.loads(req.data.decode("utf-8")))
        return _Body(b'data: {"content": "ok", "stop": true, "tokens_predicted": 1}\n')

    monkeypatch.setattr(bot.urllib.request, "urlopen", fake_urlopen)
    msgs = [{"role": "user", "content": "hi"}]
    bot.make_llama_reply(_Tok(), "http://x", seed=0)(1, msgs)
    bot.make_llama_reply(_Tok(), "http://x")(1, msgs)
    assert sent[0]["seed"] == 0
    assert "seed" not in sent[1]


def test_seeded_reply_sets_torch_seed_per_turn(monkeypatch):
    # A fake torch module: the wrapper must seed from (chat, context length) and pass the reply through unchanged.
    import sys
    import types

    seeds = []
    fake = types.ModuleType("torch")
    fake.manual_seed = seeds.append
    monkeypatch.setitem(sys.modules, "torch", fake)

    reply = ec.seeded_reply(lambda chat_id, history: f"r{chat_id}-{len(history)}", seed=0)
    assert reply(2, [{"role": "user", "content": "x"}] * 3) == "r2-3"
    assert reply(2, [{"role": "user", "content": "x"}] * 3) == "r2-3"
    assert seeds[0] == seeds[1] == 2 * 1000 + 3
    assert reply(0, [{"role": "user", "content": "x"}]) == "r0-1"
    assert seeds[2] == 1


def test_fifty_turn_chat_keeps_its_last_turn_and_template_head():
    # The row's own wording: the full bot window must keep its last turn and template head, and a real run must
    # report it (the head check is wired into run_dialogues, not only called from a test). A fake tokenizer
    # renders like the model's template (a default system head, then the turns), one token per character.
    class Tok:
        def apply_chat_template(self, turns, tokenize=False, add_generation_prompt=True, enable_thinking=False):  # noqa: ARG002
            head = (turns[0]["content"] if turns and turns[0]["role"] == "system" else "you are a helpful assistant.")
            # Each turn is delimited, so a turn's text is found only where the whole turn survived (a content
            # that is a prefix of another, like "hello" of "hello there", cannot match at the wrong turn).
            body = "".join(f"<{m['role']}>{m['content']}</{m['role']}>\n" for m in turns)
            return f"<system>{head}</system>\n" + body + "<assistant>"

        def encode(self, text, add_special_tokens=False):  # noqa: ARG002
            return list(text)

        def decode(self, ids):
            return "".join(ids)

    seen = []

    def reply(chat_id, messages):
        seen.append((len(messages), messages[-1]["content"]))
        return "the valve and the pump are fine"

    records = ec.run_dialogues([ec.LONG_SCRIPT], reply, memory_window=50, tokenizer=Tok())
    assert len(seen) == 50
    assert seen[-1][0] == 50  # the bot's full window: nothing older than fifty messages is sent
    assert seen[-1][1] == ec.LONG_SCRIPT["turns"][-1]  # the newest user turn is still the one answered
    # turn 0 has one turn of history only: with no second turn to locate, the head check is undecided (None)
    assert records[0]["checks"]["template_head_kept"] is None
    assert all(r["checks"]["template_head_kept"] is True for r in records[1:])  # head kept through the window
    # one turn longer than the room is cut at its start: the run reports it instead of claiming a head
    oversized = [{"name": "big", "turns": ["word " * 9000]}]
    assert ec.run_dialogues(oversized, reply, tokenizer=Tok())[0]["checks"]["template_head_kept"] is not True
    # without a tokenizer there is no prompt to judge, so the check is left out rather than assumed
    assert "template_head_kept" not in ec.run_dialogues([ec.SCRIPTS[0]], reply)[0]["checks"]



def test_the_head_check_reserves_the_reply_cap():
    # The bot renders its prompt within MAX_POSITIONS - MAX_NEW_TOKENS (the reply needs the rest), so the head
    # check must judge that prompt, not one rendered with the whole window: a chat that fits the full window
    # but not the reply's room is cut, and the check must say False, not True.
    class Tok:
        def apply_chat_template(self, turns, tokenize=False, add_generation_prompt=True, enable_thinking=False):  # noqa: ARG002
            head = (turns[0]["content"] if turns and turns[0]["role"] == "system" else "head")
            return head + "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in turns)

        def encode(self, text, add_special_tokens=False):  # noqa: ARG002
            return list(text)

        def decode(self, ids):
            return "".join(ids)

    from finest_tunes.bot import MAX_NEW_TOKENS, MAX_POSITIONS

    messages = [{"role": "user", "content": "first " * 2},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "x" * (MAX_POSITIONS - MAX_NEW_TOKENS + 20)}]
    assert ec.prompt_head_kept(Tok(), messages, MAX_POSITIONS) is True
    records = ec.run_dialogues([{"name": "d", "turns": [m["content"] for m in messages if m["role"] == "user"]}],
                               lambda chat_id, history: "y" * (MAX_NEW_TOKENS + 8), tokenizer=Tok())
    assert records[-1]["checks"]["template_head_kept"] is not True


def test_template_head_check_rejects_a_cut_prompt_that_quotes_the_head_later():
    # A cut prompt still contains the head's words when a turn quotes them; only the head's position tells.
    default_head = "you are a helpful assistant."
    messages = [{"role": "user", "content": "Is it true that you are a helpful assistant?"},
                {"role": "assistant", "content": "mostly"},
                {"role": "user", "content": "x" * 400}]
    cut = "user:Is it true that you are a helpful assistant?\nassistant:mostly\nuser:" + "x" * 400
    assert ec.template_head_kept(messages, cut, default_head) is False
    kept = "system:" + default_head + "\n" + cut
    assert ec.template_head_kept(messages, kept, default_head) is True
    # a chat with its own system turn is judged on that head, not the template default
    with_wall = [{"role": "system", "content": "wall text"}] + messages
    assert ec.template_head_kept(with_wall, kept, default_head) is False
    assert ec.template_head_kept(with_wall, "system:wall text\n" + cut, default_head) is True


def test_template_head_check_is_undecided_when_the_only_turn_was_cut():
    # One turn longer than the room: prompt_ids keeps its end, so the turn's start (and the head) is gone.
    # The turn quotes the head near its end, where it survives: a found head is not proof when no turn is whole.
    default_head = "you are a helpful assistant."
    messages = [{"role": "user", "content": "word " * 900 + "you are a helpful assistant."}]
    cut = "word " * 900 + "you are a helpful assistant."
    assert ec.template_head_kept(messages, cut, default_head) is None
    # a whole turn still found after the head keeps the decisive True/False
    whole = [{"role": "user", "content": "short question"}, {"role": "user", "content": "x" * 400}]
    assert ec.template_head_kept(whole, "system:" + default_head + "\nuser:short question\nuser:" + "x" * 400,
                                 default_head) is True
    assert ec.template_head_kept(whole, "user:short question\nuser:" + "x" * 400, default_head) is False


def test_template_head_check_skips_an_empty_turn_and_a_blank_wall():
    # A turn with no content can never be found in the rendered prompt, so counting it as the first turn
    # (find("") is 0) would call a kept prompt cut. And a system wall of whitespace only has no head to
    # lose: it is kept whatever the rendering, instead of being searched for as if it were text.
    default_head = "you are a helpful assistant."
    messages = [{"role": "user", "content": "short question"}, {"role": "assistant", "content": ""},
                {"role": "user", "content": "another"}]
    rendered = "system:" + default_head + "\nuser:short question\nassistant:\nuser:another"
    assert ec.template_head_kept(messages, rendered, default_head) is True
    # A system wall of whitespace only strips to no head, so there is nothing to compare: undecided, not
    # a pass that a non-blank wall would not get.
    blank_wall = [{"role": "system", "content": "  \n "}, {"role": "user", "content": "hello"}]
    assert ec.template_head_kept(blank_wall, "system:\nuser:hello", default_head) is None


def test_head_check_survives_a_tokenizer_that_does_not_round_trip():
    # The base's slow LlamaTokenizer decodes `<|im_start|>system` as `<|im_start|> system`, so decoding then
    # re-encoding changes the ids: a text comparison would call every prompt cut. Ids and positions must not.
    class LossyTok:
        def apply_chat_template(self, turns, tokenize=False, add_generation_prompt=True, enable_thinking=False):  # noqa: ARG002
            body = "".join(f"<{m['role']}>{m['content']}</{m['role']}>\n" for m in turns)
            return "<system>you are a helpful assistant.</system>\n" + body + "<assistant>"

        def encode(self, text, add_special_tokens=False):  # noqa: ARG002
            return list(text)

        def decode(self, ids):
            return "".join(ids).replace("<system>", "<system> ")  # a space the encoder would keep as a token

    messages = [{"role": "user", "content": "hello there"}, {"role": "assistant", "content": "hi"},
                {"role": "user", "content": "how are you"}]
    assert ec.prompt_head_kept(LossyTok(), messages, 1000) is True
    cut = [{"role": "user", "content": "x" * 400}, {"role": "user", "content": "short"}]
    assert ec.prompt_head_kept(LossyTok(), cut, 30) is False


def test_shuffled_context_keeps_a_system_turn_at_its_own_index():
    # The bot's prompt puts the summary wall as a system turn before the verbatim turns
    # (bot.ChatContext.messages). Pulling every system turn into the head would move it and change
    # the role sequence, so the margin would partly reward a well-formed prompt again.
    msgs = [{"role": "system", "content": "head"},
            {"role": "user", "content": "a one"}, {"role": "assistant", "content": "b two"},
            {"role": "system", "content": "Earlier summary: bikes"},
            {"role": "user", "content": "c three"}, {"role": "assistant", "content": "last"}]
    for seed in range(8):
        s = ec.shuffled_context(msgs, seed=seed)
        assert [m["role"] for m in s] == [m["role"] for m in msgs]
        assert s[0] == msgs[0] and s[3] == msgs[3] and s[-1] == msgs[-1]
        assert [m["content"] for m in s] != [m["content"] for m in msgs]


def test_template_head_must_come_before_the_first_whole_turn():
    # The head found anywhere is not enough (a turn may quote it), and the first turn found sets the bound:
    # here the head is only quoted after a whole turn, so the prompt's start is cut and the reply would be
    # judged on a prompt the bot never sends. A mutation that returns True whenever the head is found passes
    # every other head test (its cases have the head at -1 or before the first turn), not this one.
    default_head = "you are a helpful assistant."
    messages = [{"role": "user", "content": "hello there"}, {"role": "assistant", "content": "hi"},
                {"role": "user", "content": "how are you"}]
    quoted_later = "user:hello there\nassistant:hi\nuser:how are you\nyou are a helpful assistant."
    assert ec.template_head_kept(messages, quoted_later, default_head) is False
    assert ec.template_head_kept(messages, "system:" + default_head + "\n" + quoted_later,
                                default_head) is True


def test_zero_reply_tokens_is_not_applicable_not_a_crash():
    # real_n is 0 when there is nothing to score (an empty reply), so the margin is None: a dropped guard
    # divides by zero. Checked at both guards: the real context and a shuffled one that scores nothing.
    msgs = [{"role": "user", "content": "a one"}, {"role": "assistant", "content": "b two"},
            {"role": "user", "content": "last"}]
    assert ec.context_margin(lambda m, r: (0.0, 0), msgs, "", seed=1) is None

    calls = [0]

    def no_fake_tokens(messages, reply):
        calls[0] += 1
        n = len(reply.split())
        return (-1.0 * n, n) if calls[0] == 1 else (0.0, 0)  # the real context scores, every shuffle does not

    assert ec.context_margin(no_fake_tokens, msgs, "some reply", seed=1) is None


def test_the_margin_is_the_mean_of_the_draws_not_the_best_one():
    # Deltas +0.1, -1.0, +0.1 repeated: the mean is -0.7 (no pass), the maximum is +0.1 (a pass). A mutation
    # that takes max(deltas) keeps the rank and every other margin test, but turns this reply into a pass.
    vals = [0.1, -1.0, 0.1]

    def reader(messages, reply):
        reader.calls += 1
        n = len(reply.split())
        return (-1.0 if reader.calls == 1 else vals[(reader.calls - 2) % len(vals)]) * n, n

    reader.calls = 0
    msgs = [{"role": "system", "content": "h"}] + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"t{i}"} for i in range(8)]
    margin, _ = ec.context_margin(reader, msgs, "x y", seed=1)
    assert margin == pytest.approx(-0.715)
    assert margin < ec.MARGIN


def test_both_sides_of_the_margin_are_per_token():
    # real and each shuffled likelihood are divided by their own token count. A fake side divided by the
    # real count (or not at all) reads the same when both counts are equal, so this reply scores two
    # tokens on the real side and one on every shuffled side: the real mean is -1.0, a fake of -2.0 over
    # one token is -2.0 (delta +1.0), and read over the real two it would be -1.0 (delta 0.0, no beats).
    msgs = [{"role": "user", "content": c} for c in ["a one", "b two", "c three", "last"]]

    calls = []

    def uneven(messages, reply):
        calls.append(messages)
        return (-2.0, 2) if len(calls) == 1 else (-2.0, 1)

    margin, beats = ec.context_margin(uneven, msgs, "x y", seed=1)
    assert margin == pytest.approx(1.0)
    assert beats == ec.MARGIN_SHUFFLES


def test_the_margin_seed_changes_with_the_chat_not_only_the_turn():
    # Seeded from the turn alone, turn 0 of every chat averages the same permutations, so two chats are
    # measured against the same baseline. The existing seed test holds one chat and varies the turn.
    seeds = []
    real = ec.shuffled_context

    def recording(messages, seed):
        seeds.append(seed)
        return real(messages, seed)

    ec.shuffled_context = recording
    try:
        ec.run_dialogues([{"name": "d", "turns": ["one two", "three four"]},
                          {"name": "e", "turns": ["five six", "seven eight"]}],
                         lambda chat_id, history: "a reply here",
                         loglik=lambda messages, reply: (-1.0 * len(reply.split()), len(reply.split())))
    finally:
        ec.shuffled_context = real
    # Turn 0 has one message, so it records one seed and no draw; each chat is 21 entries and turn 1's
    # first draw is at index 1 of its chat.
    assert len(seeds) == 2 * (ec.MARGIN_SHUFFLES + 1)
    assert seeds[1] != seeds[ec.MARGIN_SHUFFLES + 2]  # both are turn 1, same seed if the chat is left out


def test_the_head_must_start_before_the_first_whole_turn_not_at_it():
    # A turn whose text starts with the head's words has the head at the turn's own start: the head is inside
    # that turn, not before it. Only the strict bound rejects it; `at <= first_turn` passes this prompt.
    default_head = "you are a helpful assistant."
    messages = [{"role": "user", "content": "hello there"},
                {"role": "user", "content": "you are a helpful assistant. really"}]
    rendered = "hello there\nyou are a helpful assistant. really"
    assert ec.template_head_kept(messages, rendered, default_head) is False


def test_the_head_is_the_first_system_turn_not_a_later_wall():
    # The bot can put a summary wall as a system turn after the first turns. It is not the head: when the
    # template head was cut but the wall survived before the first turn, the prompt still lost its head.
    messages = [{"role": "user", "content": "hello there"},
                {"role": "system", "content": "Earlier summary: bikes"},
                {"role": "assistant", "content": "hi"}]
    rendered = "system:Earlier summary: bikes\nuser:hello there\nassistant:hi"
    assert ec.template_head_kept(messages, rendered, "you are a helpful assistant.") is False


def test_no_head_to_compare_is_undecided():
    # A blank system turn (and no template default) leaves nothing to look for: undecided, not kept.
    messages = [{"role": "system", "content": "   "}, {"role": "user", "content": "hello"}]
    assert ec.template_head_kept(messages, "user:hello", "") is None


def test_dominant_script_counts_letters_only():
    # Digits and punctuation carry no script: a reply of them is not a script mismatch, and a digit's
    # Unicode name ("DIGIT SEVEN") must not become a script family of its own.
    assert ec.dominant_script("123") is None
    assert ec.dominant_script("Да, 7.") == "cyrillic"


def test_reply_with_no_chat_yet_is_not_judged_on_topic():
    # The first reply always has the incoming message as its chat; a caller that passes none gets undecided,
    # never a 0-share failure (which would count as a judged miss). Three content words, none a stopword.
    assert ec.check_reply("zucchini bread tomorrow", "hi there", [])["on_topic"] is None


def test_three_letter_words_are_not_content_words():
    # CONTENT_MIN_LEN is 4: a reply of only short words is left out of the on-topic denominator instead of
    # being judged against a chat that shares all of them.
    assert ec.check_reply("cat hat mat", "anything?", ["cat hat mat on the floor"])["on_topic"] is None


def test_the_margin_seed_changes_with_the_turn():
    # The draws are seeded from the chat and the turn: with the turn left out every turn of a chat averages
    # the same permutations, so a topic change inside a chat is not measured.
    seeds = []
    real = ec.shuffled_context

    def recording(messages, seed):
        seeds.append(seed)
        return real(messages, seed)

    ec.shuffled_context = recording
    try:
        ec.run_dialogues([{"name": "d", "turns": ["one two", "three four", "five six"]}],
                         lambda chat_id, history: "a reply here",
                         loglik=lambda messages, reply: (-1.0 * len(reply.split()), len(reply.split())))
    finally:
        ec.shuffled_context = real
    assert len(seeds) >= 2 * ec.MARGIN_SHUFFLES
    assert seeds[:ec.MARGIN_SHUFFLES] != seeds[ec.MARGIN_SHUFFLES:2 * ec.MARGIN_SHUFFLES]


def test_on_topic_reads_the_whole_window_not_the_last_turns():
    # `recent` is the chat the bot still has, oldest first; a reply about an earlier turn is on topic.
    # Only the first turn shares words with the last reply, so a window cut to the last two turns reads it
    # as off topic (the earlier replies carry no topic words either).
    turns = ["zucchini harvest festival", "ok then", "what now?"]

    def reply(chat_id, history):
        return "zucchini harvest is late" if len(history) == 5 else "nothing here at all"

    records = ec.run_dialogues([{"name": "d", "turns": turns}], reply)
    assert records[2]["checks"]["on_topic"] is True


def test_mean_margin_skips_a_reply_with_no_margin():
    # An undecided margin (no reply tokens, no shuffle) is not a zero: averaging it in would pull the mean.
    s = ec.summarise([{"checks": {}, "margin": 0.5, "margin_beats": 10},
                      {"checks": {}, "margin": None, "margin_beats": None}])
    assert s["mean_margin_nats_per_token"] == 0.5
    assert s["mean_margin_beats"] == 10.0


def test_reuse_share_is_none_for_a_one_word_chat_with_a_one_word_reply():
    # The chat's bigram set takes its range bound from the chat's own length, not the reply's: a one-word
    # chat has no bigram, so a two-word reply matching that word has one bigram which cannot be in the
    # empty set (0.0). A bound read from the reply's length would index past the chat and pair the word
    # with nothing.
    assert ec.reuse_share("bike", ["bike"]) is None  # a one-word reply has no bigram of its own
    assert ec.reuse_share("bike red", ["bike"]) == 0.0
    assert ec.reuse_share("bike red", ["a bike red"]) == 1.0


def test_a_shuffle_matching_the_original_order_is_redrawn(monkeypatch):
    # The first draw can come back in the original order; it is not a shuffle, so it is redrawn instead of
    # returned (which would make the margin compare the real context with itself, delta 0).
    orders = iter([["x", "y", "z"], ["y", "z", "x"]])

    class FirstDraw:
        def __init__(self, seed):  # noqa: ARG002
            pass

        def shuffle(self, items):
            items[:] = next(orders)

    monkeypatch.setattr(ec.random, "Random", FirstDraw)
    msgs = [{"role": "user", "content": c} for c in ["x", "y", "z", "last"]]
    assert [m["content"] for m in ec.shuffled_context(msgs, seed=0)] == ["y", "z", "x", "last"]


def test_the_shuffle_retries_are_bounded(monkeypatch):
    # A draw that never leaves the original order cannot loop forever: exactly 20 attempts, then None
    # (context_margin reads that as no margin). The count is asserted: an unbounded loop merely passes
    # this test slowly, and a shorter bound would weaken the retry.
    draws = []

    class Stuck:
        def __init__(self, seed):  # noqa: ARG002
            pass

        def shuffle(self, items):  # noqa: ARG002
            draws.append(1)

    monkeypatch.setattr(ec.random, "Random", Stuck)
    msgs = [{"role": "user", "content": c} for c in ["x", "y", "z", "last"]]
    assert ec.shuffled_context(msgs, seed=0) is None
    assert len(draws) == 20


def test_one_distinct_content_is_none_even_with_three_messages():
    # The guard is on the distinct contents, not only on the message count: every movable turn saying the
    # same thing (here behind a system head) cannot be permuted into a different order, so it is None.
    msgs = [{"role": "system", "content": "head"}, {"role": "user", "content": "same"},
            {"role": "user", "content": "same"}, {"role": "user", "content": "last"}]
    assert ec.shuffled_context(msgs, seed=0) is None


def test_the_shuffles_differ_from_each_other():
    # Every draw uses its own permutation: with one seed for all draws the mean is one draw's delta, and the
    # 20-draw averaging (and the rank's 18 of 20) would measure one shuffle twenty times.
    seen = []

    def loglik(messages, reply):
        seen.append(tuple(m["content"] for m in messages))
        n = len(reply.split())
        return -1.0 * n, n

    msgs = [{"role": "user", "content": c} for c in ["alpha", "beta", "gamma", "delta", "last"]]
    ec.context_margin(loglik, msgs, "x y", seed=3)
    assert len(set(seen[1:])) > 1


def test_make_loglik_scores_exactly_the_reply_tokens_one_row_each():
    # make_loglik's two rules had no test: a mutant that scores an empty reply and one that shifts the logits by
    # one survived the whole suite. A stub tokenizer and a stub model (no GPU, no weights) make the arithmetic
    # visible: the empty reply is (0.0, 0) without a model call, and for "abc" the sum is exactly the logprobs of
    # the three reply ids, each read from the row before its own token (row len(prompt)-1 for the first).
    torch = pytest.importorskip("torch")
    from finest_tunes.bot import MAX_POSITIONS, prompt_ids

    class Tok:
        def apply_chat_template(self, turns, tokenize=False, add_generation_prompt=True, enable_thinking=False):  # noqa: ARG002
            return "".join(f"[{t['role']}]{t['content']}" for t in turns) + "[asst]"

        def encode(self, text, add_special_tokens=False):  # noqa: ARG002
            return [ord(c) % 50 for c in text]

    class Out:
        def __init__(self, t):
            self.logits = t

    class Model:
        def __init__(self, vocab):
            self.vocab = vocab
            self.weight = torch.zeros(1)
            self.calls = []

        def parameters(self):
            yield self.weight

        def __call__(self, ids):
            self.calls.append(tuple(ids[0].tolist()))
            base = torch.arange(self.vocab, dtype=torch.float32)
            rows = [-0.01 * (base - ids[0, i]) ** 2 + 0.1 * torch.sin(base + ids[0, i]) for i in range(ids.shape[1])]
            return Out(torch.stack(rows).unsqueeze(0))

    tok, model = Tok(), Model(64)
    loglik = ec.make_loglik(tok, model)
    msgs = [{"role": "system", "content": "head"}, {"role": "user", "content": "hello"}]
    assert loglik(msgs, "") == (0.0, 0)
    assert model.calls == []  # an empty reply costs no forward pass

    score, n = loglik(msgs, "abc")
    reply_ids = tok.encode("abc")
    prompt = prompt_ids(tok, msgs, MAX_POSITIONS - len(reply_ids))
    assert model.calls == [tuple(prompt + reply_ids)]  # the prompt is the bot's rendering, the reply appended
    logits = Model(64)(torch.tensor([prompt + reply_ids])).logits[0].float()
    logp = torch.log_softmax(logits[len(prompt) - 1: -1], dim=-1)
    expected = logp.gather(1, torch.tensor(reply_ids).unsqueeze(1)).squeeze(1)
    assert n == 3
    assert score == pytest.approx(float(expected.sum()))
    # Row i scores reply token i, so the rows are offset by one, not aligned with the tokens themselves: the
    # same ids read from rows starting at len(prompt) would differ.
    shifted = torch.log_softmax(logits[len(prompt):], dim=-1)
    assert score != pytest.approx(float(shifted.gather(1, torch.tensor(reply_ids).unsqueeze(1)).squeeze(1).sum()))


def test_make_loglik_keeps_the_prompt_inside_the_position_cap():
    # Sweep 4's open gap: the room `MAX_POSITIONS - len(reply_ids)` was unpinned because the stub prompt is
    # short. A single turn longer than the room is cut to its last `room` ids, so the model sees exactly
    # MAX_POSITIONS ids, and a longer reply leaves a shorter prompt by exactly the difference.
    torch = pytest.importorskip("torch")

    from finest_tunes.bot import MAX_POSITIONS

    class Tok:
        def apply_chat_template(self, turns, tokenize=False, add_generation_prompt=True, enable_thinking=False):  # noqa: ARG002
            return "[head]" + turns[-1]["content"]

        def encode(self, text, add_special_tokens=False):  # noqa: ARG002
            return [ord(c) % 50 for c in text]

    class Out:
        def __init__(self, t):
            self.logits = t

    class Model:
        def __init__(self):
            self.weight = torch.zeros(1)
            self.lengths = []

        def parameters(self):
            yield self.weight

        def __call__(self, ids):
            self.lengths.append(ids.shape[1])
            return Out(torch.zeros(1, ids.shape[1], 64))

    model = Model()
    loglik = ec.make_loglik(Tok(), model)
    msgs = [{"role": "user", "content": "a" * (MAX_POSITIONS + 100)}]
    loglik(msgs, "abc")
    loglik(msgs, "abcdefgh")
    assert model.lengths == [MAX_POSITIONS, MAX_POSITIONS]


def test_make_loglik_reads_the_logits_in_float32_not_the_model_dtype():
    # A bf16 model (the served path is bf16) returns bf16 logits, and log_softmax in bf16 rounds the sum: the
    # upcast with float() was unpinned because the stub above already returns float32. This stub returns bf16,
    # so the score must be the float32 arithmetic on the same logits, and the bf16 one differs from it.
    torch = pytest.importorskip("torch")

    from finest_tunes.bot import MAX_POSITIONS, prompt_ids

    class Tok:
        def apply_chat_template(self, turns, tokenize=False, add_generation_prompt=True, enable_thinking=False):  # noqa: ARG002
            return "".join(f"[{t['role']}]{t['content']}" for t in turns) + "[asst]"

        def encode(self, text, add_special_tokens=False):  # noqa: ARG002
            return [ord(c) % 50 for c in text]

    class Out:
        def __init__(self, t):
            self.logits = t

    class Model:
        def __init__(self):
            self.weight = torch.zeros(1)
            self.calls = []

        def parameters(self):
            yield self.weight

        def __call__(self, ids):
            self.calls.append(tuple(ids[0].tolist()))
            base = torch.arange(64, dtype=torch.bfloat16)
            rows = [torch.sin(base + ids[0, i]).bfloat16() for i in range(ids.shape[1])]
            return Out(torch.stack(rows).unsqueeze(0))

    tok, model = Tok(), Model()
    msgs = [{"role": "user", "content": "hello"}]
    reply_ids = tok.encode("abc")
    score, n = ec.make_loglik(tok, model)(msgs, "abc")
    assert n == 3
    prompt = prompt_ids(tok, msgs, MAX_POSITIONS - len(reply_ids))
    logits = model(torch.tensor([prompt + reply_ids])).logits[0]
    rows = logits[len(prompt) - 1: -1]
    ids = torch.tensor(reply_ids).unsqueeze(1)
    exact = torch.log_softmax(rows.float(), dim=-1).gather(1, ids).squeeze(1).sum()
    narrow = torch.log_softmax(rows, dim=-1).gather(1, ids).squeeze(1).sum()
    assert float(exact) != float(narrow)  # the bf16 arithmetic is a different number
    assert score == pytest.approx(float(exact))


def test_rank_passes_is_the_rounded_up_ninety_percent_share():
    # The integer comparison is exact: 90 of 100 and 89 of 100 sit on either side, and no pair of counts
    # disagrees with the plain share rounded up to the nearest draw (the cut is the first count whose share
    # reaches 90%). A float share would let 17 of 19 (89.47%) or 19 of 21 (90.47%) slip by rounding.
    for shuffles in range(1, 60):
        for beats in range(shuffles + 1):
            assert ec.rank_passes(beats, shuffles) == (beats * 10 >= shuffles * 9), (beats, shuffles)
    assert ec.rank_passes(90, 100) and not ec.rank_passes(89, 100)
    assert not ec.rank_passes(17, 19) and ec.rank_passes(19, 21)


def test_a_shuffle_that_cannot_be_drawn_is_not_applicable():
    # One message, or every movable turn with the same content: shuffled_context returns None, so the margin
    # is None rather than a real score averaged against nothing. The same holds for a reply with no tokens.
    one = [{"role": "system", "content": "head"}, {"role": "user", "content": "hi"}]
    assert ec.shuffled_context(one, seed=1) is None
    same = [{"role": "user", "content": "same"}, {"role": "user", "content": "same"},
            {"role": "assistant", "content": "same"}]
    assert ec.shuffled_context(same, seed=1) is None
    loglik = lambda messages, reply: (-1.0 * len(messages), len(messages))  # noqa: E731
    assert ec.context_margin(loglik, one, "x y z", seed=1) is None
    assert ec.context_margin(loglik, same, "x y z", seed=1) is None
    many = [{"role": "system", "content": "head"}] + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}"} for i in range(6)]
    assert ec.context_margin(lambda m, r: (-1.0, 0), many, "x y z", seed=1) is None  # no reply tokens


def test_an_on_topic_share_divides_by_the_reply_words_after_the_stopword_list():
    # `words` already has STOPWORDS removed, so the share is over content words only. Dividing by every
    # content word of the reply (the stopword list not subtracted) survives every other test: filler
    # inflates the denominator and a reply at the floor reads as off topic. Here 1 of 10 content words is
    # shared, at the 0.1 floor; with ten filler words added the wrong denominator is 1 of 20.
    recent = ["The kettle boils fast."]
    ten = "kettle orchard violin glacier compass lantern pottery saddle tundra walnut"
    filler = " ".join(sorted(w for w in ec.STOPWORDS if len(w) >= 4)[:10])
    assert ec.check_reply(ten, "Anything new?", recent)["on_topic"] is True
    assert ec.check_reply(f"{ten} {filler}", "Anything new?", recent)["on_topic"] is True


def test_prompt_head_kept_reads_a_shared_prefix_as_the_head_length():
    # head_len is where the user and assistant renderings first differ; when one rendering is a prefix
    # of the other there is no such index, and it is the shorter length, not 0. With the fallback at 0
    # any prompt passes, since common is never below 0.
    class PrefixTok:
        def apply_chat_template(self, turns, tokenize=False, add_generation_prompt=True, enable_thinking=False):  # noqa: ARG002
            text = "CHAT:" + "".join(t["content"] for t in turns)
            return text + ("TAIL" if turns[0]["role"] == "assistant" else "")

        def encode(self, text, add_special_tokens=False):  # noqa: ARG002
            return [ord(c) for c in text]

        def decode(self, ids):
            return "".join(chr(i) for i in ids)

    tok = PrefixTok()
    a = tok.encode(tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False,
                                          add_generation_prompt=True, enable_thinking=False))
    b = tok.encode(tok.apply_chat_template([{"role": "assistant", "content": "x"}], tokenize=False,
                                          add_generation_prompt=True, enable_thinking=False))
    assert a == b[:len(a)] and len(b) > len(a)  # the shorter rendering is a prefix: no differing index
    # The fallback is the shorter length, not the longer one: on a short prompt with nothing cut the
    # common prefix is the whole full prompt (7 ids here) and would be under b's 10 with max.
    short = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    assert ec.prompt_head_kept(tok, short, 1000) is True
    messages = [{"role": "user", "content": "alpha"}, {"role": "assistant", "content": "beta"}]
    assert ec.prompt_head_kept(tok, messages, 1000) is True  # nothing cut
    # A cut that keeps the last turn whole but drops the prompt's start: the kept ids share no prefix
    # with the full prompt (common 0), which the 0 fallback would read as a kept head.
    long = [{"role": "user", "content": "a" * 80}, {"role": "assistant", "content": "hi"}]
    assert ec.prompt_head_kept(tok, long, len(tok.encode("hi")) + 12) is False


def test_bar_verdict_reads_a_stored_row_when_the_summary_has_no_replies():
    # Without the record count the exact read cannot happen: `passed` over 1 record is not the row's rate.
    # A stored summary without "replies" is read on its displayed rate (1 of 2 replies is 0.5, under the
    # 0.7 bar), not as 1 of 1, which would clear it.
    stored = {"on_topic": {"applicable": 2, "passed": 1, "rate": 0.5, "rate_if_undecided_failed": 0.5}}
    assert ec.bar_verdict(stored)["on_topic"]["pass"] is False


def test_a_check_without_its_rate_is_undecided_not_failed():
    # A stored row can carry its counts and no rate. With no rate there is nothing to read conservatively,
    # so the check is undecided (None), not a failure read from passed over 1.
    stored = {"replies": 10, "same_script": {"applicable": 10, "passed": 9}}
    assert ec.bar_verdict(stored)["same_script"] == {"bar": 0.95, "rate": None, "pass": None}


def test_the_head_check_with_nothing_judged_is_undecided():
    # Every prompt of a run can be unjudgeable on the head (turn 0 of each chat is undecided by design), so
    # 0 applicable is undecided, not a failure of a 100% bar.
    stored = {"replies": 10, "template_head_kept": {"applicable": 0, "passed": 0, "rate": None,
                                                   "rate_if_undecided_failed": 0.0}}
    assert ec.bar_verdict(stored)["template_head_kept"] == {"bar": 1.0, "rate": None, "pass": None}


def test_an_undecided_check_keeps_the_run_from_passing():
    # Undecided is not cleared: a run whose only check is undecided must not read as passed.
    stored = {"replies": 10, "template_head_kept": {"applicable": 0, "passed": 0, "rate": None,
                                                   "rate_if_undecided_failed": 0.0}}
    assert ec.bar_verdict(stored)["passed"] is False


def test_the_head_must_come_before_the_first_turn_found_not_the_last():
    # The head sits between two whole turns here: before the last one, after the first. The bound is the
    # first turn, so the head is inside the chat and not before it.
    messages = [{"role": "user", "content": "hi there"},
                {"role": "system", "content": "you are a helpful assistant."},
                {"role": "user", "content": "and more text"}]
    rendered = "user:hi there\nhead: you are a helpful assistant.\nuser:and more text"
    assert ec.template_head_kept(messages, rendered, "you are a helpful assistant.") is False


def test_the_margin_seed_changes_with_the_turn_after_an_undecided_turn():
    # The first turn of a chat draws no shuffle (one message), so it records a single seed and a flat list
    # sliced by 20 compares shifted windows: it passes even when the turn is left out of the seed. Group
    # the seeds by history length instead: two turns that drew must not share a seed.
    seeds = []
    real = ec.shuffled_context

    def recording(messages, seed):
        seeds.append((len(messages), seed))
        return real(messages, seed)

    ec.shuffled_context = recording
    try:
        ec.run_dialogues([{"name": "d", "turns": ["one two", "three four", "five six"]}],
                         lambda chat_id, history: "a reply here",
                         loglik=lambda messages, reply: (-1.0 * len(reply.split()), len(reply.split())))
    finally:
        ec.shuffled_context = real
    by_turn: dict[int, set[int]] = {}
    for n, seed in seeds:
        by_turn.setdefault(n, set()).add(seed)
    assert sorted(by_turn) == [1, 3, 5]
    assert not by_turn[3] & by_turn[5]


def test_on_topic_sees_the_message_just_answered():
    # `recent` is the chat so far including the message answered: on the first turn it is that message,
    # so a reply about it is on topic instead of undecided (an empty chat).
    records = ec.run_dialogues([{"name": "d", "turns": ["zucchini bread tomorrow"]}],
                               lambda chat_id, history: "zucchini bread is good")
    assert records[0]["checks"]["on_topic"] is True


def test_a_model_repeating_its_own_off_topic_line_does_not_become_on_topic():
    # The topic floor is a bag of words over "the chat so far", which run_dialogues builds from the bot
    # history: that includes the model's own earlier replies. A reply that repeats a sentence the model
    # invented (the user never said "garden" or "tomatoes") shares all its content words with itself, so
    # from the second turn on it reads on topic. The floor must judge the reply against what the user
    # said, or a stuck model clears the on-topic bar by being stuck.
    answers = iter(["My garden has purple tomatoes"] * 3)
    records = ec.run_dialogues([{"name": "c", "turns": ["Hello", "How are you?", "Anything new?"]}],
                               lambda chat_id, history: next(answers))
    assert [r["checks"]["on_topic"] for r in records] == [False, False, False]
class _HeadTok:
    """A tokenizer whose template puts the system turn first and every turn in order, one id per char."""

    def apply_chat_template(self, turns, tokenize=False, add_generation_prompt=True, enable_thinking=False):  # noqa: ARG002
        return "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in turns)

    def encode(self, text, add_special_tokens=False):  # noqa: ARG002
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def test_reuse_share_needs_a_two_bigram_reply():
    # A two-word reply has one bigram, and one bigram is a coin flip, not a share: None, not 0.0 (a 0.0
    # would count as "mostly new" evidence in summarise).
    assert ec.reuse_share("red", ["blue bike"]) is None
    assert ec.reuse_share("red bike", ["a red bike here"]) == 1.0


def test_prompt_head_at_the_first_turn_is_inside_it():
    # The head's index is compared strictly below the first whole turn's: a head that starts exactly at
    # that turn's start is inside it, not before it.
    tok = _HeadTok()
    messages = [{"role": "system", "content": "there"}, {"role": "user", "content": "there"}]
    assert ec.prompt_head_kept(tok, messages, 1000) is False


def test_prompt_head_kept_reads_a_system_head_before_the_turns():
    # The head is at 0 and every turn follows it: True. A fallback that reads a found head as None, or
    # slices from the head turn itself, turns this into a failure.
    tok = _HeadTok()
    messages = [{"role": "system", "content": "H"}, {"role": "user", "content": "u"},
                {"role": "assistant", "content": "a"}]
    assert ec.prompt_head_kept(tok, messages, 1000) is True


def test_a_blank_system_head_has_nothing_to_lose():
    # A system turn of spaces carries no head, so a prompt keeping its turns has kept everything there was:
    # True, not False (which would fail the 100% head bar for a chat whose wall is blank).
    tok = _HeadTok()
    messages = [{"role": "system", "content": "   "}, {"role": "user", "content": "hello there"}]
    assert ec.prompt_head_kept(tok, messages, 1000) is True


def test_prompt_head_kept_fails_when_the_head_is_cut_even_with_a_system_turn():
    # The prompt is cut at its start, so the system head is gone while a later turn is whole: False.
    # A dropped `not` reads the non-blank head as kept; an inverted `at is None` reads a missing head
    # as a found one; a non-strict bound reads the head at the turn's own start as before it.
    tok = _HeadTok()
    messages = [{"role": "system", "content": "H" * 100}, {"role": "user", "content": "u" * 400},
                {"role": "system", "content": "W" * 60}]
    assert ec.prompt_head_kept(tok, messages, 100) is False


def test_the_margin_seed_stride_is_7919_per_draw():
    seeds = []
    real = ec.shuffled_context

    def recording(messages, seed):
        seeds.append(seed)
        return real(messages, seed)

    ec.shuffled_context = recording
    try:
        msgs = [{"role": "user", "content": c} for c in ["a one", "b two", "c three"]]
        ec.context_margin(lambda m, r: (-1.0, 1), msgs, "x", seed=5, shuffles=3)
    finally:
        ec.shuffled_context = real
    assert seeds == [5, 5 + 7919, 5 + 2 * 7919]


def test_summarise_rounds_rates_to_three_places_and_beats_to_two():
    records = ([{"dialogue": "d", "script": "latin", "checks": {"on_topic": True}, "margin": None,
                 "margin_beats": 1}]
               + [{"dialogue": "d", "script": "latin", "checks": {"on_topic": False}, "margin": None,
                   "margin_beats": 2}] * 2)
    s = ec.summarise(records)
    assert s["on_topic"]["rate"] == 0.333
    assert s["on_topic_by_script"]["latin"]["rate"] == 0.333
    assert s["on_topic_by_chat"]["d"]["rate"] == 0.333
    assert s["mean_margin_beats"] == 1.67  # (1 + 2 + 2) / 3 rounded to two places, not multiplied


def test_clears_reads_a_one_of_one_as_clearing_a_full_bar():
    # One reply that passed is 1 of 1: a guard on `total <= 1` would call it a failure.
    assert ec._clears(1, 1, 1.0) is True

def test_the_mean_margin_is_rounded_to_four_places():
    # The mean is stored at four places: 0.1, 0.1234 and 0.13095 average 0.11811666..., which rounds to 0.1181
    # at four places but to 0.118 at three and 0.12 at two. The exact value is asserted, not a truthiness, so
    # a coarser round fails here.
    s = ec.summarise([{"checks": {}, "margin": 0.1, "margin_beats": None},
                      {"checks": {}, "margin": 0.1234, "margin_beats": None},
                      {"checks": {}, "margin": 0.13095, "margin_beats": None}])
    assert s["mean_margin_nats_per_token"] == 0.1181


def test_bar_verdict_reads_a_chat_row_with_no_counts_at_all_as_zero():
    # A stored chat row with neither replies nor applicable: 0 replies, so 0.0 conservative and a fail,
    # not one reply read from a missing count.
    stored = {"replies": 10, "on_topic_by_chat": {"c": {"rate": 0.9}}}
    v = ec.bar_verdict(stored)["on_topic"]
    assert v["worst_chat"] == {"chat": "c", "rate": 0.0, "pass": False}


def test_a_repeat_with_filler_is_an_echo_not_a_new_answer():
    # The repeats guard: every incoming word is in the reply and the reply adds no content word. Adding
    # the incoming counts instead of subtracting them would read the incoming's own words as new.
    assert ec.check_reply("tram delay and then", "tram delay", [])["not_echo"] is False


def test_prompt_head_at_the_prompt_start_is_found():
    # find returns 0 for a content at the very start of the prompt: a `> 0` bound reads it as missing
    # and a head at 0 as cut.
    class BareTok:
        def apply_chat_template(self, turns, tokenize=False, add_generation_prompt=True, enable_thinking=False):  # noqa: ARG002
            return "".join(m["content"] for m in turns)

        def encode(self, text, add_special_tokens=False):  # noqa: ARG002
            return [ord(c) for c in text]

        def decode(self, ids):
            return "".join(chr(i) for i in ids)

    messages = [{"role": "system", "content": "H"}, {"role": "user", "content": "u"},
                {"role": "assistant", "content": "a"}]
    assert ec.prompt_head_kept(BareTok(), messages, 1000) is True


def test_bar_verdict_sorts_a_chat_with_no_replies_as_the_worst():
    # The conservative rate of a chat row with no count is 0.0, so it is the worst chat even beside a
    # chat at 0.8: a 1.0 fallback would sort it as the best and judge the other chat instead.
    stored = {"replies": 10,
              "on_topic_by_chat": {"empty": {"rate": 0.9},
                                   "b": {"applicable": 5, "passed": 4, "rate": 0.8}}}
    v = ec.bar_verdict(stored)["on_topic"]
    assert v["worst_chat"]["chat"] == "empty"
    assert v["worst_chat"]["pass"] is False


def test_bar_verdict_sorts_a_missing_passed_count_as_zero_replies_passed():
    # A stored chat row can have replies and no `passed`: it sorted as 0 passed, so it is the worst chat
    # against one at 0.01. A 1 fallback sorts it as 0.2 and picks the other chat.
    stored = {"replies": 100,
              "on_topic_by_chat": {"missing": {"replies": 5},
                                   "b": {"replies": 100, "passed": 1}}}
    v = ec.bar_verdict(stored)["on_topic"]
    assert v["worst_chat"]["chat"] == "missing"
    assert v["worst_chat"]["pass"] is False


def test_bar_verdict_reads_a_missing_passed_count_as_failing():
    # One reply and no `passed`: 0 of 1 fails the bar. A 1 fallback reads 1 of 1 as clearing it.
    stored = {"replies": 1, "on_topic_by_chat": {"c": {"applicable": 1}}}
    v = ec.bar_verdict(stored)["on_topic"]
    assert v["worst_chat"] == {"chat": "c", "rate": None, "pass": False}
    assert v["pass"] is False


def test_the_echo_share_cut_is_not_looser_than_a_half():
    # The cut's exact value, from above: 26 of 51 reply words are the incoming (share 0.5098), which fails.
    # A mutant that widens the cut by any amount (<= 0.51) passes the whole rest of the file, since the
    # existing cut test reads 0.5 and 0.556, so this pins the line from the other side too.
    incoming = " ".join(f"alpha{n}" for n in range(26))
    reply = incoming + " " + " ".join(f"zulu{n}" for n in range(25))
    assert len(reply.split()) == 51
    assert ec.check_reply(reply, incoming, [])["not_echo"] is False
    # At the cut exactly (26 of 52) it passes, so the test is on the boundary, not merely past it.
    assert ec.check_reply(reply + " extra", incoming, [])["not_echo"] is True


def test_every_check_of_the_bar_enters_the_runs_pass():
    # `passed` is all of the BARS checks and the head: every rate clears here except one per run, and each
    # run must fail. A verdict that skips one check (a mutant dropped same_script) still read a pass.
    checks = {"non_empty": True, "not_echo": True, "same_script": True, "on_topic": True,
              "context_sensitive": True, "template_head_kept": True}
    assert ec.bar_verdict(ec.summarise([{"checks": dict(checks), "margin": 0.5}]))["passed"] is True
    for name in checks:
        one_miss = [{"checks": dict(checks, **{name: False}), "margin": 0.5}]
        v = ec.bar_verdict(ec.summarise(one_miss))
        assert v[name]["pass"] is False, name
        assert v["passed"] is False, name


def test_the_bars_are_the_rows_published_numbers_and_the_verdict_reads_them():
    # The row's pass bar: non-empty 100%, not echo 100%, same script 95%, on topic 70%,
    # context-sensitive 60% (docs/acceptance.md, 3.7). Written out here so a bar edited in BARS alone
    # fails; then each is read back through the verdict, just under and at the bar on exact counts.
    assert ec.BARS == {"non_empty": 1.0, "not_echo": 1.0, "same_script": 0.95,
                       "on_topic": 0.7, "context_sensitive": 0.6}
    for name, bar in ec.BARS.items():
        total = 1000
        at = round(bar * total)
        while Fraction(at, total) < Fraction(str(bar)):
            at += 1
        under = at - 1
        ok = ec.bar_verdict(ec.summarise([{"checks": {name: True}, "margin": None}] * at
                                        + [{"checks": {name: False}, "margin": None}] * (total - at)))[name]
        bad = ec.bar_verdict(ec.summarise([{"checks": {name: True}, "margin": None}] * under
                                         + [{"checks": {name: False}, "margin": None}] * (total - under)))[name]
        assert ok["bar"] == bar and ok["pass"] is True, name
        assert bad["bar"] == bar and bad["pass"] is False, name


def test_prompt_head_keeps_a_blank_wall_whose_text_the_template_strips():
    # A whitespace-only system wall has no head to lose, so it is kept even when the template drops the
    # whitespace and the wall's text cannot be found in the rendering. Reading only an empty string as
    # blank would search for it, fail, and call a kept prompt cut.
    class StripTok:
        def apply_chat_template(self, turns, tokenize=False, add_generation_prompt=True, enable_thinking=False):  # noqa: ARG002
            return "".join(f"<{m['role']}>{m['content'].strip()}</{m['role']}>" for m in turns)

        def encode(self, text, add_special_tokens=False):  # noqa: ARG002
            return list(text)

        def decode(self, ids):
            return "".join(ids)

    messages = [{"role": "system", "content": "  \n "}, {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"}]
    assert ec.prompt_head_kept(StripTok(), messages, 1000) is True


def test_prompt_head_length_cap_reads_the_shorter_rendering():
    # head_len is where the user and assistant renderings first differ; when the assistant one is a
    # prefix of the user one, it is the assistant length, not the user's. The fallback at len(a) would
    # make head_len too long and call a kept prompt cut.
    class ShortAssistantTok:
        def apply_chat_template(self, turns, tokenize=False, add_generation_prompt=True, enable_thinking=False):  # noqa: ARG002
            return "".join(("XY" * len(m["content"])) if m["role"] == "user" else "X" * len(m["content"])
                           for m in turns)

        def encode(self, text, add_special_tokens=False):  # noqa: ARG002
            return list(text)

        def decode(self, ids):
            return "".join(ids)

    tok = ShortAssistantTok()
    # user "X" renders "XY", the longer one; assistant "X" renders "X", a prefix of it
    messages = [{"role": "user", "content": "X" * 10}, {"role": "assistant", "content": "X"}]
    # room 2 drops the user turn and keeps the tail of the assistant one: kept "X" shares one id with the
    # full prompt ("XYXY..."), so common is 1 -- at the assistant head length, below the user's.
    assert ec.prompt_head_kept(tok, messages, 2) is True
