from collections import Counter

from finest_tunes import scrub


def test_each_kind_is_replaced_and_counted():
    text = ("mail alice.synth@example.com or see https://example.org/x?y=1 "
            "call +1 555 010 1234 card 4111 1111 1111 1111 ping @synth_user")
    out = scrub.scrub(text)
    assert out.text == ("mail <EMAIL> or see <URL> call <PHONE> card <CARD> ping <HANDLE>")
    assert out.counts == Counter(url=1, email=1, card=1, phone=1, handle=1)


def test_a_url_is_taken_whole_so_its_email_and_handle_are_not_counted_separately():
    out = scrub.scrub("go to https://example.org/u@synth_user?mail=a@b.co now")
    assert out.text == "go to <URL> now"
    assert out.counts == Counter(url=1)


def test_a_number_that_fails_luhn_is_a_phone_and_a_short_number_is_left_alone():
    out = scrub.scrub("order 4111 1111 1111 1112 and 42 items on 2026-01-10")
    assert "<CARD>" not in out.text
    assert out.counts["phone"] == 1
    assert "42 items" in out.text and "2026-01-10" in out.text


def test_ordinary_text_is_unchanged():
    text = "def f(x):\n    return x + 2  # 3 tries, version 1.2.3"
    out = scrub.scrub(text)
    assert out.text == text
    assert sum(out.counts.values()) == 0


def test_manifest_has_every_kind_and_no_text():
    address = "alice.synth@example.com"
    out = scrub.scrub(f"hello {address}")
    m = scrub.manifest(out.counts)
    assert m == {"url": 0, "email": 1, "card": 0, "phone": 0, "handle": 0}
    assert address not in repr(m)


def test_phone_numbers_with_brackets_dots_and_dashes_are_replaced():
    out = scrub.scrub("call (555) 010-1234 or 555.010.1234 or 555-010-1234")
    assert out.text == "call <PHONE> or <PHONE> or <PHONE>"
    assert out.counts["phone"] == 3


def test_a_long_digit_run_with_separators_is_scrubbed_quickly():
    import time

    text = "1 " * 20000 + "x"
    start = time.perf_counter()
    scrub.scrub(text)
    assert time.perf_counter() - start < 2.0


def test_a_long_unseparated_digit_run_is_scrubbed_quickly():
    # The separator group was optional per digit, so a run with no separators at all backtracked
    # quadratically: 160k digits took about 20 s before the fix, 0.1 s after it.
    import time

    text = "1" * 160000
    start = time.perf_counter()
    out = scrub.scrub(text)
    assert time.perf_counter() - start < 2.0
    assert out.text == text  # longer than any phone or card number, so nothing is replaced
    assert not out.counts


def test_a_decimal_is_ordinary_text_and_not_a_phone():
    out = scrub.scrub("pi is 3.14159265358979 and 0.5")
    assert out.text == "pi is 3.14159265358979 and 0.5"
    assert out.counts["phone"] == 0


def test_a_numbered_list_is_ordinary_text_and_not_a_phone():
    text = "steps 1. 2. 3. 4. 5. 6. 7. 8. 9. 10."
    assert scrub.scrub(text).text == text


def test_spaced_phone_with_dots_still_scrubs_even_though_it_has_a_dot_and_a_space():
    out = scrub.scrub("call 555. 010. 1234 now")
    assert out.text == "call <PHONE> now"
    assert out.counts["phone"] == 1


def test_a_number_glued_to_a_cyrillic_word_is_still_scrubbed():
    # `\w` in the boundary lookarounds made a Cyrillic letter count as part of the number, so a phone written
    # right after a Russian word was left in place; the boundary is ASCII now.
    out = scrub.scrub("звони9271234567")
    assert out.text == "звони<PHONE>"
    assert out.counts["phone"] == 1
    # An ASCII letter glued to the run is still a word, and stays one.
    assert scrub.scrub("x9271234567").text == "x9271234567"


def test_a_phone_with_a_cyrillic_word_after_it_is_still_scrubbed():
    # The right boundary is still `\w`, so a Cyrillic letter after the run suppresses it; a phone
    # written before a Russian word is left in place.
    out = scrub.scrub("позвони9271234567пожалуйста")
    assert out.text == "позвони<PHONE>пожалуйста"
    assert out.counts["phone"] == 1


def test_a_phone_with_a_no_break_space_or_a_typographic_dash_is_scrubbed():
    # A phone copied from a phone number on a web page often has a no-break space or an en dash
    # between its groups; neither was a separator, so the groups were left as short numbers.
    for text in ("звони +7\u00a0999\u00a0123\u00a045\u00a067",
                 "звони +7 999\u2013123\u201345\u201367",
                 "звони +7 999\u2010123\u201045\u201067"):
        out = scrub.scrub(text)
        assert out.text == "звони <PHONE>"
        assert out.counts["phone"] == 1
    # Short numbers and a version string stay ordinary text.
    assert scrub.scrub("10\u201315 штук").counts["phone"] == 0
    assert scrub.scrub("версия 1.2.3").counts["phone"] == 0


def test_a_handle_glued_to_a_cyrillic_word_is_still_scrubbed():
    # Same Unicode `\w` trap as the digit run: a Cyrillic letter before `@name` counted as a word
    # character, so the handle after a Russian word was left in place. The boundary is ASCII now.
    out = scrub.scrub("пиши@synth_user")
    assert out.text == "пиши<HANDLE>"
    assert out.counts["handle"] == 1
    # An ASCII word or an earlier `@` still makes it part of something larger, and it stays.
    assert scrub.scrub("user@synth_user").text == "user@synth_user"
    assert scrub.scrub("a@b@synth_user").text == "a@b@synth_user"


def test_an_email_whose_local_part_is_cyrillic_is_scrubbed_whole():
    # A Cyrillic local part was not an email to the ASCII class, so only the `@example` looked like a
    # handle and the scrub left `мой<HANDLE>.com`, a bare domain. The local part may be any word char,
    # so the whole address goes, the Cyrillic word included.
    out = scrub.scrub("мой@example.com")
    assert out.text == "<EMAIL>"
    assert out.counts == Counter(email=1)
    assert "example" not in out.text and "com" not in out.text


def test_an_email_whose_domain_is_cyrillic_is_scrubbed_whole():
    # The same trap on the other side of the `@`: a Cyrillic domain was not an email, and the local part
    # then looked like nothing at all, so the whole address stayed. `.рф` is a real country domain.
    for text in ("привет@мир.рф", "почта@мир.ru"):
        out = scrub.scrub(text)
        assert out.text == "<EMAIL>"
        assert out.counts == Counter(email=1)
    # A trailing sentence dot is not part of the address.
    assert scrub.scrub("contact: мой@мир.ru.").text == "contact: <EMAIL>."


def test_card_and_phone_length_bounds():
    # A Luhn-valid run is a card only from 13 to 19 digits: 12 digits is a phone, and a 19-digit
    # Luhn-valid run is a card, not a phone.
    assert scrub.scrub("422222222222").counts == Counter(phone=1)
    assert scrub.scrub("4222222222222").counts == Counter(card=1)
    assert scrub.scrub("4111111111111111110").counts == Counter(card=1)
    # A phone is 9 to 19 digits: a 20-digit run with separators is left alone.
    assert scrub.scrub("1234 5678 9012 3456 7890").counts == Counter()


def test_the_luhn_digit_sum_subtracts_nine_over_ten():
    # This number passes Luhn only when a doubled digit over 9 has 9 taken off; without that step
    # it fails Luhn and reads as a phone.
    assert scrub.scrub("1234567856785674").counts == Counter(card=1)


def test_a_short_group_list_is_ordinary_text_but_a_long_group_is_a_phone():
    # A dotted list is ordinary text while every group is one or two digits; a three-digit group
    # makes it a phone, as `555. 010. 1234` is one.
    assert scrub.scrub("1. 2. 3. 100. 200.").counts == Counter(phone=1)
    assert scrub.scrub("1. 2. 3. 10. 100.").counts == Counter()


def test_two_separator_characters_between_groups_are_one_phone():
    # The separator may be up to two characters: a double space, or "(456)" as a bracketed group.
    for text in ("123  456 789", "123 (456) 789", "+1 (234) 567-8901"):
        assert scrub.scrub(text).counts == Counter(phone=1), text


def test_a_handle_is_four_to_thirty_two_characters():
    assert scrub.scrub("@abc").counts == Counter()
    assert scrub.scrub("@abcd").counts == Counter(handle=1)
    assert scrub.scrub("@" + "a" * 32).counts == Counter(handle=1)
    assert scrub.scrub("@" + "a" * 33).counts == Counter()


def test_an_email_top_level_domain_has_no_digits():
    # `a@b.c0m` is not an email: the last label must be all letters.
    assert scrub.scrub("a@b.c0m").counts == Counter()
    assert scrub.scrub("a@b.com").counts == Counter(email=1)


def test_a_url_without_a_scheme_is_scrubbed_too():
    for text in ("see www.example.com here", "t.me/foo"):
        out = scrub.scrub(text)
        assert out.counts == Counter(url=1), text
        assert "<URL>" in out.text


def test_a_sign_glued_to_a_number_is_part_of_it():
    # `x+123456789` is one word-like token; the `+` is a boundary character, so the run is not a phone.
    assert scrub.scrub("x+123456789").counts == Counter()
    assert scrub.scrub("+123456789").counts == Counter(phone=1)


def test_a_digit_run_glued_to_a_word_char_is_not_scrubbed():
    for text in ("x 5551234567abc y", "5551234567_"):
        assert scrub.scrub(text).counts == Counter(), text


def test_dashes_in_a_phone_are_separators():
    assert scrub.scrub("123-456-789").counts == Counter(phone=1)


def test_manifest_fills_missing_kinds_from_a_plain_dict():
    # `manifest` also takes a plain dict, not only a Counter.
    assert scrub.manifest({}) == {"url": 0, "email": 0, "card": 0, "phone": 0, "handle": 0}
    assert scrub.manifest({"url": 2})["url"] == 2
