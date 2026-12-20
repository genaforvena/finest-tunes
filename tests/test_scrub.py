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
