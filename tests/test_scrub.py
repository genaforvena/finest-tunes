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
