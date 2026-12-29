from hermes_kemory.tools import SUMMARIES_HEADER, render_summaries


def test_summaries_that_fill_max_chars_exactly_are_all_shown() -> None:
    summaries = [("work", "Ships on Fridays."), ("home", "Has a dog.")]
    expected = f"{SUMMARIES_HEADER}\n- [work] Ships on Fridays.\n- [home] Has a dog."

    assert render_summaries(summaries, max_chars=len(expected)) == expected
