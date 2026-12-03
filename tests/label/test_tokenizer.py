import pytest

from georeset.label.tokenizer import SENTINEL, split_template


def test_split_template_around_the_prompt():
    assert split_template(f"<bos>user\n{SENTINEL}\nassistant\n<think>") == (
        "<bos>user\n",
        "\nassistant\n<think>",
    )


@pytest.mark.parametrize("rendered", ["no prompt", f"{SENTINEL}{SENTINEL}"])
def test_split_template_requires_exactly_one_prompt(rendered):
    with pytest.raises(ValueError, match="exactly once"):
        split_template(rendered)


def test_template_kwargs_are_the_benchmark_s_thinking_off():
    from georeset.label.tokenizer import CHAT_TEMPLATE_KWARGS

    assert CHAT_TEMPLATE_KWARGS == {"enable_thinking": False}
