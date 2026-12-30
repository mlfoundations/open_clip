import inspect
import random

import pytest
import torch

from open_clip.tokenizer import HFTokenizer, SigLipTokenizer, SimpleTokenizer, TikTokenTokenizer, Tokenizer


@pytest.mark.parametrize(
    "tokenizer_cls",
    [Tokenizer, SimpleTokenizer, HFTokenizer, SigLipTokenizer, TikTokenTokenizer],
)
def test_tokenizer_special_token_defaults(tokenizer_cls):
    encode_params = inspect.signature(tokenizer_cls.encode).parameters
    call_params = inspect.signature(tokenizer_cls.__call__).parameters
    decode_params = inspect.signature(tokenizer_cls.decode).parameters
    batch_decode_params = inspect.signature(tokenizer_cls.batch_decode).parameters

    assert encode_params["add_special_tokens"].default is False
    assert call_params["add_special_tokens"].default is True
    for params in (decode_params, batch_decode_params):
        assert params["skip_special_tokens"].default is False
        assert params["stop_at_eos"].default is True


def test_simple_tokenizer_special_token_controls():
    tokenizer = SimpleTokenizer(context_length=8)
    body = tokenizer.encode("hello")
    wrapped = tokenizer.encode("hello", add_special_tokens=True)

    assert wrapped == [tokenizer.sot_token_id, *body, tokenizer.eot_token_id]
    model_tokens = tokenizer("hello")[0]
    assert model_tokens[:len(wrapped)].tolist() == wrapped
    assert tokenizer.decode(model_tokens) == "<start_of_text>hello <end_of_text>"
    assert tokenizer.decode(model_tokens, skip_special_tokens=True) == "hello "
    assert tokenizer.decode(model_tokens, stop_at_eos=False).endswith("!!!!!")
    assert tokenizer.batch_decode(model_tokens.unsqueeze(0)) == ["<start_of_text>hello <end_of_text>"]

    body_tokens, body_valid = tokenizer(
        "hello",
        add_special_tokens=False,
        output_mask=True,
    )
    assert body_tokens[0, :len(body)].tolist() == body
    assert body_valid[0].sum().item() == len(body)


def test_simple_tokenizer_additional_special_tokens_with_regex_chars():
    base = SimpleTokenizer()
    tokenizer = SimpleTokenizer(additional_special_tokens=["[mask]", "<|image|>"])
    mask_id, image_id = tokenizer.all_special_ids[2:]

    # special tokens are matched literally, not as regex syntax (e.g. `[mask]` is not a character class)
    assert tokenizer.encode("a small sky") == base.encode("a small sky")
    assert tokenizer.encode("an image of a [mask]") == [*base.encode("an image of a"), mask_id]
    assert tokenizer.encode("<|image|> a dog") == [image_id, *base.encode("a dog")]


def test_simple_tokenizer_additional_special_tokens_uppercase():
    base = SimpleTokenizer()
    tokenizer = SimpleTokenizer(additional_special_tokens=["[MASK]"])

    # the default clean function lowercases the text, the token keeps its registered spelling
    assert tokenizer.encode("a [MASK] b") == [*base.encode("a"), tokenizer.encoder["[MASK]"], *base.encode("b")]


@pytest.mark.parametrize("reduction_mask", ["simple", "random", "shuffle"])
def test_simple_tokenizer_body_only_reduction_mask(reduction_mask):
    tokenizer = SimpleTokenizer(context_length=4, reduction_mask=reduction_mask)
    tokens, valid = tokenizer(
        "one two three four five",
        add_special_tokens=False,
        output_mask=True,
    )

    assert tokens.shape == valid.shape == (1, 4)
    assert valid.all()
    assert tokenizer.sot_token_id not in tokens
    assert tokenizer.eot_token_id not in tokens


def _reference_bpe(token, ranks):
    # the textbook algorithm: merge every occurrence of the lowest ranked pair, until no pair can be merged
    word = [*token[:-1], token[-1] + "</w>"]
    while len(word) > 1:
        pair = min(zip(word, word[1:]), key=lambda p: ranks.get(p, float("inf")))
        if pair not in ranks:
            break
        merged = []
        for symbol in word:
            if merged and (merged[-1], symbol) == pair:
                merged[-1] += symbol
            else:
                merged.append(symbol)
        word = merged
    return " ".join(word)


@pytest.mark.parametrize(
    "alphabet",
    ["ab", "aeinorst", "abcdefghijklmnopqrstuvwxyz", "的一是不了在人有我他", "のはにをたがでてとし", "กานรเอทสมย", "😀🎉❤️"],
)
def test_simple_tokenizer_bpe_matches_reference(alphabet):
    tokenizer = SimpleTokenizer()
    rng = random.Random(0)
    for length in [1, 2, 3, 4, 5, 8, 13, 40, 100] * 5:
        text = "".join(rng.choices(alphabet, k=length))
        token = "".join(tokenizer.byte_encoder[b] for b in text.encode("utf-8"))
        assert tokenizer.bpe(token) == _reference_bpe(token, tokenizer.bpe_ranks)


def test_simple_tokenizer_word_cache_is_bounded(monkeypatch):
    monkeypatch.setattr("open_clip.tokenizer.MAX_CACHED_WORDS", 10)
    tokenizer = SimpleTokenizer()
    words = [f"{a}{b}" for a in "abcdef" for b in "uvwxyz"]
    expected = [tokenizer.encode(word) for word in words]

    assert len(tokenizer.word_cache) <= 10
    assert [tokenizer.encode(word) for word in words] == expected
    # special tokens are never dropped
    assert tokenizer.encode("<end_of_text>") == [tokenizer.eot_token_id]


def test_tiktoken_special_token_controls():
    pytest.importorskip("tiktoken")
    tokenizer = TikTokenTokenizer(context_length=8)
    body = tokenizer.encode("hello")
    wrapped = tokenizer.encode("hello", add_special_tokens=True)

    assert wrapped == [tokenizer.bos_token_id, *body, tokenizer.eot_token_id]
    model_tokens = tokenizer("hello")[0]
    assert tokenizer.decode(model_tokens) == "<|bos|>hello<|eos|>"
    assert tokenizer.decode(model_tokens, skip_special_tokens=True) == "hello"
    assert "<|pad|>" in tokenizer.decode(model_tokens, stop_at_eos=False)
    assert tokenizer.batch_decode(model_tokens.unsqueeze(0)) == ["<|bos|>hello<|eos|>"]
    unknown_id = tokenizer.vocab_size + 10
    assert tokenizer.decode([tokenizer.bos_token_id, *body, unknown_id, tokenizer.eot_token_id]) == (
        "<|bos|>hello<|eos|>"
    )


def test_tiktoken_native_specials_and_gap_ids():
    pytest.importorskip("tiktoken")
    # r50k_base: dense vocab with one native special (<|endoftext|>) registered *below* n_vocab.
    tokenizer = TikTokenTokenizer(encoding_name="r50k_base", context_length=32)
    native_eot = tokenizer.enc.eot_token
    assert native_eot < tokenizer.enc.n_vocab
    assert native_eot in tokenizer.all_special_ids
    assert native_eot not in tokenizer.encode("<|endoftext|>")  # encode_ordinary treats markup as plain text
    body = tokenizer.encode("hello")
    seq = [tokenizer.bos_token_id, *body, native_eot, *body, tokenizer.eot_token_id, tokenizer.pad_token_id]
    assert tokenizer.decode(seq) == "<|bos|>hello<|endoftext|>hello<|eos|>"
    assert tokenizer.decode(seq, skip_special_tokens=True) == "hellohello"

    # cl100k_base: gapped vocab. An unused id below n_vocab must be dropped by decode, not raise.
    tokenizer = TikTokenTokenizer(encoding_name="cl100k_base", context_length=32)
    ranks = set(tokenizer.enc._mergeable_ranks.values())
    # (not enc.is_special_token: broken in tiktoken 0.12, references a missing attribute)
    gap = next(i for i in range(tokenizer.enc.n_vocab) if i not in ranks and i not in tokenizer._native_special_ids)
    with pytest.raises(KeyError):
        tokenizer.enc.decode([gap])
    seq = [tokenizer.bos_token_id, *tokenizer.encode("hello world"), gap, *tokenizer.encode("!"), tokenizer.eot_token_id]
    assert tokenizer.decode(seq) == "<|bos|>hello world!<|eos|>"
    assert tokenizer.decode(seq, skip_special_tokens=True) == "hello world!"


class _FakeHFBackend:
    eos_token_id = 2

    def __init__(self):
        self.encode_add_special_tokens = None

    def encode(self, text, add_special_tokens=True):
        self.encode_add_special_tokens = add_special_tokens
        return [10, self.eos_token_id] if add_special_tokens else [10]

    def decode(self, tokens, skip_special_tokens=False):
        return f"{list(tokens)}:{skip_special_tokens}"

    def batch_decode(self, batch_tokens, skip_special_tokens=False):
        return [f"{list(tokens)}:{skip_special_tokens}" for tokens in batch_tokens]


def test_hf_tokenizer_encode_decode_controls_delegate_cleanly():
    tokenizer = HFTokenizer.__new__(HFTokenizer)
    tokenizer.tokenizer = _FakeHFBackend()
    tokenizer.tokenizer_mode = ""
    tokenizer.clean_fn = lambda text: text
    tokenizer.strip_sep_token = False
    tokenizer.eot_token_id = tokenizer.tokenizer.eos_token_id

    assert tokenizer.encode("hello") == [10]
    assert tokenizer.tokenizer.encode_add_special_tokens is False
    assert tokenizer.encode("hello", add_special_tokens=True) == [10, 2]
    assert tokenizer.decode(torch.tensor([10, 2, 99])) == "[10, 2]:False"
    assert tokenizer.decode([10, 2, 99], skip_special_tokens=True) == "[10, 2]:True"
    assert tokenizer.batch_decode([[10, 2, 99], [11]]) == ["[10, 2]:False", "[11]:False"]
    batch_tokens = torch.tensor([[10, 2, 99], [11, 2, 98]])
    assert tokenizer.batch_decode(batch_tokens) == ["[10, 2]:False", "[11, 2]:False"]


def test_mask_tokenize_single_string_input():
    from open_clip.tokenizer import random_mask_tokenize, simple_mask_tokenize
    tok = SimpleTokenizer()
    # Passing a single string directly should result in a batch of size 1, not iterating over chars
    out_rand = random_mask_tokenize("hello world", 10, 0, 1, tok.encode)
    assert out_rand.shape == (1, 10)
    out_simple = simple_mask_tokenize("hello world", 10, 0, 1, tok.encode)
    assert out_simple.shape == (1, 10)


def test_get_tokenizer_accepts_slash_model_names():
    # create_model resolves 'PE-Core-B/16' to the built-in 'PE-Core-B-16' config, so get_tokenizer must too
    from open_clip import get_tokenizer

    dashed = get_tokenizer('PE-Core-B-16')
    slashed = get_tokenizer('PE-Core-B/16')
    assert dashed.context_length == 32
    assert slashed.context_length == dashed.context_length
    assert torch.equal(slashed("a photo of a cat"), dashed("a photo of a cat"))
