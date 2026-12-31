import json
import importlib
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest
import torch
from huggingface_hub import RepoUrl

import open_clip
from open_clip.push_to_hf_hub import save_config_for_hf, save_for_hf


@pytest.mark.parametrize("token", [None, "hf_offline_test_token"])
@pytest.mark.parametrize("private", [False, True])
def test_push_to_hf_hub_uses_one_token_for_reads_and_upload(monkeypatch, token, private):
    """An explicit upload token also authenticates the preceding repository reads."""
    hf_push = importlib.import_module("open_clip.push_to_hf_hub")
    observed_tokens = {}

    class OfflineTokenizer:
        def save_pretrained(self, save_directory):
            pass

    def authenticate(stage, actual_token):
        observed_tokens[stage] = actual_token
        if actual_token != token:
            raise PermissionError("The repository requires the supplied token")

    def create_repo(repo_id, token=None, **kwargs):
        authenticate("create", token)
        assert kwargs["private"] is private
        return RepoUrl("https://huggingface.co/test-owner/test-model")

    def list_repo_files(repo_id, token=None):
        authenticate("list", token)
        return ["README.md"]

    def get_metadata(url, token=None):
        if private:
            authenticate("metadata", token)
        else:
            observed_tokens["metadata"] = token
        return object()

    def upload_folder(repo_id, folder_path, token=None, **kwargs):
        authenticate("upload", token)
        assert repo_id == "test-owner/test-model"
        folder = Path(folder_path)
        saved = json.loads((folder / hf_push.HF_CONFIG_NAME).read_text())
        assert saved["model_cfg"] == {"embed_dim": 2}
        state = torch.load(folder / hf_push.HF_WEIGHTS_NAME, weights_only=True)
        assert state["weight"].shape == (2, 2)
        assert not (folder / "README.md").exists()
        return "offline-commit"

    monkeypatch.setattr(hf_push, "HFTokenizer", OfflineTokenizer)
    monkeypatch.setattr(hf_push, "create_repo", create_repo)
    monkeypatch.setattr(hf_push, "list_repo_files", list_repo_files)
    monkeypatch.setattr(hf_push, "get_hf_file_metadata", get_metadata)
    monkeypatch.setattr(hf_push, "upload_folder", upload_folder)

    result = hf_push.push_to_hf_hub(
        torch.nn.Linear(2, 2),
        OfflineTokenizer(),
        {"embed_dim": 2},
        repo_id="test-model",
        token=token,
        private=private,
        safe_serialization=False,
    )

    assert result == "offline-commit"
    assert observed_tokens == dict.fromkeys(("create", "list", "metadata", "upload"), token)


def test_save_config_for_hf_writes_image_preprocess_cfg(tmp_path):
    model = SimpleNamespace(
        visual=SimpleNamespace(
            image_mean=(0.1, 0.2, 0.3),
            image_std=(0.4, 0.5, 0.6),
            preprocess_cfg={
                "interpolation": "bicubic",
                "resize_mode": "shortest",
                "size": 224,
            },
        )
    )
    config_path = tmp_path / "open_clip_config.json"

    save_config_for_hf(model, config_path, model_config={"embed_dim": 32})

    saved = json.loads(config_path.read_text())
    assert saved["model_cfg"] == {"embed_dim": 32}
    assert saved["preprocess_cfg"] == {
        "mean": [0.1, 0.2, 0.3],
        "std": [0.4, 0.5, 0.6],
        "interpolation": "bicubic",
        "resize_mode": "shortest",
    }


def test_save_config_for_hf_preserves_file_on_serialization_error(tmp_path):
    model = SimpleNamespace(model_cfg={"vision_cfg": {"act_layer": torch.nn.SiLU}})
    path = tmp_path / "open_clip_config.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(TypeError, match="JSON-compatible model_config"):
        save_config_for_hf(model, path)
    assert path.read_text(encoding="utf-8") == "{}"


def test_save_for_hf_ignores_non_dict_tokenizer_save_result(tmp_path):
    class TupleReturningTokenizer:
        def save_pretrained(self, dest):
            return ("tokenizer_config.json",)

    model = SimpleNamespace(
        visual=SimpleNamespace(
            image_mean=(0.1, 0.2, 0.3),
            image_std=(0.4, 0.5, 0.6),
            preprocess_cfg={},
        )
    )
    model_config = {
        "embed_dim": 32,
        "vision_cfg": {},
        "text_cfg": {"context_length": 77},
    }

    save_for_hf(model, TupleReturningTokenizer(), model_config, tmp_path, skip_weights=True)

    saved = json.loads((tmp_path / "open_clip_config.json").read_text())
    assert saved["model_cfg"] == model_config


def test_save_config_for_hf_allows_audio_model_without_visual(tmp_path):
    model = SimpleNamespace(audio=SimpleNamespace(cfg=SimpleNamespace(model_type="naflexvit")))
    model_config = {
        "embed_dim": 32,
        "audio_cfg": {"model_type": "naflexvit"},
        "text_cfg": {"context_length": 77},
    }
    config_path = tmp_path / "open_clip_config.json"

    save_config_for_hf(model, config_path, model_config=model_config)

    saved = json.loads(config_path.read_text())
    assert saved == {"model_cfg": model_config}


def test_save_for_hf_tiktoken_does_not_write_hf_clip_tokenizer_files(tmp_path):
    pytest.importorskip("tiktoken")
    from open_clip.tokenizer import TikTokenTokenizer

    model = SimpleNamespace(audio=SimpleNamespace(cfg=SimpleNamespace(model_type="naflexvit")))
    model_config = {
        "embed_dim": 32,
        "audio_cfg": {"model_type": "naflexvit"},
        "text_cfg": {
            "context_length": 16,
            "tokenizer_type": "tiktoken",
            "tiktoken_name": "r50k_base",
        },
    }
    tokenizer = TikTokenTokenizer(encoding_name="r50k_base", context_length=16)

    model.model_cfg = model_config
    save_for_hf(model, tokenizer, save_directory=tmp_path, skip_weights=True)
    assert "tiktoken_bpe_path" not in model.model_cfg["text_cfg"]

    saved = json.loads((tmp_path / "open_clip_config.json").read_text())
    saved_text_cfg = saved["model_cfg"]["text_cfg"]
    assert saved_text_cfg["tokenizer_type"] == "tiktoken"
    assert saved_text_cfg["tiktoken_name"] == "r50k_base"
    assert saved_text_cfg["tiktoken_bpe_path"] == "open_clip_tiktoken/r50k_base.tiktoken"
    assert saved_text_cfg["tiktoken_config_path"] == "open_clip_tiktoken/r50k_base.json"
    assert (tmp_path / saved_text_cfg["tiktoken_bpe_path"]).is_file()
    assert (tmp_path / saved_text_cfg["tiktoken_config_path"]).is_file()
    assert not (tmp_path / "tokenizer_config.json").exists()
    assert not (tmp_path / "vocab.json").exists()
    assert not (tmp_path / "merges.txt").exists()


def test_tiktoken_gapped_vocab_export_round_trips(tmp_path):
    pytest.importorskip("tiktoken")
    from open_clip.tokenizer import TikTokenTokenizer

    tokenizer = TikTokenTokenizer(encoding_name="cl100k_base", context_length=16)
    assets = tokenizer.save_pretrained(tmp_path)
    bpe_path = tmp_path / assets["tiktoken_bpe_path"]
    config_path = tmp_path / assets["tiktoken_config_path"]
    config = json.loads(config_path.read_text())

    assert "explicit_n_vocab" not in config

    # Old exports wrote enc.n_vocab here, which is invalid for gapped tiktoken vocabs; the mismatched
    # value must be ignored with a warning rather than tripping tiktoken's count assertion.
    config["explicit_n_vocab"] = tokenizer.enc.n_vocab
    config_path.write_text(json.dumps(config))
    with pytest.warns(UserWarning, match="explicit_n_vocab"):
        reloaded = TikTokenTokenizer(
            encoding_name="cl100k_base",
            context_length=16,
            bpe_path=bpe_path,
            encoding_config_path=config_path,
        )

    assert reloaded.enc.n_vocab == tokenizer.enc.n_vocab
    assert reloaded.eot_token_id == tokenizer.eot_token_id
    assert reloaded("hello", context_length=8).shape == (1, 8)


def test_tiktoken_synthetic_gapped_vocab_round_trips_offline(tmp_path, monkeypatch):
    pytest.importorskip("tiktoken")
    import tiktoken
    from open_clip.tokenizer import TikTokenTokenizer

    # Tiny hand-built encoding with a gap between the top merge rank and the special token id (ids 3-9
    # unused), mirroring cl100k_base/o200k_base structure without downloading a real vocab.
    gapped_enc = tiktoken.Encoding(
        "tiny_gapped",
        pat_str=r"\S+|\s+",
        mergeable_ranks={b"a": 0, b"b": 1, b"ab": 2},
        special_tokens={"<|endoftext|>": 10},
    )
    monkeypatch.setattr(tiktoken, "get_encoding", lambda name: gapped_enc)
    tokenizer = TikTokenTokenizer(encoding_name="tiny_gapped", context_length=16)
    assert tokenizer.enc.n_vocab == 11
    assert tokenizer.eot_token_id == 11

    assets = tokenizer.save_pretrained(tmp_path)
    config = json.loads((tmp_path / assets["tiktoken_config_path"]).read_text())
    assert "explicit_n_vocab" not in config

    monkeypatch.setattr(tiktoken, "get_encoding", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError))
    reloaded = TikTokenTokenizer(
        encoding_name="tiny_gapped",
        context_length=16,
        bpe_path=tmp_path / assets["tiktoken_bpe_path"],
        encoding_config_path=tmp_path / assets["tiktoken_config_path"],
    )

    assert reloaded.enc.n_vocab == tokenizer.enc.n_vocab
    assert reloaded.eot_token_id == tokenizer.eot_token_id
    assert reloaded.pad_token_id == tokenizer.pad_token_id
    assert reloaded.encode("abab") == tokenizer.encode("abab")
    assert reloaded("abab", context_length=8).shape == (1, 8)
    # decode contract survives the bpe_path reload: control ids render, body round-trips, pad fill is cut at eos
    model_tokens = reloaded("abab", context_length=8)[0]
    assert reloaded.decode(model_tokens) == tokenizer.decode(model_tokens) == "<|bos|>abab<|eos|>"
    assert reloaded.decode(model_tokens, skip_special_tokens=True) == "abab"


def test_local_dir_tiktoken_uses_exported_asset(tmp_path, monkeypatch):
    pytest.importorskip("tiktoken")
    from open_clip.tokenizer import TikTokenTokenizer

    model = SimpleNamespace(audio=SimpleNamespace(cfg=SimpleNamespace(model_type="naflexvit")))
    model_config = {
        "embed_dim": 32,
        "audio_cfg": {"model_type": "naflexvit"},
        "text_cfg": {
            "context_length": 16,
            "tokenizer_type": "tiktoken",
            "tiktoken_name": "r50k_base",
        },
    }
    save_for_hf(
        model,
        TikTokenTokenizer(encoding_name="r50k_base", context_length=16),
        model_config,
        tmp_path,
        skip_weights=True,
    )

    import tiktoken

    monkeypatch.setattr(tiktoken, "get_encoding", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError))
    tokenizer = open_clip.get_tokenizer(f"local-dir:{tmp_path}")

    assert type(tokenizer).__name__ == "TikTokenTokenizer"
    assert tokenizer("hello", context_length=8).shape == (1, 8)


def test_local_dir_tiktoken_asset_paths_are_valid_model_cfg_fields(tmp_path, monkeypatch):
    pytest.importorskip("tiktoken")
    from open_clip.tokenizer import TikTokenTokenizer

    model = SimpleNamespace(audio=SimpleNamespace(cfg=SimpleNamespace(model_type="naflexvit")))
    model_config = {
        "embed_dim": 32,
        "audio_cfg": {"model_type": "naflexvit"},
        "text_cfg": {
            "context_length": 16,
            "tokenizer_type": "tiktoken",
            "tiktoken_name": "r50k_base",
        },
    }
    save_for_hf(
        model,
        TikTokenTokenizer(encoding_name="r50k_base", context_length=16),
        model_config,
        tmp_path,
        skip_weights=True,
    )
    resolved_model_cfg = open_clip.get_model_config(f"local-dir:{tmp_path}")
    assert resolved_model_cfg["text_cfg"]["tiktoken_bpe_path"] == "open_clip_tiktoken/r50k_base.tiktoken"
    assert resolved_model_cfg["text_cfg"]["tiktoken_config_path"] == "open_clip_tiktoken/r50k_base.json"
    # GenLIP and GenLAP use a separate text config with the same tokenizer assets.
    from open_clip.naflex_genlip_model import NaFlexGenLipTextCfg
    NaFlexGenLipTextCfg(**resolved_model_cfg["text_cfg"])
    open_clip.create_model(f"local-dir:{tmp_path}", load_weights=False)

    import tiktoken

    monkeypatch.setattr(tiktoken, "get_encoding", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError))
    tokenizer = open_clip.get_tokenizer(f"local-dir:{tmp_path}")

    assert type(tokenizer).__name__ == "TikTokenTokenizer"
    assert tokenizer("hello", context_length=8).shape == (1, 8)


def test_hf_hub_tiktoken_uses_exported_asset(tmp_path, monkeypatch):
    pytest.importorskip("tiktoken")
    from open_clip.tokenizer import TikTokenTokenizer
    import open_clip.factory as factory

    model = SimpleNamespace(audio=SimpleNamespace(cfg=SimpleNamespace(model_type="naflexvit")))
    model_config = {
        "embed_dim": 32,
        "audio_cfg": {"model_type": "naflexvit"},
        "text_cfg": {
            "context_length": 16,
            "tokenizer_type": "tiktoken",
            "tiktoken_name": "r50k_base",
        },
    }
    save_for_hf(
        model,
        TikTokenTokenizer(encoding_name="r50k_base", context_length=16),
        model_config,
        tmp_path,
        skip_weights=True,
    )
    hf_config = json.loads((tmp_path / "open_clip_config.json").read_text())

    monkeypatch.setattr(factory, "_get_hf_config", lambda model_id, cache_dir=None: hf_config)
    monkeypatch.setattr(
        factory,
        "download_pretrained_from_hf",
        lambda model_id, filename=None, cache_dir=None: str(tmp_path / filename),
    )

    import tiktoken

    monkeypatch.setattr(tiktoken, "get_encoding", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError))
    tokenizer = open_clip.get_tokenizer("hf-hub:rwightman/foo")

    assert type(tokenizer).__name__ == "TikTokenTokenizer"
    assert tokenizer("hello", context_length=8).shape == (1, 8)


@pytest.mark.parametrize('repo_id', ['foo', 'rwightman/foo'])
def test_push_to_hf_hub_tiktoken_deletes_stale_hf_tokenizer_files(monkeypatch, repo_id):
    pytest.importorskip("tiktoken")
    hf_push = importlib.import_module("open_clip.push_to_hf_hub")
    from open_clip.tokenizer import TikTokenTokenizer

    class FailHFTokenizer:
        def __init__(self, *args, **kwargs):
            raise AssertionError("tiktoken push must not substitute an HF CLIP tokenizer")

    captured = {}

    def fake_save_for_hf(model, tokenizer, model_config, save_directory, safe_serialization):
        captured["tokenizer"] = tokenizer
        captured["model_config"] = model_config

    def fake_upload_folder(**kwargs):
        captured["upload_kwargs"] = kwargs
        return kwargs

    def fake_create_repo(value, **kwargs):
        captured["requested_repo_id"] = value
        return RepoUrl("https://huggingface.co/rwightman/foo")

    monkeypatch.setattr(hf_push, "HFTokenizer", FailHFTokenizer)
    monkeypatch.setattr(hf_push, "create_repo", fake_create_repo)
    monkeypatch.setattr(hf_push, "list_repo_files", lambda repo_id, **kwargs: [])
    monkeypatch.setattr(hf_push, "get_hf_file_metadata", lambda *args, **kwargs: object())
    monkeypatch.setattr(hf_push, "save_for_hf", fake_save_for_hf)
    monkeypatch.setattr(hf_push, "upload_folder", fake_upload_folder)

    model = SimpleNamespace(audio=SimpleNamespace(cfg=SimpleNamespace(model_type="naflexvit")))
    tokenizer = TikTokenTokenizer(encoding_name="r50k_base", context_length=16)
    model_config = {
        "embed_dim": 32,
        "audio_cfg": {"model_type": "naflexvit"},
        "text_cfg": {
            "context_length": 16,
            "tokenizer_type": "tiktoken",
            "tiktoken_name": "r50k_base",
        },
    }

    model.model_cfg = model_config
    hf_push.push_to_hf_hub(model, tokenizer, repo_id=repo_id)

    assert captured["requested_repo_id"] == repo_id
    assert captured["upload_kwargs"]["repo_id"] == "rwightman/foo"
    assert captured["tokenizer"] is tokenizer
    assert captured["model_config"] is model_config
    delete_patterns = captured["upload_kwargs"]["delete_patterns"]
    assert "tokenizer_config.json" in delete_patterns
    assert "vocab.json" in delete_patterns
    assert "merges.txt" in delete_patterns


def test_model_config_copies_containers_without_deepcopying_custom_kwargs():
    vision = dict(image_size=32, layers=1, width=64, patch_size=8, norm_kwargs=MappingProxyType({"eps": 1e-5}))
    text = dict(context_length=8, vocab_size=64, width=64, heads=2, layers=1, norm_kwargs={"eps": 1e-5})
    model = open_clip.create_model("ViT-S-32", vision_cfg=vision, text_cfg=text)
    text["norm_kwargs"]["eps"] = 1e-3
    assert model.model_cfg["text_cfg"]["norm_kwargs"]["eps"] == 1e-5


@pytest.mark.parametrize("use_timm", [False, True])
def test_push_pretrained_round_trips_resolved_config(monkeypatch, tmp_path, use_timm):
    hf_push = importlib.import_module("open_clip.push_to_hf_hub")
    name = "test-push-overrides"
    if use_timm:
        if not hasattr(pytest.importorskip("timm").models, "get_model_args"):
            pytest.skip("timm does not record resize arguments")
        vision = dict(image_size=32, timm_model_name="vit_tiny_patch16_224",
                      timm_model_kwargs=dict(img_size=32, depth=1, embed_dim=64, num_heads=2))
    else:
        vision = dict(image_size=32, layers=1, width=64, patch_size=8)
    monkeypatch.setitem(open_clip.factory._MODEL_CONFIGS, name, {
        "embed_dim": 32,
        "vision_cfg": vision,
        "text_cfg": {"context_length": 77, "vocab_size": 64, "width": 64, "heads": 2, "layers": 1},
    })
    checkpoint = tmp_path / "trained.pt"
    torch.save(open_clip.create_model(name).state_dict(), checkpoint)

    saved_dir = tmp_path / "saved"

    def save_locally(model, tokenizer, model_config, repo_id, **kwargs):
        assert tokenizer.context_length == 32
        save_for_hf(model, tokenizer, model_config, repo_id, safe_serialization=False)

    monkeypatch.setattr(hf_push, "push_to_hf_hub", save_locally)
    overrides = dict(force_custom_text=True, force_quick_gelu=True, force_image_size=64,
                     force_context_length=32, force_patch_dropout=0.25)
    hf_push.push_pretrained_to_hf_hub(name, str(checkpoint), str(saved_dir), **overrides)
    model = open_clip.create_model(name, pretrained=str(checkpoint), **overrides).eval()
    reloaded = open_clip.create_model(f"local-dir:{saved_dir}", require_pretrained=True).eval()
    assert reloaded.model_cfg == json.loads(json.dumps(model.model_cfg))
    assert reloaded.model_cfg["quick_gelu"] and reloaded.model_cfg["custom_text"]
    assert reloaded.model_cfg["vision_cfg"]["patch_dropout"] == 0.25

    image, text = torch.randn(1, 3, 64, 64), torch.randint(0, 64, (1, 32))
    with torch.no_grad():
        torch.testing.assert_close(reloaded.encode_image(image), model.encode_image(image))
        torch.testing.assert_close(reloaded.encode_text(text), model.encode_text(text))
