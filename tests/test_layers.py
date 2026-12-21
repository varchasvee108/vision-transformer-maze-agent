import torch

from core.config import Config
from models.layers import PatchEmbedding, PositionEmbedding, TransformerBlock
from models.model import MazeTransformer


def test_patch_embedding():
    out = PatchEmbedding(img_size=132, patch_size=12, in_channels=3, embd_dim=64)(torch.randn(2, 3, 132, 132))
    assert out.shape == (2, 121, 64)


def test_pos_embd():
    pos = PositionEmbedding(num_patches=121, n_embd=32, grid_size=11)
    out = pos(torch.zeros(2, 122, 32))
    assert out.shape == (2, 122, 32)
    assert not torch.allclose(out[0, 1], out[0, 2])


def test_transformer_block_attention_paths_agree():
    block = TransformerBlock(64, 4).eval()
    x = torch.randn(2, 122, 64)
    fused = block(x)
    explicit, attn = block(x, return_attn=True)
    assert attn.shape == (2, 122, 122)
    assert torch.allclose(fused, explicit, atol=1e-5)
    assert torch.allclose(attn.sum(-1), torch.ones(2, 122), atol=1e-5)


def test_maze_transformer_outputs():
    config = Config.load("config/base.toml", ["model.num_layers=2", "model.n_embd=64", "model.num_heads=4"])
    model = MazeTransformer(config).eval()
    x = torch.randint(0, 256, (3, 3, 132, 132), dtype=torch.uint8)
    assert model(x).shape == (3, 4)
    logits, attn, policy = model(x, return_attn=True, return_policy=True)
    assert len(attn) == 2 and policy.shape == (3, 4, 11, 11)


def test_hparams_are_plain_dict():
    config = Config.load("config/base.toml", ["model.num_layers=1", "model.n_embd=32", "model.num_heads=4"])
    model = MazeTransformer(config)
    assert isinstance(model.hparams["config"], dict)
    assert Config.from_dict(model.hparams["config"]) == config
