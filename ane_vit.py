"""
ANE-optimized re-implementation of HaMeR's ViT-H backbone, following Apple's
"Deploying Transformers on the Apple Neural Engine" principles:

  * data format (B, C, 1, S) — embedding dim on the channel axis
  * every nn.Linear -> nn.Conv2d (1x1)
  * LayerNorm over the channel axis
  * multi-head attention split into per-head chunks (better L2 residency)

`build_ane_vit_from(orig_vit)` ports the pretrained weights from the stock
`hamer.models.backbones.vit.ViT` so the output is numerically equivalent, but
in a layout the Neural Engine executes more efficiently.

Input/output are kept identical to the original backbone:
    input : (B, 3, 256, 192)   output: (B, 1280, 16, 12)
"""
import torch
import torch.nn as nn


class LayerNormANE(nn.Module):
    """LayerNorm over the channel axis (dim=1) of a (B, C, 1, S) tensor.
    Matches nn.LayerNorm(C, eps) numerics (population variance)."""

    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        w = self.weight.view(1, -1, 1, 1)
        b = self.bias.view(1, -1, 1, 1)
        return x * w + b


class AneAttention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=qkv_bias)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):  # x: (B, C, 1, S)
        B = x.shape[0]
        S = x.shape[3]
        hd = self.head_dim
        qkv = self.qkv(x)                       # (B, 3C, 1, S)
        q, k, v = qkv.split(self.num_heads * hd, dim=1)
        mh_q = q.split(hd, dim=1)               # per-head: (B, hd, 1, S)
        mh_k = k.split(hd, dim=1)
        mh_v = v.split(hd, dim=1)
        heads = []
        for qi, ki, vi in zip(mh_q, mh_k, mh_v):
            q2 = qi.reshape(B, hd, S)           # (B, hd, S)
            k2 = ki.reshape(B, hd, S)
            v2 = vi.reshape(B, hd, S)
            scores = (q2.transpose(1, 2) @ k2) * self.scale   # (B, S, S)
            attn = scores.softmax(dim=-1)
            o2 = v2 @ attn.transpose(1, 2)      # (B, hd, S)
            heads.append(o2.reshape(B, hd, 1, S))
        x = torch.cat(heads, dim=1)            # (B, C, 1, S)
        return self.proj(x)


class AneMlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Conv2d(dim, hidden, 1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden, dim, 1)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class AneBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = LayerNormANE(dim)
        self.attn = AneAttention(dim, num_heads)
        self.norm2 = LayerNormANE(dim)
        self.mlp = AneMlp(dim, int(dim * mlp_ratio))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class AneViT(nn.Module):
    def __init__(self, img_size=(256, 192), patch_size=16, in_chans=3,
                 embed_dim=1280, depth=32, num_heads=16, mlp_ratio=4.0):
        super().__init__()
        self.embed_dim = embed_dim
        # PatchEmbed conv: identical to the original (stride 16, padding 2 for ratio=1)
        self.patch_proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size,
                                    stride=patch_size, padding=2)
        # token grid for img 256x192: Hp=16, Wp=12 -> S=192
        self.Hp = 16
        self.Wp = 12
        self.register_buffer("pos_main", torch.zeros(1, embed_dim, 1, self.Hp * self.Wp))
        self.register_buffer("pos_cls", torch.zeros(1, embed_dim, 1, 1))
        self.blocks = nn.ModuleList(
            [AneBlock(embed_dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.last_norm = LayerNormANE(embed_dim)

    def forward(self, x):                       # x: (B, 3, 256, 192)
        B = x.shape[0]
        x = self.patch_proj(x)                  # (B, C, Hp, Wp)
        x = x.reshape(B, self.embed_dim, 1, self.Hp * self.Wp)   # (B, C, 1, S)
        x = x + self.pos_main + self.pos_cls
        for blk in self.blocks:
            x = blk(x)
        x = self.last_norm(x)
        return x.reshape(B, self.embed_dim, self.Hp, self.Wp)    # drop-in output


@torch.no_grad()
def build_ane_vit_from(orig):
    """Construct an AneViT and copy weights from a stock ViT (hamer ...vit.ViT)."""
    ane = AneViT()
    ane.eval()

    # patch embed conv (same shape)
    ane.patch_proj.weight.copy_(orig.patch_embed.proj.weight)
    ane.patch_proj.bias.copy_(orig.patch_embed.proj.bias)

    # positional embeddings -> (B,C,1,S) layout
    pe = orig.pos_embed                          # (1, N+1, C)
    pos_main = pe[:, 1:].permute(0, 2, 1).reshape(1, ane.embed_dim, 1, -1)
    pos_cls = pe[:, :1].permute(0, 2, 1).reshape(1, ane.embed_dim, 1, 1)
    ane.pos_main.copy_(pos_main)
    ane.pos_cls.copy_(pos_cls)

    def copy_ln(dst, src):
        dst.weight.copy_(src.weight)
        dst.bias.copy_(src.bias)

    def lin_to_conv(conv, lin):
        conv.weight.copy_(lin.weight.reshape(lin.weight.shape[0], lin.weight.shape[1], 1, 1))
        conv.bias.copy_(lin.bias)

    for ab, ob in zip(ane.blocks, orig.blocks):
        copy_ln(ab.norm1, ob.norm1)
        lin_to_conv(ab.attn.qkv, ob.attn.qkv)
        lin_to_conv(ab.attn.proj, ob.attn.proj)
        copy_ln(ab.norm2, ob.norm2)
        lin_to_conv(ab.mlp.fc1, ob.mlp.fc1)
        lin_to_conv(ab.mlp.fc2, ob.mlp.fc2)

    copy_ln(ane.last_norm, orig.last_norm)
    return ane
