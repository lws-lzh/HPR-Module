"""Author ChannelTokenFormer (missing version) adapted to the 7-day soil-VWC task.

Author code is used unmodified (loaded from 03_代码/modelRepo/ChannelTokenFormer):
its patch projections, position/channel/global tokens, attention layers, conv
FFN, global tokens and PerPeriodProjectionHead are the author's own modules.

Adaptations, all in this adapter file:
* input grid: dense 1 h axis of length 174 -> hour labels [origin-168, origin+5].
  Weather (5 ch, 1 h) sits at indices 1..168, soil (4 ch, 2 h) at even indices
  2..168, so the 6 h chunk phase is 0 (as the author's chunker expects).  All 84
  soil values (last one at the origin) and all 168 weather hours are used; the
  six padding slots (index 0 and 169..173) are missing flags only, never future
  observations.  29 chunks x 6 h for every channel.
* output head: author head emits pred_len//factor soil steps at the 2 h grid; with
  pred_len=168 the 4 soil channels emit exactly 84 steps (weather outputs are
  ignored).  No interpolation of sparser predictions.
* normalisation: per soil channel on observed points only (the author's built-in
  normaliser would include missing placeholders), output de-normalised after the
  head; the same convention as the frozen iTransformer / HPR arms.
* missingness: the author chunker drops chunks whose samples are all missing and
  reads only ``missing_flag[0]``.  A per-sample batch therefore cannot be fed to
  the author loop directly.  The chunk gather / attention block mask are
  re-implemented as batched tensor code that is element-wise identical to the
  author implementation (checked in the smoke tests); the author's own modules
  still perform the projection, attention and prediction.  This is the
  "per-sample equivalent batching" required by the task.
"""
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import torch
from torch import nn

from hpr_frontend import masked_normalize

REPO = Path(__file__).resolve().parents[1] / 'modelRepo' / 'ChannelTokenFormer'
GRID = 174
N_SOIL, N_WEATHER, N_VARS = 4, 5, 9
N_PATCHES = 29          # 29 chunks of 6 h over 174 h
TOKENS_PER_CHANNEL = N_PATCHES + 1   # 29 patch tokens + 1 global token
SOIL_OFFSET, SOIL_STRIDE = 2, 2
WEATHER_OFFSET, WEATHER_LEN = 1, 168
OUT_STEPS = 84
AUTHOR_PRED_LEN = 168


def _load_author_module():
    """Import models/ChannelTokenFormer_missing.py without editing the repo."""
    generic = ('layers', 'utils')
    saved = {k: v for k, v in sys.modules.items() if k.partition('.')[0] in generic}
    for key in saved:
        sys.modules.pop(key)
    sys.path.insert(0, str(REPO))
    shim = 'reformer_pytorch' not in sys.modules and importlib.util.find_spec('reformer_pytorch') is None
    if shim:
        class UnavailableLSH(nn.Module):
            def __init__(self, *args, **kwargs):
                raise ImportError('Reformer attention is not available in this environment')
        optional = ModuleType('reformer_pytorch')
        optional.LSHSelfAttention = UnavailableLSH
        sys.modules['reformer_pytorch'] = optional
    try:
        spec = importlib.util.spec_from_file_location(
            '_ctf_author_missing', REPO / 'models' / 'ChannelTokenFormer_missing.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if shim:
            sys.modules.pop('reformer_pytorch', None)
        sys.path.pop(0)
        for key in tuple(sys.modules):
            if key.partition('.')[0] in generic:
                sys.modules.pop(key)
        sys.modules.update(saved)


_AUTHOR = _load_author_module()
AuthorModel = _AUTHOR.Model
ORIGINAL_BUILD_MASK = _AUTHOR.EncoderLayer.build_attention_mask


def _fast_build_attention_mask(self, B, n_heads, n_vars, L, num_patches_list,
                               num_global_tokens=1, device='cuda'):
    """Author block mask, vectorised (same values as the author implementation)."""
    starts, row = [], 0
    for n in num_patches_list:
        starts.append(row)
        row += n + num_global_tokens
    if row != L or sum(num_patches_list) + n_vars * num_global_tokens != L:
        raise ValueError('token count mismatch')
    blocked = torch.ones(L, L, dtype=torch.bool, device=device)
    for q, n in enumerate(num_patches_list):
        start = starts[q]
        blocked[start:start + n + num_global_tokens, start:start + n] = False
    if n_vars > 1:
        gidx = torch.tensor([starts[q] + num_patches_list[q] for q in range(n_vars)], device=device)
        eye = torch.eye(n_vars, dtype=torch.bool, device=device)
        for i in range(num_global_tokens):
            gi = gidx + i
            blocked[gi[:, None], gi[None, :]] = eye
    return blocked[None, None].expand(B, n_heads, L, L), [num_global_tokens + n for n in num_patches_list]


class CTFSoil(nn.Module):
    """Author CTF (missing) adapted: past soil + weather -> 84-step 2 h soil forecast."""

    def __init__(self, d_model=64, e_layers=2, n_heads=4, d_ff=128, dropout=0.1,
                 head_token='first'):
        super().__init__()
        if head_token not in ('first', 'global'):
            raise ValueError('head_token must be first|global')
        self.head_token = head_token
        from types import SimpleNamespace
        cfg = SimpleNamespace(
            task_name='long_term_forecast', features='M', seq_len=GRID,
            pred_len=AUTHOR_PRED_LEN, use_norm=0,
            patch_lens=[3] * N_SOIL + [6] * N_WEATHER,
            sampling_periods=[2.0] * N_SOIL + [1.0] * N_WEATHER,
            enc_in=N_VARS, dec_in=N_VARS, c_out=N_SOIL, num_global_tokens=1,
            keep_prob=1.0, d_model=d_model, n_heads=n_heads, e_layers=e_layers,
            d_ff=d_ff, factor=3, dropout=dropout, activation='gelu', batch_size=128)
        self.author = AuthorModel(cfg)
        self.grid, self.out_steps, self.heads = GRID, OUT_STEPS, n_heads
        self.block = TOKENS_PER_CHANNEL

    # ---- input mapping -----------------------------------------------------
    def build_inputs(self, soil, mask, weather):
        if soil.shape[1] != OUT_STEPS or weather.shape[1] != WEATHER_LEN:
            raise ValueError('Expected soil [B,84,4] and weather [B,168,5]')
        mask = mask.bool()
        soil_n, mu, sd = masked_normalize(soil, mask)  # missing points excluded
        b, dev = soil.shape[0], soil.device
        grid = soil.new_zeros(b, GRID, N_VARS)
        flags = torch.zeros(b, GRID, N_VARS, dtype=torch.bool, device=dev)
        s_idx = torch.arange(SOIL_OFFSET, SOIL_OFFSET + SOIL_STRIDE * OUT_STEPS, SOIL_STRIDE, device=dev)
        w_idx = torch.arange(WEATHER_OFFSET, WEATHER_OFFSET + WEATHER_LEN, device=dev)
        grid[:, s_idx, :N_SOIL] = soil_n
        flags[:, s_idx, :N_SOIL] = mask
        grid[:, w_idx, N_SOIL:] = weather
        flags[:, w_idx, N_SOIL:] = True
        return grid, flags, mu, sd

    # ---- author chunk gather, batched --------------------------------------
    def _patches(self, grid, flags):
        """Per channel: [B, 29, patch_len] values and [B, 29] kept-chunk mask."""
        b = grid.shape[0]
        values, kept = [], []
        for v in range(N_VARS):
            patch_len = 3 if v < N_SOIL else 6
            factor = 2 if v < N_SOIL else 1
            idx = (torch.arange(N_PATCHES, device=grid.device)[:, None] * patch_len
                   + torch.arange(patch_len, device=grid.device)[None, :]) * factor
            flat = idx.reshape(-1)
            values.append(grid[:, flat, v].reshape(b, N_PATCHES, patch_len))
            seen = flags[:, flat, v].reshape(b, N_PATCHES, patch_len)
            kept.append(seen.any(-1))
        return values, kept

    def _embed(self, grid, flags):
        """Author tokens in a fixed 30-slot-per-channel layout (padded, masked later)."""
        b = grid.shape[0]
        values, kept = self._patches(grid, flags)
        counts_raw = torch.stack([k.sum(-1) for k in kept], dim=-1)          # [B,9]
        counts = counts_raw.clamp_min(1)
        pos = torch.arange(N_PATCHES, device=grid.device)[None, :]
        blocks = []
        for v in range(N_VARS):
            order = torch.argsort(~kept[v], dim=-1, stable=True)             # kept first, original order
            patch = torch.gather(values[v], 1, order[..., None].expand(-1, -1, values[v].shape[-1]))
            patch = patch * (pos < counts_raw[:, v:v + 1])[..., None]        # zero padded slots (all-zero if channel missing)
            token = self._proj(v, patch)
            token = token + self._pos(token)
            glob = self._global_tokens().repeat(b, 1, 1)
            token = torch.cat([token, glob], dim=1)                          # [B, 30, d]
            token = token + self._channel_emb(v)
            blocks.append(token)
        return torch.cat(blocks, dim=1), counts                       # [B, 9*30, d], [B,9]

    def _proj(self, v, patch):
        emb = self.author.channel_wise_patch_embedding
        return emb.embedding_dict[emb.var_to_key[v]](patch)

    def _pos(self, token):
        return self.author.channel_wise_patch_embedding.position_embedding(token)

    def _global_tokens(self):
        return self.author.channel_wise_patch_embedding.glb_tokens

    def _channel_emb(self, v):
        return self.author.channel_wise_patch_embedding.channel_embedding.embedding.weight[v]

    # ---- per-sample attention block mask -----------------------------------
    def _block_mask(self, counts):
        b, dev = counts.shape[0], counts.device
        total = N_VARS * TOKENS_PER_CHANNEL
        blocked = torch.ones(b, total, total, dtype=torch.bool, device=dev)
        pos = torch.arange(TOKENS_PER_CHANNEL, device=dev)
        for q in range(N_VARS):
            r0 = q * TOKENS_PER_CHANNEL
            blocked[:, r0:r0 + TOKENS_PER_CHANNEL, r0:r0 + TOKENS_PER_CHANNEL] = \
                pos[None, None, :] >= counts[:, q, None, None]
        gpos = torch.arange(N_VARS, device=dev) * TOKENS_PER_CHANNEL + N_PATCHES
        eye = torch.eye(N_VARS, dtype=torch.bool, device=dev)
        blocked[:, gpos[:, None], gpos[None, :]] = eye
        return blocked[:, None].expand(b, self.heads, total, total)

    # ---- batched author encoder (author modules, per-sample mask) ----------
    def _encode(self, tokens, mask):
        x = tokens
        for layer in self.author.encoder.layers:
            attn, _ = layer.self_attention(x, x, x, attn_mask=mask)
            x = layer.norm1(x + attn)
            y = layer.dropout(layer.activation(layer.conv1(x.transpose(-1, 1))))
            y = layer.dropout(layer.conv2(y).transpose(-1, 1))
            x = layer.norm2(x + y)
        return self.author.encoder.norm(x)

    def _head(self, encoded):
        # author Model.forecast_multi feeds the head with enc_out[:, sum(num_tokens[:i])],
        # i.e. the first (kept) patch token of each channel block, not the global token.
        if self.head_token == 'global':
            pick = torch.arange(N_VARS, device=encoded.device) * TOKENS_PER_CHANNEL + N_PATCHES
        else:
            pick = torch.arange(N_VARS, device=encoded.device) * TOKENS_PER_CHANNEL
        out = self.author.head(encoded[:, pick, :], N_VARS, num_global_tokens=1)   # [B, 168, 9]
        return out[:, :OUT_STEPS, :N_SOIL]

    def forward(self, soil, mask, weather, depth=None):
        grid, flags, mu, sd = self.build_inputs(soil, mask, weather)
        tokens, counts = self._embed(grid, flags)
        encoded = self._encode(tokens, self._block_mask(counts))
        pred_n = self._head(encoded)
        return pred_n * sd + mu[:, :, :]

    # ---- slow reference path (per-sample author call) for equivalence tests --
    def forward_reference(self, soil, mask, weather, depth=None):
        grid, flags, mu, sd = self.build_inputs(soil, mask, weather)
        b = grid.shape[0]
        keys = flags.reshape(b, -1).to(torch.uint8)
        _, inverse = torch.unique(keys, dim=0, return_inverse=True)
        pieces = [None] * b
        for g in range(int(inverse.max()) + 1):
            sel = (inverse == g).nonzero(as_tuple=False).squeeze(1)
            out = self.author(grid[sel], None, None, None, flags[sel])
            for j, i in enumerate(sel.tolist()):
                pieces[i] = out[j, :OUT_STEPS, :N_SOIL]
        pred_n = torch.stack(pieces, dim=0)
        return pred_n * sd + mu[:, :, :]
