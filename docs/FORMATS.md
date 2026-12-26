# Contract files (Python ↔ Blood)

Python and Blood never share code. They only meet at these files, all written by
`python -m tinylm.cli export` into `models/<model>/export/`:

## tokenizer.json

```json
{
  "format_version": 1,
  "type": "byte_level_bpe",
  "pretokenizer": "gpt2",
  "vocab_size": 8192,
  "num_merges": 7936,
  "merges": [[a, b], ...],          // in rank order; token id = 256 + rank
  "tokens_b64": ["...", ...]        // debug only; Blood ignores this
}
```

- Ids `0..255` are the raw bytes `0x00..0xFF`.
- Merge `i` joins token `a` and token `b` into token `256 + i`.
- Blood rebuilds every token's bytes from `merges` alone, then decodes ids by
  concatenating those bytes.
- Encoding uses GPT-2 style pretokenization, then applies merges by rank inside
  each fragment. Blood implements the ASCII subset of that pretokenizer exactly;
  non-ASCII bytes are treated as punctuation (a known limitation for prompts).

## manifest.json

```json
{
  "format_version": 1,
  "model": {
    "name": "tinylm-30m", "vocab_size": 8192, "context_length": 256,
    "n_layers": 8, "d_model": 512, "n_heads": 8, "head_dim": 64,
    "ffn_hidden": 2048, "tie_embeddings": true,
    "layernorm_eps": 1e-5, "activation": "gelu_tanh",
    "positional": "learned", "head_bias": false
  },
  "dtype": "f32",
  "byte_order": "little",
  "total_elements": 29545472,
  "total_bytes": 118181888,
  "tensors": [
    {"name": "wte.weight", "shape": [8192, 512], "offset": 0, "n_elements": 4194304},
    ...
  ],
  "tokenizer": "tokenizer.json"
}
```

Blood reads sizes, layer count, head count, epsilon and tensor offsets from the
manifest. It never hardcodes a model size, so 1M, 17M and 30M exports all run
with the same binary.

## model.bin

Flat little-endian `f32` arrays, concatenated at the byte offsets listed in the
manifest, in PyTorch state-dict order. Tied output head weights are not
duplicated: the head is `x @ wte.weight^T`, matching `F.linear(x, wte.weight)`.

Tensor names per block `l`:

```
wte.weight, wpe.weight,
blocks.{l}.ln1.weight, blocks.{l}.ln1.bias,
blocks.{l}.attn.qkv.weight, blocks.{l}.attn.qkv.bias,
blocks.{l}.attn.proj.weight, blocks.{l}.attn.proj.bias,
blocks.{l}.ln2.weight, blocks.{l}.ln2.bias,
blocks.{l}.mlp.fc1.weight, blocks.{l}.mlp.fc1.bias,
blocks.{l}.mlp.fc2.weight, blocks.{l}.mlp.fc2.bias,
ln_f.weight, ln_f.bias
```

QKV layout is `[q | k | v]` concatenated along the output dimension, with each
projection split into `n_heads` heads of width `head_dim`.

## Data files (Python only)

- `models/<model>/tokenizer.json` — trained tokenizer for that model.
- `data/processed/tinylm-30m/tokens.bin` — little-endian `uint16` token ids.
- `data/processed/tinylm-30m/split.json` — chunk count, chunk length
  (`context_length + 1`), and which chunk indices are validation.
