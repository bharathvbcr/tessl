# tessl_torch

> **ABI 14 (owner decision D5):** Whole-model Qwen3.5 training (`Qwen35.train_step`,
> `train_step_ragged`, `train_forward`, `train_backward`, `train_discard`, `hidden`,
> `grads`, `grad_sq_norm`, `adamw_*`, `chunk_gated_delta_rule`, and
> `patch_transformers_qwen3_5`) retired to `ojas` (`TapeStepProvider` in `ojas-model`
> over `ojas-metal`). `tessl_torch` exposes `cross_entropy`, `cross_entropy_rows`,
> `clip_coef`, `Qwen35` checkpoint/parameter I/O, and `EmbedGemma2`.

torch bindings for tessl's Metal kernels, loaded with `ctypes` from the C ABI
in [`src/capi.rs`](../src/capi.rs) (`libtessl.dylib`). Authoritative C ABI
documentation lives in rustdoc (`cargo doc --no-deps`, modules `tessl::capi`
and `tessl::capi_embedgemma2`). Nothing beyond torch and the standard library
is needed.

<!-- BEGIN GENERATED: capi-abi-surface -->
## C ABI Surface (`TESSL_ABI_VERSION = 14`)

Exported from [`src/capi.rs`](../src/capi.rs):

- `tessl_abi_version`
- `tessl_clip_coef`
- `tessl_runtime_poisoned`
- `tessl_runtime_new`
- `tessl_runtime_free`
- `tessl_synchronize`
- `tessl_runtime_set_async_encode`
- `tessl_mtl_buffer_length`
- `tessl_cross_entropy_rows`
- `tessl_qwen35_load`
- `tessl_qwen35_free`
- `tessl_qwen35_param_count`
- `tessl_qwen35_param_info`
- `tessl_qwen35_copy`
- `tessl_qwen35_read_parameter_host`
- `tessl_qwen35_write_parameter_host`
- `tessl_qwen35_describe`
<!-- END GENERATED: capi-abi-surface -->

## Vocabulary-chunked cross-entropy

```python
import sys
sys.path.insert(0, "python")
import tessl_torch

# hidden: [B, T, H] on mps (f32 or bf16), weight: [V, H] (the tied embedding)
loss = tessl_torch.cross_entropy(hidden[:, :-1], weight, targets, mask)
loss.backward()
```

`cross_entropy` computes `F.cross_entropy(hidden[mask] @ weight.T, targets[mask])`
without materializing `[T, V]` logits: tessl gathers the supervised rows and
walks the vocabulary in chunks (`chunk=`, default 4096 columns). The weight
gradient is accumulated in f32 and cast to the weight's dtype once. Slices
along the leading dimensions (such as `hidden[:, :-1]`) and tensors at a
storage offset are read in place; other strided layouts are copied contiguous
first. An empty mask is an error.

`tessl_torch.clip_coef(total_norm, max_norm)` exposes the deterministic Rust
gradient-clipping scale factor (`tessl_clip_coef`).

## Qwen3.5 checkpoint and parameter I/O (`tessl_torch.Qwen35`)

In ABI 14, `tessl_torch.Qwen35` loads a Qwen3.5 checkpoint onto Metal and
provides parameter inspection and read/write (`describe`, `shapes`,
`parameters`, `load_parameters`, `read_parameter`, `write_parameter`, `close`):

```python
import tessl_torch

with tessl_torch.Qwen35("model.safetensors", "config.json") as model:
    print(model.describe())
    shapes = model.shapes()
    norm_w = model.read_parameter("norm.weight")
    model.write_parameter("norm.weight", norm_w)

    params = model.parameters()        # f32 copy on MPS, transformers names
    model.load_parameters(params)      # validated write-back to tessl
```

- Names follow transformers' layout below the text tower
  (`layers.3.mlp.gate_proj.weight`). Linear weights are returned as transposed
  views because tessl stores `[in, out]`.
- `read_parameter(name)` and `write_parameter(name, value)` move a single
  parameter on the host (`tessl_qwen35_read_parameter_host` /
  `tessl_qwen35_write_parameter_host`) with no whole-model GPU copy.
- `parameters()` and `load_parameters(params)` transfer the full parameter
  table on the GPU; `load_parameters` validates every entry before writing any.

## Embedding text and media with EmbeddingGemma 2

`tessl_torch.embedgemma2.EmbedGemma2` runs `tessl::embedgemma2`'s text encoder
on a local `google/embeddinggemma-2` snapshot directory. It reads no torch
tensor: ids go in as Python ints, embeddings come back as a float32 numpy
array, rows L2-normalized.

```python
from tessl_torch.embedgemma2 import EmbedGemma2

model = EmbedGemma2.from_pretrained(snapshot_dir)
emb = model.encode([[2, 4521, 1], [2, 17, 99, 1]], truncate_dim=256)  # ids of your own
emb = model.encode_texts(["how do I ...?"], prompt_name="query")      # tokenized in Rust
ids = model.tokenize(["how do I ...?"], prompt_name="query")
text = model.decode(ids[0])
```

For a multimodal handle (`from_pretrained(snapshot_dir, multimodal=True)`),
image, audio, and video preprocessing runs in Rust:

```python
emb = model.embed_images([rgb_uint8_hwc])                    # [H, W, 1..4] uint8 arrays
emb = model.embed_audio([pcm_float32], sampling_rate=16000)  # mono PCM in [-1, 1]
emb = model.embed_video(frames_uint8_thwc, fps=24.0, timestamps=True)
emb = model.media([{"ids": ids, "images": [rgb], "audio": [pcm], "videos": [(frames, fps)]}])
```

Media can also be files or encoded bytes, decoded by system codecs (ImageIO,
AudioToolbox, AVFoundation):

```python
emb = model.embed_image_files(["cat.png", "dog.jpg"])        # paths: str or os.PathLike
emb = model.embed_image_bytes([png_bytes])                   # whole encoded files in memory
emb = model.embed_audio_files("clip.wav")                    # and embed_audio_bytes
emb = model.embed_video_files("clip.mp4", timestamps=True)   # and embed_video_bytes(data, extension="mov")
emb = model.media([{"segments": ["a photo of", {"image": "cat.png"}, "on a table"]}])
model.image_soft_token_count([(480, 640)])                   # placeholders an image makes, from its size
model.audio_soft_token_count([16000])                        # likewise for clips (samples) ...
model.video_soft_token_count((48, 64), 12, 10.0)             # ... and videos: [(frames, per_frame)]
```

See [`docs/embedgemma2.md`](../docs/embedgemma2.md) and `tessl::capi_embedgemma2`
rustdoc for full limits and C ABI entry points.

## Handle ownership, closing, and buffer synchronization

- `Qwen35` (and the per-thread runtime) owns a C handle freed exactly once:
  `copy.copy`, `copy.deepcopy`, and pickling raise `TypeError`; `close()` (and
  `with tessl_torch.Qwen35(...) as model:`) is idempotent; cross-thread use
  raises `TesslError`.
- `TesslPanic` (subclass of `TesslError`) is raised on `TESSL_PANIC` (status 2)
  and closes the handle; `TesslPoisoned` (subclass of `TesslError`) is raised
  when `tessl_runtime_poisoned` reports a latched runtime fault, closing the
  runtime and models bound to it.
- Calls handing MPS buffers to tessl (`cross_entropy`, `parameters`,
  `load_parameters`) run `torch.mps.synchronize()` first, and every C ABI call
  synchronizes tessl's queue before returning (on failure as well as success,
  except when poisoned). See [`src/capi.rs`](../src/capi.rs) rustdoc for the
  full cross-queue contract.

## Build and test

```bash
cargo build --release
python3 -m unittest discover -s python/tests -v
```

Host-only tests (no GPU required):

```bash
python3 -m unittest python/tests/test_binding_host.py python/tests/test_qwen35.py -v
```

`TESSL_LIB` overrides where `libtessl.dylib` is loaded from.
