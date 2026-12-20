# tessl_torch

> **ABI 14 (owner decision D5):** The Qwen3.5 whole-model training surface from ABI 13
> (training steps, gradient bank, device AdamW, `chunk_gated_delta_rule`, and
> `patch_transformers_qwen3_5`) has been removed; `ojas` (`Tape` over `ojas-metal`) owns
> Metal training. The supported Python surface in ABI 14 is `cross_entropy`,
> `cross_entropy_rows`, `clip_coef`, `EmbedGemma2`, and `Qwen35` checkpoint loading and
> parameter I/O (`parameters`, `load_parameters`, `read_parameter`, `write_parameter`,
> `describe`).

torch bindings for tessl's Metal kernels, loaded with `ctypes` from the C ABI
in `src/capi.rs` (`libtessl.dylib`). Nothing beyond torch and the standard
library is needed.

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

```python
import sys; sys.path.insert(0, "python")
import tessl_torch

# hidden: [B, T, H] on mps (f32 or bf16), weight: [V, H] (the tied embedding)
loss = tessl_torch.cross_entropy(hidden[:, :-1], weight, targets, mask)
loss.backward()
```

`cross_entropy` is `F.cross_entropy(hidden[mask] @ weight.T, targets[mask])`
without the logits: tessl gathers the supervised rows and walks the
vocabulary in chunks (`chunk=`, default 4096 columns), so memory is bounded
by the supervised rows, not by `T * V`. The weight gradient is accumulated in
f32 and cast to the weight's dtype once. Slices along the leading dimensions
(such as `hidden[:, :-1]`) and tensors at a storage offset are read in place;
other strided layouts are copied contiguous first. An empty mask is an error.
The loss is evaluated with the target excluded from the log-sum-exp: with
`L = logsumexp(z[j != t])` and `margin = z[t] - L`, the loss is `softplus(-margin)`
and the gradient is `exp(z[j] - L) * sigmoid(-margin)` for `j != t` and
`-sigmoid(-margin)` at the target (Barron, "A Fix for Softmax and Cross-Entropy",
arXiv:2610.31642). This prevents the target's gradient from rounding to 0 once
the margin exceeds ~16.6 in f32, ensuring every row sums to 0. Classification
of `-inf` and zero uses raw bit patterns to prevent fast-math compiler
optimizations from mishandling `-FLT_MAX` comparisons.

## Loading and inspecting a Qwen3.5 checkpoint

`Qwen35` loads a Qwen3.5 safetensors checkpoint into tessl and exposes its
parameter table for bulk GPU copies (`parameters`, `load_parameters`) or
single-parameter host reads and writes (`read_parameter`, `write_parameter`):

```python
with tessl_torch.Qwen35("model.safetensors", "config.json") as model:  # prefix "model.language_model."
    print(model.describe())                                            # shapes and stored precision
    norm_w = model.read_parameter("norm.weight")                       # CPU f32 tensor, no GPU copy
    model.write_parameter("norm.weight", norm_w)                       # single-parameter host write
    params = model.parameters(device="mps")                            # full f32 copy on MPS
    model.load_parameters(params)                                      # copy updated weights back
```

`precision="bf16"` stores the weight matrices in bf16 (widening to f32 on read
and rounding to nearest on write). `tessl_torch.clip_coef(total_norm, max_norm=1.0)`
computes the `clip_grad_norm_` scaling coefficient via Rust's `tessl_clip_coef`
(bit-identical to torch).

`operands="bf16"` on `cross_entropy` rounds the GEMM operands to bf16 and
accumulates in f32 while keeping weights, activations, and gradients in f32;
the default, `"f32"`, is exact. Every parity bound this project states is for
the exact default.

Names are transformers' below the text tower (`layers.3.mlp.gate_proj.weight`),
and values are the parameters' own (the zero-centred norms as `w`, as tessl
stores them). Linear weights come back as transposed views, because
tessl keeps them as `[in, out]`. `load_parameters` needs every parameter,
checks them all before writing any, and accepts any layout, dtype or device.
An f32 model stores every parameter in f32, the tied embedding included, so a write
is exact; a bf16 model rounds the matrices it is given to nearest.
`parameters()` and `load_parameters()` are GPU copies of the whole model (about
8 GB of f32 each way on the 2B). To read or set one parameter, use
`read_parameter(name)` and `write_parameter(name, value)`: they move only that
parameter's bytes, on the host (`tessl_qwen35_read_parameter_host` /
`write_parameter_host`, which are `Qwen35Model::read_parameter_host` /
`write_parameter_host`), with no GPU copy and no wait on torch's queue.
`read_parameter` returns a CPU tensor unless you pass `device=`.

## Embedding text with EmbeddingGemma 2

`tessl_torch.embedgemma2.EmbedGemma2` runs `tessl::embedgemma2`'s text encoder
on a local `google/embeddinggemma-2` snapshot directory. It reads no torch
tensor: ids go in as Python ints, embeddings come back as a float32 numpy
array, rows L2-normalized.

```python
from tessl_torch.embedgemma2 import EmbedGemma2

model = EmbedGemma2.from_pretrained(snapshot_dir)
emb = model.encode([[2, 4521, 1], [2, 17, 99, 1]], truncate_dim=256)  # ids of your own
emb = model.encode_texts(["how do I ...?"], prompt_name="query")      # tokenized in Rust
ids = model.tokenize(["how do I ...?"], prompt_name="query"); text = model.decode(ids[0])
```

`encode_texts` tokenizes in Rust with the snapshot's own `tokenizer.json`,
writes the prompt from `config_sentence_transformers.json` in front of each text
and adds the special tokens, so no tokenizer package is involved
(`prompts()` and `default_prompt_name` list what the snapshot offers). A
`tokenizers.Tokenizer` or transformers tokenizer is still accepted as the
optional `tokenizer=` keyword (never imported here); with it the ids are
that tokenizer's and only the prompt text is the snapshot's.

For a multimodal handle (`from_pretrained(snapshot_dir, multimodal=True)`) the
snapshot's image, audio and video preprocessing is Rust's as well, so numpy is
all a caller needs:

```python
emb = model.embed_images([rgb_uint8_hwc])                    # [H, W, 1..4] uint8 arrays
emb = model.embed_audio([pcm_float32], sampling_rate=16000)  # mono PCM in [-1, 1]
emb = model.embed_video(frames_uint8_thwc, fps=24.0, timestamps=True)
emb = model.media([{"ids": ids, "images": [rgb], "audio": [pcm], "videos": [(frames, fps)]}])
```

`encode_images` / `encode_audio` keep taking the arrays of a transformers
processor. The Python side only checks what ctypes would wrap silently (dtype,
`u32` ranges); every other refusal is the library's. `embed_images` and
`embed_audio` no longer take a processor argument.

Media can also be files or encoded bytes, decoded by the system's codecs
(ImageIO, AudioToolbox, AVFoundation), and an item can interleave text with
media without counting a placeholder:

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

A segment of `media()` is a `str` or a mapping with one of `image`, `audio`,
`video` (an array, a path or bytes; a video array is `(frames, fps)`; `"timestamps":
True` labels a video's frames). Within one call a modality uses one of the three
forms, and one call takes either segments or ids items. A failure names the file
or the bytes by index. The counts work on a text-only load. See
`docs/embedgemma2.md` ("From Python / C", "Raw inputs", "Files, bytes, soft-token
counts and text interleaved with media") for the limits and the C entries.

## Handle ownership, closing and errors

A `Qwen35` (and the per-thread runtime behind every call) owns a C handle
that tessl frees exactly once; the C ABI keeps no registry of live handles, so
a second free or a call on a freed handle is undefined behaviour there, not an
error. The binding therefore:

- refuses `copy.copy`, `copy.deepcopy` and pickling (`TypeError`): a copy
  would own the same pointer and free it twice;
- gives `Qwen35` an idempotent `close()` (also `with tessl_torch.Qwen35(...) as
  model:`, and called when the object is dropped). After it the object is
  `closed` and every use raises `TesslError` without reaching the library.
  A model's weights and optimizer state are released at `close()`, not at the
  garbage collector's whim;
- uses a handle from the thread that made it. Another thread's call is
  refused (`TesslError`), and a `close()` from another thread leaks the handle
  rather than drop a thread-affine runtime there;
- raises `TesslPanic` (a subclass of `TesslError`) when the library reports a
  bug in tessl caught at its boundary (status 2). The object that made the
  call is closed, and a panic in a runtime call (cross-entropy, GDN) drops that
  thread's runtime so the next call builds a new one. An ordinary refusal
  (status 1) stays a plain `TesslError` and the object stays usable;
- range-checks every integer headed for a C field (`chunk` below 2**32,
  tensor dimensions) and raises `TesslError` naming it, before any tensor is
  touched. ctypes would wrap `-1` or `2**32` silently.
  Integer arguments must be integers (no floats, no `bool`), and id tensors
  must have an integer dtype.
- reports a failed free: `close()` raises `TesslPanic` if the free hit a bug
  in tessl and `TesslError` if called from another thread (the handle is then
  leaked); either way the object is closed. A finalizer issues a
  `ResourceWarning` instead of raising.

A runtime whose GPU work failed is "poisoned": it latches and refuses every
later call (status 1, "recreate it"). That is not a status code of its own, so
the binding asks the library (`tessl_runtime_poisoned`, ABI 11) after any
failed call. If the runtime is poisoned it closes the runtime and every
`Qwen35` loaded on it, drops the thread's cached runtime, and raises
`TesslPoisoned` (a subclass of `TesslError`) naming the original error. The
next call on that thread builds a fresh runtime; a model must be loaded again.

## How the buffers cross

An MPS tensor's `untyped_storage().data_ptr()` is its `id<MTLBuffer>`, the
same pointer ATen's `getMTLBufferStorage` bit-casts, and
`storage_offset() * element_size()` is the byte offset into it. The binding
checks each view against the storage's size, because the MTLBuffer is larger
(torch rounds allocations up) and tessl can only see the buffer.

torch's stream and tessl's queue are separate, and each side's wait is
there for a reason:

- **torch to tessl.** A call that gives tessl a torch buffer (cross-entropy
  and `parameters` / `load_parameters` GPU copies) first runs
  `torch.mps.synchronize()`, once, so tessl never reads a buffer torch is
  still writing. Calls that pass only host arrays (`read_parameter`,
  `write_parameter`) do not wait on torch at all. This stays a CPU wait: a shared-event handoff would need
  torch to signal an `MTLSharedEvent` tessl then waits on, and torch 2.14
  has no way to do that (`torch.mps.Event` owns an event Python cannot
  share, and nothing encodes a wait or signal for an external one). Signalling
  tessl's own event from torch is not an option either; tessl's lifetime
  decisions read a private event, and `GpuRuntime::shared_event()` is the
  separate handoff event, so a foreign signal cannot make tessl free memory
  early.
- **tessl to torch.** Every call returns only after tessl's queue is idle, on
  failure as well as on success. The runtime batches a call's kernels
  (async encode, switched on per runtime by
  `tessl_runtime_set_async_encode`, ABI 12) and waits **once**, where it used
  to wait after every kernel. The wait on the failure path is a memory-safety
  requirement: when a call raises, Python drops its temporaries and torch's
  MPS allocator may hand their storage to someone else, so tessl work still
  in flight for the refused call would write into memory that is no longer
  the caller's. A refused call therefore finishes what it already submitted
  before the error is raised.
- **A poisoned runtime is the exception.** It refuses the wait, so a call that
  poisons it can return with tessl work still running. The binding handles
  that: it frees the poisoned runtime (`TesslPoisoned`; the free waits for the
  GPU, bounded by the library's event-wait budget, 30 s by default) before the
  exception reaches your code, while the failed call's tensors are still held
  by the frames it unwinds through, so torch cannot recycle their storage
  first. A caller of the C ABI has no such guarantee: after
  `tessl_runtime_poisoned` reports 1 it must keep every external buffer it
  passed alive until the runtime is freed. A wait that merely times out on a
  healthy runtime is reported in the error message, and work may still be in
  flight then.

The library's own default is synchronous encode (one waited commit per
kernel); `tessl_torch` turns async encode on for the runtimes it creates.
Per-call and per-step costs of both settings are in
`bench/results/capi_*`.

## Build and test

```bash
cargo build --release
```

```bash
python3 -m unittest discover -s python/tests -v
```

`python/tests/test_binding_host.py` needs no GPU (a recording stand-in
replaces the library): `python3 -m unittest python/tests/test_binding_host.py`.

Where they run: `scripts/ci_local.sh` runs `test_binding_host.py` on every
invocation with the torch oracle python (and fails if there is none). It runs
the other host-only embedgemma2 tests (`test_embedgemma2_host.py`,
`test_embedgemma2_mm_host.py`, `test_embedgemma2_media_host.py`) as well, and the rest of `python/tests`
(`test_clip_coef.py`, `test_cross_entropy.py`, `test_gdn.py`, `test_qwen35.py`,
`test_embedgemma2.py`, `test_embedgemma2_mm.py`, `test_embedgemma2_raw.py`,
`test_embedgemma2_media.py`: GPU and MPS, transformers) only under the machine-wide heavy
lock (`MAC_HEAVY_LABEL` set by `tools/mac_heavy.sh`); otherwise it prints a
`SKIPPED` line. GitHub's CI does not run `python/tests`.

`TESSL_LIB` overrides where `libtessl.dylib` is loaded from. The library
reads its kernels from the metallib path baked in when it was built, so keep
that build's `target/` directory. The tests compare against
`torch.nn.functional.cross_entropy` in float64 on the CPU, transformers'
GDN fallback, and (`test_qwen35.py`) transformers' own `Qwen3_5ForCausalLM`
autograd on the committed tiny fixture, before and after an AdamW step
written back through `load_parameters`. Build the
reference with `.cpu().double()`: in torch 2.13, `.to("cpu", torch.float64)`
on a bf16 MPS tensor returns wrong values without an error.
