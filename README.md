# modelviz

Feed a PyTorch model, get its layers as a directed graph.

```python
import torch.nn as nn
from modelviz import visualize

model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 10))
fig = visualize(model, save_path="graph.png")  # matplotlib Figure
```

Transformer models (`nn.Transformer`, encoder/decoder stacks, or any model with
`MultiheadAttention` submodules) render in the
[Attention Is All You Need](https://arxiv.org/abs/1706.03762) style:
embeddings + positional encoding at the bottom, an Nx encoder stack on the
left, an Nx decoder stack on the right, soft-max output on top.

## Layouts

* `layout="auto"` — generic DAG from a `torch.fx` trace (falls back to the
  `named_children()` hierarchy when the model is not traceable). Any
  `nn.Transformer`-like model switches automatically to the AIAYN layout.
* `layout="dag"` — force the generic DAG.
* `layout="transformer"` — force the AIAYN encoder-decoder diagram.

## API

* `visualize(model, example_inputs=None, layout="auto", save_path=None)` —
  trace + draw, returns the matplotlib `Figure`. The canvas grows with the
  graph (width per widest level, height per depth) so dense graphs don't
  saturate; the interactive page additionally scrolls and zooms.
* `visualize_html(model, save_path="modelviz_graph.html")` — self-contained
  interactive HTML page (no network needed). Below the graph, a weight-norm
  panel draws one histogram of weight values per block, with its mean ±
  std and RMS, plus a tensor visualizer where you click through the model
  input tensor cube by cube down to a heatmap of the last two dimensions.
  Double-click a ⧉ block to open
  a theory-style diagram of its inner workings docked below the graph,
  double-click again to collapse. Covered blocks: LSTM cells (forget/input/
  output gates, C/h flows), GRU cells (reset/update gates, candidate blend),
  vanilla RNNs, multi-head attention (Q/K/V projections, scores, softmax,
  output projection), transformer encoder and decoder layers, and
  encoder/decoder stacks. Elemental ops are drawn icons: stroked ⊗/⊕
  symbols and S-curve sigmoid/tanh glyphs (tanh with a zero axis).
  Multi-head attention follows one input as it fans out: a block per head
  with its own Q/K/V projections, scores, softmax and attend step, then a
  concat bus and output projection.
  User-defined blocks open an
  auto-traced structural dock instead: since `torch.fx` flattens custom
  children into dotted targets, the library regroups them under their block
  (e.g. `branch.branch_a`) and draws the real inner dataflow. Returns the
  absolute file path.
* `trace_model(model, example_inputs=None)` — returns a `ModelGraph`.
* `collapse_repeat_runs(graph, n)` — merges every maximal run of more than
  `n` identical layers in a row (same class, options, and weight shapes)
  into one `"<Kind> ×k"` block, keeping the inner chain for the dock view.
* `collapse_repeat_blocks(graph, n)` — merges a repeated multi-row subgraph
  (e.g. a whole transformer layer of Q/K/V fan-out plus feed-forward) that
  repeats more than `n` times into one `"Block ×k"`, keeping the inner rows
  for the structural dock. Both are also available as a `collapse_repeats=n`
  knob on `trace_model`, `visualize`, and `visualize_html` (off by default;
  blocks first, then single layers). Repeats of layers with a documented
  theory dock (LSTM/GRU/RNN, attention, transformer and `hf_dec` layers)
  merge into one kind-labeled block (e.g. `Qwen3DecoderLayer ×28`) whose
  dock shows the shared schematic.
* `lift_blocks(graph, model)` — regroups fx-flattened dotted targets back
  under their block; used internally by the HTML view.
* `resolve_dock(module)` — `("theory", kind)` for fused or fx-hostile
  blocks, `("traced", graph)` for everything reconstructible by propagation,
  `None` for atomic modules.

## How block composition works

Everything derives from following the nn input to its output: `torch.fx`
propagates symbolic tensors from input placeholders through every op, so all
nodes, edges, and block boundaries come from that single propagation. Each
composite block is then resolved by `resolve_dock`: fused kernels
(LSTM/GRU/vanilla RNN, which execute as one op) and blocks fx cannot
decompose open labeled textbook schematics; everything else opens the
structure the trace actually found — including plain containers and custom
blocks fx flattened, regrouped under their owner. Models `fx` cannot trace
at all fall back to the static child hierarchy.
* `to_dot(graph)` — returns a Graphviz DOT string.
* `is_transformer_like(model)` — heuristic detector.
* `describe_transformer(model)` — counts encoder/decoder layers, heads,
  `d_model`, feed-forward size for the diagram labels.

## HuggingFace decoder models (Qwen, Llama, Mistral, ...)

Decoder-only HF models work out of the box (`pip install transformers`):
layer counts and dimensions are read from the model config
(`num_decoder_layers`, `num_attention_heads` + `num_key_value_heads`,
`hidden_size`, `intermediate_size`), the AIAYN figure renders as a single
decoder column (masked self-attention, no cross-attention, e.g. Nx=28 for
Qwen3-0.6B), and each decoder block opens a GQA + RoPE + SwiGLU schematic.
Models without a documented schematic (e.g. BERT encoders) fall back to the
generic DAG with traced structural docks.

Pass `example_inputs` (a tensor, args tuple, or kwargs dict, as in
`visualize_html(model, example_inputs=batch)`) to run one probe forward
pass: layers that consumed the very same input tensor are drawn fanning
out in parallel at the same height — e.g. attention Q/K/V — instead of a
sequential chain. Without inputs the static chain is kept. Long labels
middle-truncate so the leaf name stays visible.

## Tested HuggingFace models

| Model | Architecture | Result |
|---|---|---|
| `Qwen/Qwen3-0.6B` | decoder-only, GQA + RoPE + SwiGLU | full AIAYN decoder diagram + per-block `hf_dec` docks |
| `sentence-transformers/all-MiniLM-L6-v2` | 6-layer BERT encoder | generic DAG, 81 nodes |
| `openai-community/gpt2` | 12-block GPT-2 decoder | generic DAG, 126 nodes |
| `google-t5/t5-small` | encoder-decoder T5 | generic DAG, encoder + decoder stacks (pass `decoder_input_ids`) |
| `distilbert-base-uncased` | 6-layer DistilBERT encoder | generic DAG, 72 nodes |

Covered by `tests/test_qwen.py`, `tests/test_minilm.py`, and
`tests/test_hf_models.py`; network-dependent tests skip cleanly when the
HuggingFace hub is unreachable. Demo outputs live in `examples/outputs/`.

## Training tracer

`TrainingTracer` records a training run block by block — every submodule
that owns parameters is one block — and writes a self-contained dashboard:

```python
from modelviz import TrainingTracer

tracer = TrainingTracer(
    model,
    hyperparams={"optimizer": "Adam", "lr": 5e-3, "epochs": 12},
    options={"batch_size": 32, "accumulation_steps": 1,
             "grad_clip_norm": 1.0, "grad_checkpointing": False,
             "quantization": "none", "mixed_precision": False},
)
tracer.attach(optimizer)  # snapshots grads + weights on every step
for epoch in range(12):
    ...
    optimizer.step()
    tracer.record(train_loss=loss.detach())
    tracer.record(eval_score=accuracy)  # once per eval
tracer.detach()
tracer.save_report("training.html")
```

The page shows the optimizer (class + per-group lr/momentum/weight decay),
the hyperparameters table, the training-options table (batch size,
accumulation steps, grad clip norm, checkpointing, quantization, ...),
SVG train-loss and eval-score curves, and per block two rotatable 3D
stacked-distribution objects — weights across updates and gradients
across updates, oldest ridge blue → newest red, one ridge per snapshot,
peak-normalized over a shared value range (drag to rotate). Omit
`attach()` and call `snapshot_weights()` / `snapshot_grads()` yourself
for custom optimizers or accumulation loops. Covered by
`tests/test_training.py`; demo in `examples/training_demo.py` →
`examples/outputs/training_report.html`.

## Object-oriented API

The functional API above delegates to small classes — use them directly
to inspect or reuse stages: `GraphTracer(model, example_inputs,
collapse_repeats).trace()`, `HtmlReport(model, ...).build() / .write()`,
`FigureRenderer(model, ...).render() / .save()`, and
`TrainingReport(tracer).build()`.

## Fine-tuning demo (Qwen3-0.6B)

`examples/qwen_finetune_demo.py` fine-tunes Qwen3-0.6B (causal LM) on a
tiny inline instruction set — slow enough to watch training advance:
`.venv/Scripts/python.exe examples/qwen_finetune_demo.py` (add
`--public` for the ngrok tunnel). It tracks a spread of blocks
(embeddings, early/mid/late attention + MLP, norm, LM head), re-captures
the probe-batch activations every `--activation-every` updates (shown
live in the tensor viewer with its refresh schedule), and draws the
stacked weight/gradient ridges with x (value), y (update), z (density)
axes. Covered by `test_qwen_style_causal_lm_tracing`, which runs the
same loop on a tiny 2-layer Qwen3 config.

## Live training dashboard (local + ngrok)

`LiveDashboard` serves the tracer over HTTP while training runs — the
page re-fetches `/data.json` every 2s, so loss/eval curves, stacked
weight/gradient ridges, and per-block activation heatmaps update live.
Activations come from `tracer.track_activations(probe_batch,
every_n_steps=n)`, which re-runs a fixed probe batch every n updates:

```python
from modelviz import LiveDashboard

tracer.track_activations(probe_batch, every_n_steps=10)
dashboard = LiveDashboard(tracer, port=8734)
url = dashboard.serve(public=False)  # local mode → http://127.0.0.1:8734/
url = dashboard.serve(public=True)   # internet mode via ngrok
```

Internet mode needs the `ngrok` CLI or `pip install pyngrok`; without
either it keeps serving locally and says so. Demo:
`examples/pet_demo.py` trains a cats-vs-dogs CNN (CIFAR-10 cats/dogs via
HuggingFace `datasets`) — run `.venv/Scripts/python.exe
examples/pet_demo.py` and open the printed URL, add `--public` for the
ngrok tunnel (`--device auto` uses CUDA when present). Covered by
`tests/test_live.py`.

### Testing internet mode on a Kaggle kernel

`examples/kaggle_pet_live.ipynb` is a ready notebook: upload it (and the
`modelviz` folder as a dataset, or `git clone` your copy) to a Kaggle
notebook with **Internet ON**, save your ngrok authtoken as secret
`NGROK_AUTHTOKEN`, then run all cells — training starts in a background
thread and the cell prints the public `https://…ngrok…` URL, which
refreshes every 2s while the kernel runs. Keep the kernel running; the
tunnel dies with it.
