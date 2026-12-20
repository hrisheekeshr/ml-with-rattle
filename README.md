<p align="center">
  <img src="docs/images/logo.svg" width="112" alt="ml-with-rattle: a rattle whose head is a 3x3 tensor">
</p>

<h1 align="center">ml-with-rattle</h1>

<p align="center">
  <b>A <a href="docs/PROVING.md"><i>proved</i></a> machine-learning library, built with <a href="https://github.com/anthropics/rattle">Rattle</a>,<br>
  Anthropic's&nbsp;Rust-like&nbsp;verified-systems&nbsp;language.</b>
</p>

<p align="center">
  <img alt="language: Rattle" src="https://img.shields.io/badge/language-Rattle-7b3fe4">
  <img alt="GPU: CUDA 12 via a C shim" src="https://img.shields.io/badge/GPU-CUDA%2012%20%2B%20cuBLAS-76b900">
  <img alt="tests: 4 suites passing" src="https://img.shields.io/badge/tests-4%20suites%20passing-brightgreen">
  <img alt="verdict: proved memory-safe" src="https://img.shields.io/badge/verdict-proved%20memory--safe-7b3fe4">
  <img alt="license: Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-blue">
</p>

<p align="center">Tensors, autograd, layers and plots in one small codebase. Every line of Rattle is proved free of undefined behaviour, and it keeps pace with eager PyTorch on a GPU.</p>

---

## A taste of the API

A training loop on the GPU, with the loss curve plotted and saved by the library itself; the same code
runs on the CPU with `Device::Cpu`. `images` and `targets` are a batch as `Vec<f32>`, `rng` an
`rt_tensor::Rng`. [Quick start](#quick-start) says how to build it.

```rust
let mut g = Graph::new(Device::Cuda);
let layer = Linear::new(&mut g, "out", 784, 10, true, &mut rng); // parameters live in the graph, by name
let mut adam = Adam::new(&g, 1e-3, 0.9, 0.95, 1e-8, 0.01);
let steps = 1_000;
let (mut xs, mut losses): (Vec<f32>, Vec<f32>) = (Vec::new(), Vec::new());
for step in 0..steps {
    let x = g.input(Tensor::from_slice(Shape::d2(256, 784), &images, Device::Cuda));
    let y = g.input(Tensor::from_slice(Shape::d2(256, 10), &targets, Device::Cuda));
    let pred = layer.forward(&mut g, x);
    let loss = g.mse(pred, y);
    xs.push(step as f32);
    losses.push(g.value(loss).to_vec()[0]);                   // read before backward
    g.backward(loss);
    adam.step(&mut g, cosine_schedule(step, steps, 100, 1e-3, 0.05));
    g.reset();                                                // drops every activation, keeps the parameters
}
let mut plot = LinePlot::new(900, 500);
plot.set_title("loss").set_log_y(true).add_series(&xs, &losses, Rgb::cycle(0), "train");
plot.render().save("loss.png").unwrap();
```

<p align="center">
  <img src="docs/images/hero.png" width="96%" alt="Generated digits, the Euler integration from noise to digit, and the training loss">
</p>

<p align="center"><i>The headline example, a vision transformer trained by flow matching to draw MNIST digits:
ten samples per class, the Euler integration from noise to digit, and the training curve.
This figure, like every other figure in this README, was drawn by the library's own plotting crate,
<code>rt_plot</code>, and written by its own PNG encoder.</i></p>

## Machine learning in Rattle

Rattle is a new language with Rust's syntax, a dependent type theory for contracts, and a verified
backend. It has no machine-learning ecosystem: no tensors, no autograd, no plotting, no CUDA bindings.
This repository is that library, built from scratch and small enough to read in an afternoon: a tiny
torch, a tiny matplotlib, a tensor file format, a CUDA shim, and seven examples that train real models on
a GPU. Everything from the SIMD matmul to the bitmap font that labels the plots is Rattle code, except
for a 1000-line CUDA/cuBLAS shim in C.

- **`rt_tensor`, a simplified torch core.** f32 tensors of up to four dimensions on the CPU or a CUDA
  device, with one op set and one meaning on both: elementwise ops and broadcasts, GEMM and batched
  GEMM, reductions, layout ops (permute, patchify, gather, scatter-add), and fused kernels for softmax, LayerNorm,
  cross-entropy, multi-head attention, adaLN modulation and the Adam step. CPU kernels use 8-lane SIMD
  and fork-join threads; CUDA kernels run through cuBLAS and the fused kernels behind a C FFI with a
  caching device allocator, all on one stream, with a built-in per-kernel profiler.
- **`rt_nn`, autograd without reference counting.** The graph is an arena: parameters are the first
  nodes, every op appends one, `backward` walks them in reverse and frees each activation once it has
  been used, `reset` truncates. Reshapes are aliases, not copies. Layers are plain
  structs of handles: `Linear`, `LayerNorm`, `Embedding`, multi-head `Attention`, GLU and SiLU MLPs,
  plus AdamW with a cosine schedule and checkpoints. Every op's gradient is checked against finite
  differences.
- **`rt_plot`, a simplified matplotlib.** A raster canvas, a 5x8 bitmap font, line and scatter plots
  with nice ticks, log axes and legends, image grids with labels, and a dependency-free PNG encoder.
- **`rt_data` and the RTD format.** A binary tensor format with an 8 + 8 x ndim byte header, a bundle
  of named tensors for checkpoints, an MNIST IDX importer, a text-to-tokens converter and a shuffling
  batcher. MNIST converts in 0.14 s.
- **Proved, not only tested.** Every crate, tool and example builds with Rattle's proofs on
  (`proved = True`): the compiler and the AnTT proof checker establish that the Rattle code has no
  undefined behaviour for any input and any thread schedule, with the declared types of the CUDA shim's
  51 C entry points as the only assumptions, printed in each binary's `verdict.axioms`. On top of that,
  every shape rule is a compile-time obligation: each CPU kernel states the lengths it needs, and every
  call is proved to meet it. The CPU reference kernels, which define what the GPU must compute, are
  proved never to index out of bounds or overflow, all but `permute4`, whose index bound stays a run-time
  check. The autograd arena's rules (parameters first, inputs
  before their users, parameters never freed) are a proved type invariant.
  [`docs/PROVING.md`](docs/PROVING.md) says exactly what is and is not proved; gradients are checked by
  tests, against finite differences.

## Proved, not only tested

<p align="center">
  <img src="docs/images/proofs.svg" width="96%" alt="PyTorch trusts hand-written C++ kernels and tests; ml-with-rattle's build proves memory safety with the C shim as the only printed assumption">
</p>

Every framework is tested. This one is also proved: each crate, tool and example builds with Rattle's
proofs on, and the build fails unless the compiler and the AnTT proof checker can show that the Rattle
code has no undefined behaviour for any input and any thread schedule. The only assumptions are the
declared types of the CUDA shim's 51 C entry points, which every binary's `verdict.axioms` file prints.
That is a statement about every run, not about the runs a test suite happened to try. On top of memory
safety, the shape rules, the index arithmetic of the CPU reference kernels and the autograd arena's
discipline are proved as contracts and type invariants.

| Failure | PyTorch | ml-with-rattle |
|---|---|---|
| An out-of-bounds index | In a C++ kernel: undefined behaviour, so silent corruption, wrong numbers or a crash, found only if a test or a sanitizer hits it | Proved impossible at compile time in every CPU reference kernel but one (`permute4`, whose bound rests on the permutation and stays a run-time check); everywhere else in the Rattle code a bad index aborts at that line with a message and never touches memory |
| Integer overflow in index arithmetic | Wraps silently | Proved impossible at compile time in every CPU reference kernel but `permute4`; aborts with a message elsewhere |
| Use after free, double free, data race | Possible in C++; prevented by review and sanitizers | Proved impossible in the Rattle code; the arena's discipline (parameters first, inputs before their users, parameters never freed) is a proved type invariant |
| Mismatched shapes | A run-time error from the kernel | A compile-time obligation on every call the compiler can see: each CPU kernel states the lengths it needs, and `ops.rs`'s checks are proved to establish them |
| A wrong gradient | Tests (gradcheck) | Tests: finite differences on every op, and CUDA against CPU; not provable with Rattle's tools today |
| A NaN from finite inputs | Tests | Tests, plus two proved clauses on the reference kernels: one element of Adam gives finite results (so no NaN) and a non-negative second moment whenever its inputs are in stated ranges, and one row of the cross-entropy loss is not NaN for finite logits; the other numerics are tested only |
| What you must trust | The whole C++/CUDA code base and its tests | The shim's 51 entry points, printed with each verdict, and Rattle's trusted base |

[`docs/PROVING.md`](docs/PROVING.md) has the exact claims, how they are checked, the one exception, and
what is not provable today.
The site's [proofs page](https://zw471.github.io/ml-with-rattle/proofs.html#bugs) shows three bugs that
tests missed: a Triton kernel that silently overwrites a neighbouring tensor, the 32-bit index overflow
PyTorch fixed in 2019, and a scatter with an edge past the last node, each next to the compiler refusing
the same mistake in Rattle.

## For agents (and people in a hurry)

This repository is meant to be read and extended by coding agents as much as by people. Start with
[`AGENTS.md`](AGENTS.md): a map of the code, the build and test commands, the conventions (how an op
is added in five places, what the graph frees and when), and how to add a layer, an example or a plot
type. Then [`docs/API_ML.md`](docs/API_ML.md) for the tensor, autograd and data API,
[`docs/API_PLOT.md`](docs/API_PLOT.md) for the plotting API, [`docs/DESIGN.md`](docs/DESIGN.md) for why
things are built the way they are, and [`docs/rattle_notes/`](docs/rattle_notes/) for what Rattle's Rust
dialect allows and the compile errors you will meet. Contributions from agents and from people are
equally welcome; see [Contributing](#contributing).

## What's in the box

| Path | Crate | Contents |
|---|---|---|
| `crates/rt_tensor` | `rt_tensor` | `Tensor`, `Shape`, `Device`, the op set, CPU kernels (`cpu.rt`, with contracts), CUDA bindings (`cuda.rt`), a PRNG, and the AnTT specs and proofs |
| `crates/rt_nn` | `rt_nn` | `Graph`/`Var` autograd, layers, `Adam`, `cosine_schedule`, `checkpoint` |
| `crates/rt_plot` | `rt_plot` | `Canvas`, `LinePlot`, `ImageGrid`, PNG encoding |
| `crates/rt_data` | `rt_data` | `Rtd` and `Bundle` read/write, IDX import, `Mnist`, `Shuffler`, an argument parser |
| `cuda/` | C | `rtcuda.cu` (the shim), `rtcuda.h`, `shim_test.c` (80 checks against a C reference), `build.sh` |
| `tools/mnist_to_rtd`, `tools/text_to_rtd` | binaries | Convert the MNIST IDX files, or a text file's characters, to RTD |
| `examples/` | binaries | [Seven examples](#examples): the flow-matching ViT, an MLP classifier, a 2-d autoencoder, a character-level GPT, a graph network over a planted-partition graph, a hand-built autograd check, and a CPU-versus-CUDA benchmark |
| `scripts/torch/` | Python | PyTorch twins of every example, for the [comparison tables](#rattle-versus-pytorch-on-one-h100); `export_weights.py` moves [weights](#saving-models-and-weights-from-pytorch) between the twins and the examples |
| `docs/DESIGN.md` | | Architecture notes, including the models used by the examples |
| `docs/rattle_notes/` | | Eleven reference notes on writing Rattle in its Rust dialect, distilled from the compiler and library sources |

<p align="center">
  <img src="docs/images/architecture.svg" width="96%" alt="The four crates, the C shim under rt_tensor, and the seven examples that use them">
</p>

## Examples

Each example is a self-contained program over the four crates, built with the same command and run as
`bazel-bin/examples/NAME/NAME_o3 --out outputs/NAME` (the five training examples take `--device cpu` for
the CPU kernels; `autograd_demo` and `bench` run both devices). Each has a PyTorch twin in `scripts/torch/`
with the same model, initialization, batch, steps and optimizer (`scripts/torch/NAME.py`, and
[`scripts/torch_reference.py`](scripts/torch_reference.py) for the ViT); all but the graph network are
timed in the [comparison tables](#rattle-versus-pytorch-on-one-h100) below. All of the figures are
`rt_plot` output: the plots, the image grids and their labels. Each example folder has a README of its own
with the model, the flags, the outputs and the figures explained; this section is the short version.

| Example | In one line | Outputs in `outputs/NAME/` |
|---|---|---|
| [`mnist_flow`](#mnist_flow-a-vision-transformer-that-draws-digits) | A vision transformer trained by flow matching to generate MNIST digits | `hero.png`, `trajectory.png`, a sample grid per epoch, `loss.png`, `model.rtdb` |
| [`mnist_mlp`](#mnist_mlp-a-classifier) | A 784-512-256-10 classifier | `loss.png`, `accuracy.png` |
| [`mnist_ae`](#mnist_ae-an-autoencoder-with-a-two-dimensional-bottleneck) | An autoencoder squeezed through two numbers | `latent.png`, `manifold.png`, `reconstructions.png`, `loss.png` |
| [`tiny_shakespeare`](#tiny_shakespeare-a-character-level-gpt) | A character-level GPT on tiny Shakespeare | `loss.png`, `sample.txt` |
| [`sbm_gnn`](#sbm_gnn-a-graph-network-that-finds-planted-communities) | A two-layer graph network that recovers planted communities, against a perceptron without the graph | `features.png`, `accuracy.png`, `loss.png`, the graph as RTD files, `model.rtdb` |
| [`autograd_demo`](#autograd_demo-the-gradients-checked-against-finite-differences) | Every gradient of a small graph checked against finite differences, then timed | `gradients.png`, stdout |
| [`bench`](#bench-how-fast-the-kernels-are) | Matmul throughput, an attention layer and an MLP step, CPU against CUDA | `bench.md`, `gemm.png` |

### `mnist_flow`: a vision transformer that draws digits

Full write-up: [`examples/mnist_flow/README.md`](examples/mnist_flow/README.md). Source: [`src/main.rs`](examples/mnist_flow/src/main.rs), [`src/model.rs`](examples/mnist_flow/src/model.rs).
The model is a ViT (6 blocks, width 192, 3.7M parameters) with adaLN-Zero conditioning on the class and
the time, as in DiT; [`docs/DESIGN.md`](docs/DESIGN.md#the-model-a-vit-with-adaln-zero-conditioning-trained-by-flow-matching)
has the details. It is trained by flow matching: for a noise image z and a data image x, the input is the
mixture (1 - t) z + t x at a random time t, and the network learns to predict the velocity x - z. Sampling
then integrates that velocity field from noise (t = 0) to an image (t = 1) in 50 Euler steps, with
classifier-free guidance (strength 2.5 by default). Thirty epochs take about a minute on an H100. The
figure at the top of this page is the result; `trajectory.png` shows the integration itself:

<p align="center">
  <img src="docs/images/trajectory.png" width="70%" alt="five samples integrated from noise to a digit, one column per time step">
</p>
<p align="center"><i>Five samples on their way from noise to a digit: each row is one sample, each column the state at the time printed under it. The digit is recognizable by t = 0.5 and only sharpens after that.</i></p>

<p align="center">
  <img src="docs/images/samples_epoch_01.png" width="31%" alt="samples after epoch 1">
  <img src="docs/images/samples_epoch_05.png" width="31%" alt="samples after epoch 5">
  <img src="docs/images/samples_no_guidance.png" width="31%" alt="final samples without guidance">
</p>
<p align="center"><i>Ten samples per class (the requested digit is printed under each image) after one epoch, after five, and from the final model sampled without guidance. Guidance trades variety for fidelity to the class: without it the digits are more varied and a few are ambiguous.</i></p>

### `mnist_mlp`: a classifier

Full write-up: [`examples/mnist_mlp/README.md`](examples/mnist_mlp/README.md). Source: [`src/main.rs`](examples/mnist_mlp/src/main.rs). A 784-512-256-10 network with ReLU between the
layers, trained with cross-entropy on integer labels (Adam with a cosine schedule, batch 256, 10 epochs).
It reaches 98.1% test accuracy; the PyTorch twin, 98.07%.

<p align="center">
  <img src="docs/images/mlp_accuracy.png" width="60%" alt="classifier accuracy per epoch">
</p>
<p align="center"><i>Accuracy on the training set and on the test set after each epoch. The training curve passes the test curve after epoch 4: the network begins to memorize, harmlessly at this size.</i></p>

### `mnist_ae`: an autoencoder with a two-dimensional bottleneck

Full write-up: [`examples/mnist_ae/README.md`](examples/mnist_ae/README.md). Source: [`src/main.rs`](examples/mnist_ae/src/main.rs). A 784-256-64-**2**-64-256-784 autoencoder trained
to reconstruct its input (mean squared error, 20 epochs): every image has to pass through two numbers,
which makes the middle layer a map of the digits that can be drawn.

<p align="center">
  <img src="docs/images/ae_latent.png" width="42%" alt="2-d latent space of the autoencoder">
  &nbsp;
  <img src="docs/images/ae_manifold.png" width="34%" alt="the decoder over a grid of latent points">
</p>
<p align="center"><i>Left: every test image encoded to its two numbers, colored by its digit. The encoder never saw a label, yet the ones and the sevens get regions of their own while the rounder digits (0, 3, 5, 8) overlap, which is what two numbers can hold. Right: the decoder run on a 12 by 12 grid of points of that plane, so walking across it morphs one digit into the next.</i></p>

<p align="center">
  <img src="docs/images/ae_reconstructions.png" width="60%" alt="originals above reconstructions">
</p>
<p align="center"><i>Test images above, their reconstructions below. What survives the bottleneck is a plausible digit with the right slant, not this particular stroke: the 2 and the 8 come back as the digits nearest to them on the map.</i></p>

### `tiny_shakespeare`: a character-level GPT

Full write-up: [`examples/tiny_shakespeare/README.md`](examples/tiny_shakespeare/README.md). Source: [`src/main.rs`](examples/tiny_shakespeare/src/main.rs). A GPT with 4 blocks, width 192, 4 heads,
causal attention and a GLU feed-forward (1.5M parameters) trained to predict the next character of the
tiny Shakespeare text, which `tools/text_to_rtd` converts once into RTD tokens: 3,000 steps, each on 64
windows of 128 characters. Every 250 steps it measures the validation loss (the cross-entropy per
character, in nats, over 8 batches of held-out text) and at the end it writes a 600-character sample.

<p align="center">
  <img src="docs/images/gpt_loss.png" width="60%" alt="GPT training and validation loss">
</p>
<p align="center"><i>The training loss of every step (one batch each, hence the noise) and the validation loss every 250 steps. The gap that opens after step 1,500 is the model starting to memorize a 1 MB corpus; the final validation loss is 1.56 nats per character, the PyTorch twin's 1.55.</i></p>

After 3,000 steps the GPT writes things like this (temperature 0.8):

```
CORIOLANUS:
You know thou might me, and wilt thou art,
To sin with my son a little to make
The death of thy son's means patience;
But let us all the own battle days,
And there and here were by the dead,
Not with the town of the beast course o' the happier.

POMPEY:
I have born been willingly to hear it be;
And there yet them, to holds you shall and pay.
```

### `sbm_gnn`: a graph network that finds planted communities

Full write-up: [`examples/sbm_gnn/README.md`](examples/sbm_gnn/README.md). Source: [`src/main.rs`](examples/sbm_gnn/src/main.rs). A random graph of 2,000 nodes in
five planted blocks, ten edges per node with 15% of them between blocks, and a 16-dimensional feature per
node that is its block's mean vector plus noise of three times that scale, so the features alone tell the
block badly. Two GraphSAGE-mean layers average them over the neighbours, each layer a gather of every
edge's source row, a `scatter_add` at its destination and a division by the degree, and reach 98.0% test
accuracy on the held-out half of the nodes after 200 full-batch epochs. The same network without the
graph, a perceptron on each node's own features, reaches 47.6%. The PyTorch twin reads the graph the
example wrote as RTD files and reaches the same 98.0%, with the same weights after conversion.

<p align="center">
  <img src="docs/images/gnn_features.png" width="96%" alt="node features in the plane of the block means: raw, after one round of neighbour averaging, after two">
</p>
<p align="center"><i>Every node's features projected onto the plane in which the five blocks' means differ most, one color per block. Left: the raw features, which the perceptron sees, one mixed cloud. Middle: the same after one round of averaging over the neighbours, which is what the first message-passing layer sees. Right: after two rounds, five separate clusters. Each round divides the noise by about three; the network learns the rest.</i></p>

### `autograd_demo`: the gradients checked against finite differences

Full write-up: [`examples/autograd_demo/README.md`](examples/autograd_demo/README.md). Source: [`src/main.rs`](examples/autograd_demo/src/main.rs). A small graph built by hand, with no layer
types: x times `w1`, plus `b1`, SiLU, LayerNorm scaled by `gamma`, times `w2`, softmax, and the mean
squared error against a target. `backward` produces the analytic gradient of the loss for each of the 45
parameter elements. The check measures each of those slopes directly, without autograd: it moves one
element up by eps = 1e-3, runs the forward pass, moves it down by eps, runs it again, and divides the
difference of the two losses by 2 eps (a central finite difference). Then it compares the CPU and the
CUDA gradients with each other and times 1,000 forward and backward passes on each device, which is the
"toy graph" row of the [comparison table](#rattle-versus-pytorch-on-one-h100).

<p align="center">
  <img src="docs/images/autograd_gradients.png" width="60%" alt="analytic gradients against central finite differences, one point per parameter element">
</p>
<p align="center"><i>One point per parameter element: the analytic gradient from backward along the x axis, its finite difference along the y axis, colored by parameter. A correct backward pass puts every point on the line y = x. The largest relative difference is 4.5e-3, which is what float32 arithmetic and a step of 1e-3 allow.</i></p>

### `bench`: how fast the kernels are

Full write-up: [`examples/bench/README.md`](examples/bench/README.md). Source: [`src/main.rs`](examples/bench/src/main.rs). Three measurements, each on the CPU (32 threads)
and on CUDA: square f32 matrix products of size 256, 512, 1024, 2048 and 4096; the forward and backward
pass of one attention layer over 64 sequences of 128 tokens with 256 channels and 4 heads; and one
training step of the MLP classifier at batch 256. Multiplying two n by n matrices takes n^3 multiply-adds,
that is 2 n^3 floating-point operations, so dividing by the time gives a throughput in GFLOP/s that can be
compared across sizes. The times are in the [comparison table](#rattle-versus-pytorch-on-one-h100) below,
beside the same measurements in PyTorch.

<p align="center">
  <img src="docs/images/bench_gemm.png" width="60%" alt="matmul throughput against matrix size">
</p>
<p align="center"><i>Matmul throughput against matrix size, on a log scale. The CUDA line is cuBLAS through the shim and reaches about 51 TFLOP/s at 4096, the same as PyTorch's call. The CPU line is this repository's own SIMD loop, which levels off around 350 GFLOP/s because it does no cache blocking; its job is to define what the CUDA kernels must compute.</i></p>

## Saving models, and weights from PyTorch

Parameters are saved and loaded the way `torch.save(model.state_dict())` and `load_state_dict` work.
The five training examples take `--save PATH` (after training; the default is `OUT/model.rtdb`) and
`--load PATH` (before it), and with `--epochs 0` (`--steps 0` for the GPT) a run loads a model and only
evaluates it: its figures and samples are still written, a checkpoint only if `--save` asks for one:

```bash
bazel-bin/examples/mnist_mlp/mnist_mlp_o3 --data data/mnist --out outputs/mnist_mlp --save mlp.rtdb
bazel-bin/examples/mnist_mlp/mnist_mlp_o3 --data data/mnist --out /tmp/mlp --load mlp.rtdb --epochs 0
```

A checkpoint is an RTD bundle: one file with one f32 record per parameter under its name (`first.weight`,
`blocks.0.attention.qkv.bias`), each with its shape; `load` matches by name and checks every shape before
writing anything (`rt_nn::checkpoint`, `rt_data::Bundle`).
One tensor saves and loads the same way, with `t.save("w.rtd")` and `Tensor::load("w.rtd", device)`.

`scripts/torch/export_weights.py` converts a PyTorch twin's `state_dict` to such a bundle and back,
transposing `Linear` weights (rt_nn keeps them as `[in, out]`) and flattening the GPT's position table.
The twins of the MLP, the autoencoder, the GPT and the graph network take `--save` and `--load` too, so a
model trained in PyTorch runs in Rattle, and the other way around (the GPT's and the graph network's
parameter names are PyTorch's own; the MLP's and the autoencoder's are mapped from `nn.Sequential`'s
numbered keys; the ViT is not covered):

```bash
python3 scripts/torch/mnist_mlp.py /path/to/idx --save mlp.pt
python3 scripts/torch/export_weights.py to-rattle mnist_mlp mlp.pt mlp.rtdb
bazel-bin/examples/mnist_mlp/mnist_mlp_o3 --data data/mnist --out /tmp/mlp --load mlp.rtdb --epochs 0
```

Checked on the CPU: a two-epoch PyTorch MLP scores 95.49% on the test set in PyTorch and 95.49% once
loaded here, a one-epoch Rattle MLP scores 93.15% in both, the autoencoder's test error agrees to four
digits, and the GPT's validation loss agrees within its random validation windows. A bundle for another
architecture is refused with the first shape that differs. `scripts/torch/rtd.py` reads and writes
both file formats from NumPy, for any other framework.

## Rattle versus PyTorch on one H100

In short: the small models train 2 to 4 times faster than PyTorch (an MLP training step takes 0.18 ms
against 0.75 ms), because no interpreter, autograd engine or dispatcher sits between the program and
the kernels; the transformers are level with eager PyTorch in fp32 (the GPT in 18.9 s against 19.8 s,
the ViT in 92 s against 88 s) and trail `torch.compile`, which fuses the remaining elementwise chains,
by 13 to 36%; the GPU matmuls are identical because both sides call cuBLAS; the CPU matmul is a SIMD
loop without cache blocking and the fused CPU kernels are plain reference loops, both far behind MKL;
and Rattle uses 1.3 to 1.5 times eager PyTorch's device memory on the transformers and much less on the
small models. The details:

Every example was run back to back with its PyTorch twin on one idle H100 80GB of a shared node, in one
session (PyTorch 2.10.0+cu129), so treat the timings as roughly reproducible, not exact. Both sides use
the same model, initialization scheme, batch, steps, optimizer and schedule in plain fp32, with a fused
qkv projection, one adaLN projection per block and the attention math written out (no flash kernels) on
both sides. The ViT ran with `--tf32 0`; its default, `--tf32 1`, lets cuBLAS use TF32 tensor cores for
the matmuls, and with TF32 on both sides (the twin's `--tf32`) the same GPU gives 63.8 s for Rattle,
74.7 s for eager PyTorch and 50.8 s for `torch.compile`. "PyTorch" is eager mode;
"PyTorch (torch.compile)" wraps the model in `torch.compile` (default mode) and compiles on two warm-up
steps outside the timer. The parameter counts match exactly (3,710,032 for the ViT, 1,534,464 for the
GPT) and so do the final losses. "Peak device memory" is `torch.cuda.max_memory_allocated()` for
PyTorch and the shim's `rtc_bytes_peak()` for Rattle, which counts whole pool blocks. The Rattle
numbers were measured with the unproved O3 binaries; the proved builds (now the default) run the same
GPU code and time the same within noise, see [`docs/PROVING.md`](docs/PROVING.md).

| Example | Implementation | Wall time | Throughput | Peak device memory | Result |
|---|---|---|---|---|---|
| ViT flow matching on MNIST, 30 epochs | Rattle | 91.7 s | 19,593 images/s | 1,909 MiB | final loss 0.158 |
| ViT flow matching on MNIST, 30 epochs | PyTorch | 87.9 s | 20,434 images/s | 1,517 MiB | final loss 0.162 |
| ViT flow matching on MNIST, 30 epochs | PyTorch (torch.compile) | 67.6 s | 26,590 images/s | 1,282 MiB | final loss 0.164 |
| MLP classifier on MNIST, 10 epochs | Rattle | 1.0 s | 627,405 images/s | 18 MiB | test accuracy 98.11% |
| MLP classifier on MNIST, 10 epochs | PyTorch | 2.2 s | 276,570 images/s | 288 MiB | test accuracy 98.10% |
| MLP classifier on MNIST, 10 epochs | PyTorch (torch.compile) | 2.7 s | 219,678 images/s | 287 MiB | test accuracy 98.16% |
| 2-d autoencoder on MNIST, 20 epochs | Rattle | 2.2 s | 542,177 images/s | 25 MiB | test MSE 0.155 |
| 2-d autoencoder on MNIST, 20 epochs | PyTorch | 5.7 s | 210,200 images/s | 329 MiB | test MSE 0.153 |
| 2-d autoencoder on MNIST, 20 epochs | PyTorch (torch.compile) | 7.1 s | 168,624 images/s | 364 MiB | test MSE 0.153 |
| char-level GPT, 3,000 steps of 64 x 128 tokens | Rattle | 18.9 s | 1,301,484 tokens/s | 821 MiB | validation loss 1.562 |
| char-level GPT, 3,000 steps of 64 x 128 tokens | PyTorch | 19.8 s | 1,242,451 tokens/s | 568 MiB | validation loss 1.548 |
| char-level GPT, 3,000 steps of 64 x 128 tokens | PyTorch (torch.compile) | 16.8 s | 1,463,226 tokens/s | 516 MiB | validation loss 1.550 |
| toy graph, 1,000 forward + backward passes | Rattle | 0.10 s | 9,494 iterations/s | 5 KiB | max gradient error 4.5e-03 |
| toy graph, 1,000 forward + backward passes | PyTorch | 0.42 s | 2,371 iterations/s | 64 MiB | max gradient error 4.3e-03 |
| toy graph, 1,000 forward + backward passes | PyTorch (torch.compile) | 0.54 s | 1,853 iterations/s | 82 MiB | max gradient error 4.3e-03 |

Wall time is the training loop only (evaluation, sampling and plotting excluded; the toy graph's time is
for the CUDA loop, its CPU loop takes about 3 us per pass in Rattle and about 300 us in PyTorch). The
toy graph's tensors are a few hundred bytes each, hence Rattle's peak in KiB; PyTorch's 64 MiB for the
same graph is mostly the cuBLAS workspace, which its allocator counts and Rattle's pool does not.

The benchmark program, Rattle on the left and PyTorch on the right. The CPU runs use 32 threads on both
sides; PyTorch's CPU matmul is MKL.

| Benchmark | Rattle CPU | Rattle CUDA | PyTorch CPU | PyTorch CUDA |
|---|---|---|---|---|
| matmul 256 x 256 x 256 | 2.30 ms, 15 GFLOP/s | 0.020 ms, 1,673 GFLOP/s | 0.040 ms, 765 GFLOP/s | 0.023 ms, 1,466 GFLOP/s |
| matmul 512 x 512 x 512 | 2.81 ms, 95 GFLOP/s | 0.027 ms, 10,122 GFLOP/s | 0.170 ms, 1,570 GFLOP/s | 0.033 ms, 8,042 GFLOP/s |
| matmul 1024 x 1024 x 1024 | 8.37 ms, 256 GFLOP/s | 0.067 ms, 31,945 GFLOP/s | 1.19 ms, 1,808 GFLOP/s | 0.074 ms, 28,962 GFLOP/s |
| matmul 2048 x 2048 x 2048 | 47.6 ms, 361 GFLOP/s | 0.350 ms, 49,096 GFLOP/s | 7.91 ms, 2,171 GFLOP/s | 0.353 ms, 48,688 GFLOP/s |
| matmul 4096 x 4096 x 4096 | skipped | 2.66 ms, 51,671 GFLOP/s | skipped | 2.67 ms, 51,428 GFLOP/s |
| attention forward + backward, [64, 128, 256], 4 heads | 571.5 ms | 0.752 ms | 12.1 ms | 0.823 ms |
| MLP 784-512-256-10 training step, batch 256 | 17.6 ms | 0.182 ms | 2.78 ms | 0.752 ms |

How it got there: the first version was 3 to 4 times slower than PyTorch on the transformers. The shim
has a profiler (`RTC_PROFILE=1` records an event per launch and `cuda_profile_report()` prints the GPU
time per entry point), and it showed that one kernel, the column sum behind every bias and LayerNorm
gradient, took 70% of a GPT step. That kernel is now a two-stage reduction, attention is one op without
copies, the losses are device scalars instead of host round trips, and the graph frees each
activation as soon as its gradient has been propagated.

Reproduce with `scripts/compare_tables.py LOG_DIR` over the programs' logs; the PyTorch twins take the
MNIST IDX folder or the text file as their first argument and `--compile` for the compiled rows.

## Quick start

Rattle compiles only to x86-64 Linux, so you need a Linux machine with an NVIDIA GPU (the shim is
built for `sm_90`; change `-arch` in `cuda/BUILD.bazel` for other GPUs).

**AMD GPUs (ROCm).** `hip/rtcuda.hip` is a HIP/hipBLAS port of the shim with the same 51 C entry points, so
the Rattle code and its proofs are unchanged. It is tested on a Ryzen AI Max+ 395 (Radeon 8060S, `gfx1151`)
with ROCm 10.2: `hip/build.sh test` passes all of `cuda/shim_test.c`. Build with
`RT_BAZEL_FLAGS=--config=hip scripts/host_build.sh` (change `--offload-arch` in `hip/BUILD.bazel` for other
AMD GPUs). hipBLAS has no TF32 mode, so the TF32 switch is a no-op there. On Arch, if Bazel fails on
`local_jdk`, add `build --repo_env=JAVA_HOME=/usr/lib/jvm/java-17-openjdk` to `user.bazelrc`.

1. Clone [anthropics/rattle](https://github.com/anthropics/rattle) **next to this folder** as
   `../rattle` and bootstrap its compiler (`cd rattle/rattle && ./bootstrap.sh`; a few hours).
   `MODULE.bazel` refers to it as `../rattle/rattle`. This repository was built and proved against
   Rattle commit `3237c1496`.
2. Install [Bazelisk](https://bazel.build/install/bazelisk) as `bazel`, rustup with the nightly that
   `rattle/antt/rust-toolchain.toml` pins (the C image is linked by rules_rust), gcc, and CUDA 12.
   The PyTorch twins need Python 3 with `torch`, `numpy` and `Pillow` (the tables used torch 2.10.0).
3. Get the data: the four MNIST IDX files (`train-images-idx3-ubyte` and the other three, gunzipped)
   from [yann.lecun.com/exdb/mnist](http://yann.lecun.com/exdb/mnist/) or any mirror of them, and the
   tiny Shakespeare text,
   [`input.txt`](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt).
   The graph network generates its own data.
4. Build, test, convert and train:

```bash
scripts/host_build.sh            # the libraries, the tools and every example's dev binary
scripts/host_build.sh test       # the same, then the four test suites, each test in its own process
scripts/host_build.sh o3         # every example's optimized binary, bazel-bin/examples/NAME/NAME_o3
RT_MNIST_RAW=/path/to/gunzipped/idx scripts/host_run.sh convert   # -> data/mnist/*.rtd
scripts/host_run.sh train --epochs 30 --batch 256                  # mnist_flow on the least-loaded GPU
```

`outputs/` then holds `hero.png`, `trajectory.png`, `loss.png`, one sample grid per epoch and the
trained parameters as `model.rtdb` (`--load model.rtdb --epochs 0` only samples). The GPT first needs
`bazel-bin/tools/text_to_rtd/text_to_rtd input.txt data/tinyshakespeare`. Machine-specific Bazel
settings go in a `user.bazelrc` of your own (not checked in) or in `RT_BAZEL_FLAGS`.
Developing from a Mac or another machine: copy `scripts/local.env.example` to `scripts/local.env`,
then `scripts/sync.sh` pushes the tree over ssh and `scripts/fetch_outputs.sh` brings the plots back.

Useful options of `mnist_flow`: `--device cpu|cuda`, `--epochs`, `--batch`, `--lr`, `--dim`, `--depth`,
`--heads`, `--patch`, `--steps` (Euler steps), `--cfg` (guidance), `--limit` (train on a subset),
`--tf32 0|1`, `--seed`, `--save`, `--load`.

## Writing Rattle

`docs/rattle_notes/` has what we learned the hard way, with pointers into the compiler and library
sources: which Rust features exist, how `.rs` files and `#![dialect(Rust)]` behave, the `Simd` API,
`thread::join` over disjoint slices, the Bazel rules and C FFI, and a long list of compile errors and
their fixes. A few things that bit us:

- A `.rs` root makes the whole crate unconfined, so `println!` works anywhere; `extern "C"` blocks go
  in a `.rt` module with `#![dialect(Rust)]`.
- The shim's archive comes after `-lc` on the image's link line, so `atexit` (which glibc keeps in a
  static archive) needs `-Wl,-u,atexit`.
- `foreign_stack` is reserved out of the main thread's 8 MiB stack: asking for 8 MiB traps at startup.
- `std` has no random numbers; `rng.rs` is a xorshift with Box-Muller.

The site in `docs/` is generated: `python3 scripts/site/build_site.py` rebuilds every page from this
README's tables and code blocks, `docs/API_ML.md`, `docs/API_PLOT.md` and the examples' READMEs.

## Contributing

Pull requests from people and from agents are welcome: a kernel, an op, a layer, an example, a note
on Rattle, a fix to the docs. The goal is a complete, readable machine-learning toolkit in Rattle that
anyone can pick up in an afternoon, so keep diffs small, keep `bazel test //crates/...` passing (the
CUDA-versus-CPU parity test and the finite-difference gradient checks are the contract), and say what
you measured. `AGENTS.md` has the conventions.

## Citation

If this repository is useful in your work, please cite it (see also [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{wang2026mlwithrattle,
  author = {Wang, Zhiyu},
  title  = {ml-with-rattle: a proved machine-learning library built with Rattle},
  year   = {2026},
  url    = {https://github.com/ZW471/ml-with-rattle},
  note   = {Apache-2.0 license}
}
```

## Acknowledgments

Built on [anthropics/rattle](https://github.com/anthropics/rattle). The MNIST data is Yann LeCun's.
Written with the help of Claude Code.

## License

[Apache 2.0](LICENSE), the same license as Rattle.
