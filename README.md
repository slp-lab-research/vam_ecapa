# Beyond Short Segments : Expanding Speaker Embeddings with Vector Archives

>**Hyunku Kang, Minkyu Cho and Chanwoo Kim**

\* Equal contribution

## Overview

Speaker verification degrades sharply on utterances shorter than about three seconds because a short
segment carries too little speaker-specific information. VAM-ECAPA inserts a **TVAMSP** module
(Transformer-based Vector Archive Mapping with Statistics Pooling) between a pre-trained WavLM
backbone and an ECAPA-TDNN speaker encoder:

```
waveform ─► WavLM (weighted sum of layers) ─► TVAMSP ─► ECAPA-TDNN ─► 192-d speaker embedding
                                              │
                                              ├─ Transformer layer            f  ─► O1
                                              ├─ Vector Archive Mapping       O1 ─► O2
                                              └─ Attentive Statistics Pooling O2 ─► O3 = O2 + s
```

**Vector Archive Mapping.** A learnable Library `L ∈ R^{G×l2×D}` (G archives of `l2` vectors) is
projected to keys and values. Input frames are projected to queries and attend over the archive,
with keys and values summed across the G archives:

```
K_agg = Σ_g K_g          V_agg = Σ_g V_g
Â     = softmax(Q · K_aggᵀ / τ)
O2    = Â · V_agg + O1
```

Unlike cross-attention, the keys and values are model parameters, so the reference is the same
regardless of how short the input is. The paper uses `G = 4` and `l2 = 149` (the number of WavLM
frames in 3 s of 16 kHz audio).

## Results

Numbers reported in the paper. Trained on VoxCeleb2 dev, evaluated on VoxCeleb1.
EER (%) / MinDCF (`P_target = 0.05`).

| System | Trial list | 3 s | 2 s | 1 s |
|---|---|---|---|---|
| WavLM + ECAPA-TDNN | Vox1-O | **2.393** / **0.169** | 5.242 / 0.366 | 18.437 / 0.780 |
| WavLM + VAM-ECAPA | Vox1-O | 3.185 / 0.254 | **4.175** / **0.335** | **8.334** / **0.536** |
| WavLM + ECAPA-TDNN | Vox1-E | **2.462** / **0.150** | 5.295 / **0.295** | 18.059 / 0.746 |
| WavLM + VAM-ECAPA | Vox1-E | 3.541 / 0.265 | **4.512** / 0.332 | **8.511** / **0.551** |
| WavLM + ECAPA-TDNN | Vox1-H | **4.395** / **0.283** | **7.877** / **0.460** | 20.449 / 0.842 |
| WavLM + VAM-ECAPA | Vox1-H | 7.178 / 0.436 | 8.941 / 0.525 | **14.571** / **0.746** |

VAM-ECAPA is trained on 1 s segments. It is better at 1 s on all three lists and at 2 s on Vox1-O
and Vox1-E; the conventionally trained baseline remains better at 3 s.

Effect of the training recipe on Vox1-O (`pt` = head training with frozen backbone, `ft` = joint
fine-tuning, `lft` = large-margin fine-tuning, number = AAM margin):

| System | Recipe | 3 s EER | 2 s EER | 1 s EER |
|---|---|---|---|---|
| ECAPA-TDNN | 3 s pt 0.2 + 3 s ft 0.2 + 6 s lft 0.4 | 2.393 | 5.242 | 18.437 |
| ECAPA-TDNN | 1 s pt 0.2 + 1 s ft 0.2 | 4.094 | 5.606 | 11.931 |
| ECAPA-TDNN | 1 s pt 0.2 | 3.169 | 4.648 | 10.346 |
| VAM-ECAPA | 1 s pt 0.2 | 3.271 | 4.261 | 8.342 |
| VAM-ECAPA | 1 s pt 0.1 | 3.185 | 4.175 | 8.334 |

TVAMSP ablation, 1 s Vox1-O:

| Configuration | EER (%) |
|---|---|
| w/o VAM (Transformer with residual + ASP) | 8.856 |
| VAM, Transformer w/o residual | 8.529 |
| w/o Transformer (VAM + ASP) | 8.352 |
| Full TVAMSP | 8.334 |

## Implementation

`_model.py` implements the TVAMSP module in the class `CodebookAttention` and the full model in
`codebook_ECAPA`. The class names predate the paper's terminology: "codebook" means Vector Archive.

| Paper | Code |
|---|---|
| WavLM, weighted sum of layers (Sec. 3.1) | `WavLMModel` + `WeightedSumLayers` over the 12 Transformer layers, in `_train.py` |
| Transformer layer with residual, `O1 = f + Transformer(f)` (Sec. 3.2.1) | `nn.TransformerEncoderLayer` |
| Library `L ∈ R^{G×l2×D}` | `archive`, a `[G, 149, 768]` parameter |
| Vector Archive Mapping, Eq. (1)–(4) | `vector_archive_mapping`: queries from layer-normalised `O1`, keys and values summed over the G archives, softmax over the `l2` archive positions, residual to `O1` |
| Attentive statistics, Eq. (5)–(6), `O3 = O2 + s` (Sec. 3.2.3) | `AttentiveStatsPool` + linear projection `W_p`, broadcast over time |
| ECAPA-TDNN, 192-d embedding (Sec. 3.3) | `ECAPA_TDNN` in `ecapa.py`, C = 512 |

The module has no dependence on the number of input frames, so a model trained on 1 s segments can
be evaluated on 2 s and 3 s segments.

Details the paper leaves open, and the choices made here:

| Item | Choice | Option |
|---|---|---|
| Transformer layer size | 8 heads, feed-forward 2048, dropout 0.1 | `--tf_heads`, `--tf_ffn_dim`, `--tf_dropout` |
| Temperature `τ` | learnable scalar | – |
| Attention form in Eq. (5) | channel-wise attention with a 128-d bottleneck, as in ECAPA-TDNN | `--asp_channels` |
| Regularisation of the mapping | dropout 0.1 on the mapping weights `Â` | – |
| Backbone | `microsoft/wavlm-base-plus` (D = 768) | `--backbone_name` |

Two components of an earlier version of the model are kept behind switches and are off by default,
since they are not part of the paper: a frame-aligned codebook attention that fixes the input
length to `--T` seconds (`--use_position_codebook`) and a convolution block in front of ECAPA-TDNN
(`--use_conv`).

## Repository layout

| File | Contents |
|---|---|
| `_train.py` | `Trainer`: argument parsing, training loop, evaluation, checkpointing |
| `_dataloader.py` | `ALLDataset` (training, with augmentation), `VoxCelebTestDataset` (Vox1-O), `VoxCelebTestDataset_EH` (Vox1-E/H, files spread over two roots) |
| `_model.py` | `CodebookAttention` (TVAMSP module) and `codebook_ECAPA` (TVAMSP + ECAPA-TDNN) |
| `ecapa.py` | ECAPA-TDNN and attentive statistics pooling |
| `loss.py` | AAM-softmax |
| `eval_tools.py` | EER / MinDCF computation |
| `modules.py` | Multi-head attention from the [WavLM](https://github.com/microsoft/unilm/tree/master/wavlm) code base (MIT, © Microsoft); currently unused |
| `utils.py` | `WarmupExpLR` scheduler, `WeightedSumLayers` |

## Setup

```bash
pip install torch torchaudio transformers numpy scipy scikit-learn soundfile librosa tqdm
```

The backbone `microsoft/wavlm-base-plus` (12 layers, D = 768) is downloaded from the Hugging Face Hub
on first run.

### Data

| Data | Used for | Argument |
|---|---|---|
| [VoxCeleb2](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox2.html) dev | training | `--wav2_path` |
| [VoxCeleb1](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox1.html) test + `veri_test_cleaned.txt` | evaluation (Vox1-O) | `--wav1_test_path`, `--annot_path` |
| [MUSAN](https://www.openslr.org/17/) | noise / speech / music augmentation | `--musan_path` |
| [RIRS_NOISES](https://www.openslr.org/28/) `simulated_rirs` | reverberation | `--rir_path` |
| [DNS Challenge](https://github.com/microsoft/DNS-Challenge) noise | noise augmentation | `--dns_path` |

The loaders only read `.wav` files, and the speaker label is the first directory under the dataset
root (`<root>/<speaker_id>/<video_id>/<utt>.wav`). VoxCeleb2 is distributed as `.m4a` and must be
converted first, for example:

```bash
find /path/to/voxceleb2/dev/aac -name '*.m4a' | \
  xargs -P 16 -I{} sh -c 'ffmpeg -loglevel error -y -i "$1" -ar 16000 -ac 1 "${1%.m4a}.wav"' _ {}
```

## Training

The configuration reported in the paper (1 s segments, frozen backbone, AAM margin 0.1, G = 4):

```bash
mkdir -p exp
python _train.py \
  --train_mode pretrain --T 1 --G 4 \
  --aam_margin 0.1 --aam_scale 30 \
  --epochs 20 --train_batch_size 128 \
  --wav2_path      /path/to/voxceleb2/dev/aac \
  --wav1_test_path /path/to/voxceleb1/test/wav \
  --annot_path     /path/to/veri_test_cleaned.txt \
  --musan_path     /path/to/musan \
  --rir_path       /path/to/RIRS_NOISES/simulated_rirs \
  --dns_path       /path/to/dns/noise \
  --output_dir exp --save_ckpt_name vam_ecapa_1s_g4_m0.1.pth
```

`--output_dir` must already exist. Only the TVAMSP module, ECAPA-TDNN and the AAM-softmax
classifier are trained; the WavLM backbone stays frozen.

Model options:

| Option | Default | Meaning |
|---|---|---|
| `--T` | 1 | training segment length in seconds (1, 2 or 3) |
| `--eval_T` | same as `--T` | test segment length in seconds |
| `--G` | 4 | number of archives |
| `--archive_len` | 149 | vectors per archive (`l2`) |
| `--aam_margin` / `--aam_scale` | 0.1 / 30 | AAM-softmax margin and scale |

Ablations of Table 4:

| Configuration | Flag |
|---|---|
| w/o VAM | `--no_vam` |
| Transformer w/o residual | `--no_transformer_residual` |
| w/o Transformer | `--no_transformer` |
| w/o attentive statistics | `--no_asp` |

Defaults worth knowing:

| Setting | Value |
|---|---|
| Optimizer | AdamW, gradient clipping at 1.0 |
| LR schedule | linear warm-up 1e-5 → 1e-4 over the first 20 % of steps, then exponential decay to 1e-5 |
| Loss | AAM-softmax + inter-top-k penalty (`k = 5`, margin 0.1) |
| Augmentation | applied with probability 0.6: reverb, MUSAN noise / speech / music, speech + music, DNS noise |
| Input | random crop of `T` seconds, peak-normalised; shorter utterances are zero-padded |
| Seed | 424 |

## Evaluation

`_train.py` evaluates on the trial list given by `--annot_path` every `--print_point` epochs and
again after the last epoch, then saves the final checkpoint. Each trial utterance is cropped to a
random segment of `--eval_T` seconds (default: `--T`) and trials are scored with cosine similarity.
The script reports EER and MinDCF (`P_target = 0.05`, `C_miss = C_fa = 1`).

To test a 1 s model on longer segments, train with `--T 1 --eval_T 2` or `--T 1 --eval_T 3`.

Notes:

- The test segment is cropped at a random position, so the numbers vary slightly between runs.
- `_train.py` evaluates one trial list per run. `VoxCelebTestDataset_EH` in `_dataloader.py` loads
  the Vox1-E and Vox1-H lists but is not wired into the script.
- There is no evaluation-only entry point yet; evaluation runs as part of training.

## Citation

```bibtex
@article{kang2026vamecapa,
  title   = {Beyond Short Segments: Expanding Speaker Embeddings with Vector Archives},
  author  = {Kang, Hyunku and Cho, Minkyu and Kim, Chanwoo},
  journal = {arXiv preprint arXiv:2609.25007},
  year    = {2026}
}
```

## Acknowledgements

`modules.py` is taken from [microsoft/unilm (WavLM)](https://github.com/microsoft/unilm/tree/master/wavlm),
released under the MIT License. ECAPA-TDNN follows Desplanques et al., 2020.
