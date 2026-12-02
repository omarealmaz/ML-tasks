# English-French Neural Machine Translation (LSTM & Luong Attention)

Sequence-to-sequence English-to-French neural machine translation built with Keras/TensorFlow, language-specific BPE tokenizers, dot-product attention (`--attn`), and length-normalised beam search on IWSLT 2017.

[![Python](https://img.shields.io/badge/Python-3.14.4-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22.0--rc1-orange.svg)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-Unspecified-lightgrey.svg)](#acknowledgements-and-license)

## Summary

This project implements and compares two English-to-French neural machine translation (NMT) models in Keras/TensorFlow trained on the IWSLT 2017 dataset (`IWSLT/iwslt2017`, `iwslt2017-en-fr`) via Hugging Face `datasets`:

1. **Baseline LSTM Encoder-Decoder (`runs/main/`, `19,549,824` params):** Compresses the entire English sentence into a single `(h, c)` hidden/cell state pair passed to the decoder.
2. **LSTM Encoder-Decoder with Attention (`runs/attn/`, `--attn`, `20,336,768` params):** Exposes all encoder hidden states to the decoder via dot-product attention (`layers.Attention`), lifting test set scores from **`8.6` to `23.4` BLEU** and **`29.1` to `47.8` chrF** (`k=4` beam search on 300 test sentences).

Both models use separate 16,000-token Byte-Pair Encoding (BPE) tokenizers built with `tokenizers`, train with teacher forcing on a Google Colab GPU, and support both greedy decoding and length-normalised beam search at inference time.

## Table of Contents

- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Step-by-Step Guide (Quick Start)](#step-by-step-guide-quick-start)
  - [1. Clone and Set Up a Virtual Environment](#1-clone-and-set-up-a-virtual-environment)
  - [2. Install Dependencies](#2-install-dependencies)
  - [3. Run Sanity Checks](#3-run-sanity-checks)
  - [4. Get a Model (Download Pretrained Weights or Train)](#4-get-a-model-download-pretrained-weights-or-train)
  - [5. Translate Your Own Sentences](#5-translate-your-own-sentences)
  - [6. Evaluate on the Test Set](#6-evaluate-on-the-test-set)
- [Results](#results)
- [Sample Translations (Baseline vs. Attention)](#sample-translations-baseline-vs-attention)
- [Limitations and What I Learned](#limitations-and-what-i-learned)
- [Future Work](#future-work)
- [Acknowledgements and License](#acknowledgements-and-license)

## How It Works

```mermaid
flowchart LR
    subgraph Encoder
        EN["English Tokens ([START] ... [END], [PAD]=0)"] --> E_EMB["Embedding (16000 -> 256, mask_zero=True)"]
        E_EMB --> E_DROP["Dropout (0.2)"]
        E_DROP --> E_LSTM["Encoder LSTM (512 units)"]
    end

    E_LSTM -- "Final states (h, c)" --> D_LSTM
    E_LSTM -- "All encoder states (--attn only)" --> ATTN

    subgraph Decoder
        FR["French Tokens ([START] ...)"] --> D_EMB["Embedding (16000 -> 256, mask_zero=True)"]
        D_EMB --> D_DROP["Dropout (0.2)"]
        D_DROP --> D_LSTM["Decoder LSTM (512 units, init: h, c)"]
        D_LSTM --> PROJ["attn_proj Dense (512, no bias) (--attn)"]
        PROJ --> ATTN["Dot-Product Attention (query, memory)"]
        D_LSTM --> CAT["Concatenate (dec_seq, context)"]
        ATTN --> CAT
        CAT --> ATT_D["att_dense (512, tanh) + Dropout (0.2)"]
        ATT_D --> DENSE["Dense (16000 French Vocab)"]
        D_LSTM -. "Baseline path (no --attn)" .-> DENSE
        DENSE --> OUT["Next-Token Logits"]
    end
```

### Architecture and Tokenization

- **Tokenization (`data.py`):** Separate BPE tokenizers (vocabulary size `16,000` each) are trained on the English and French training text using `tokenizers` with `Metaspace` pre-tokenization/decoding and special tokens `[PAD]=0`, `[UNK]=1`, `[START]=2`, and `[END]=3`. Pairs are length-filtered to `0 < len(en) <= 40` and `0 < len(fr) <= 39` (`204,796` of `232,825` training pairs kept; `748` of `890` validation pairs kept).
- **Baseline Encoder-Decoder (`build_models` in `model.py`):**
  - Encoder: `Embedding(16000, 256, mask_zero=True)` → `Dropout(0.2)` → `LSTM(512, return_state=True)` returning final `(h, c)`.
  - Decoder: `Embedding(16000, 256, mask_zero=True)` → `Dropout(0.2)` → `LSTM(512, return_sequences=True, return_state=True)` initialised with `(h, c)` → `Dense(16000)` logits.
- **Attention Encoder-Decoder (`build_attn_models` in `model.py`, enabled with `--attn`):**
  - Encoder adds `return_sequences=True`, returning `enc_out` (`(B, T, 512)`) alongside `(h, c)`.
  - At each decoder step, `attn_proj` (`Dense(512, use_bias=False)`) projects decoder hidden states into the encoder state space, `layers.Attention` computes dot-product attention between the projected decoder queries and `enc_out`, `Concatenate` joins `[dec_seq, context]`, `att_dense` (`Dense(512, activation='tanh')`) + `Dropout(0.2)` produces the attentional representation, and `dec_out` (`Dense(16000)`) outputs next-token logits.

### Teacher Forcing (Training) vs. Autoregressive Decoding (Inference)

- **Training (Teacher Forcing):** In `train.py`, the decoder takes the ground-truth French sequence shifted by one step (`[START] + french` as `dec_in`, `french + [END]` as `dec_out`). The model minimises `SparseCategoricalCrossentropy(from_logits=True, ignore_class=0)` using `Adam(lr=1e-3, clipnorm=1.0)`, with `ModelCheckpoint`, `CSVLogger`, `EarlyStopping(patience=3, restore_best_weights=True)`, and `ReduceLROnPlateau(factor=0.5, patience=1)` monitoring `val_loss`.
- **Inference (Autoregressive Decoding):** `model.py` shares trained layer objects with a one-shot `encoder_model` and a single-step `step_model` (`[tok, h, c]` for baseline, or `[tok, h, c, enc_out]` for attention). `Translator` in `translate.py` reads `runs/<run>/hparams.json` (`"attn": true/false`) and automatically selects the right architecture for `translate.py`, `evaluate.py`, and `chat.py`.

### Why Length Normalisation Is Used in Beam Search

Each decoding step adds a log-probability ($\le 0$) to a hypothesis's cumulative score, so longer translations accumulate more negative terms and are penalised relative to shorter ones. In `translate.py`, candidates are ranked by `score / (len(tokens) ** alpha)` with `alpha=0.7`, balancing hypothesis scores across different output lengths.

## Project Structure

```text
.
├── config.py                  # Hyperparameters (MAX_LEN=40, VOCAB_SIZE=16000, EMB_DIM=256, UNITS=512) & path helpers
├── data.py                    # IWSLT 2017 dataset loader, BPE tokenizer training/loading, padding, tf.data pipeline
├── model.py                   # Baseline (build_models) and attention (build_attn_models) Keras models
├── train.py                   # CLI training script (--run, --attn, --epochs, --overfit, etc.)
├── translate.py               # Translator class (greedy decoding & length-normalised beam search) + CLI
├── evaluate.py                # Corpus BLEU and chrF evaluation script using sacreBLEU
├── tests.py                   # Sanity checks for padding IDs, decoder shift, tokenization, shapes, and masking
├── chat.py                    # Interactive CLI translation prompt comparing greedy and beam outputs
├── requirements.txt           # Pinned Python dependencies
├── assets/
│   ├── loss_curve.png         # Baseline training/validation loss curve (from runs/main/loss_curve.png)
│   └── attn_loss_curve.png    # Attention training/validation loss curve (from runs/attn/loss_curve.png)
├── runs/
│   ├── attn/                  # Attention run (best.weights.h5, tokenizers, hparams.json, train_log.csv, loss_curve.png)
│   ├── main/                  # Baseline run (best.weights.h5, tokenizers, hparams.json, train_log.csv, loss_curve.png)
│   ├── overfit/               # Overfit sanity-test run (drop=0.0, 150 epochs)
│   └── test/                  # Tokenizers generated by tests.py
└── old'/                      # Earlier prototype scripts kept for reference
```

## Step-by-Step Guide (Quick Start)

### 1. Clone and Set Up a Virtual Environment

```bash
git clone <your-repo-url>
cd nmt
python -m venv .venv
```

Activate the virtual environment:

- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```
- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```

### 2. Install Dependencies

Install the pinned packages from [requirements.txt](requirements.txt) (tested on Python `3.14.4` and TensorFlow `2.22.0-rc1`):

```bash
pip install -r requirements.txt
```

### 3. Run Sanity Checks

Verify dataset loading, BPE round-tripping, decoder shifting, model shapes, and padding-mask loss math:

```bash
python tests.py
```

> [!NOTE]
> The first time you run `tests.py`, `train.py`, or `evaluate.py`, Hugging Face `datasets` downloads `IWSLT/iwslt2017` (`iwslt2017-en-fr`) and caches it locally.

### 4. Get a Model (Download Pretrained Weights or Train)

#### Option A: Download Pretrained Weights (Recommended for Trying Inference)

Because the model checkpoints (`~235–244 MB` each) exceed GitHub's standard file-size limit, `best.weights.h5` for both **`attn`** and **`main`** are attached in the repository's **GitHub Issues** (and/or Releases):

1. Open the repository's **Issues** tab on GitHub and download the weight files:
   - **Attention model (recommended):** place `best.weights.h5` inside `runs/attn/best.weights.h5`
   - **Baseline model:** place `best.weights.h5` inside `runs/main/best.weights.h5` (or download the `v1.0` baseline release asset):
     ```bash
     mkdir -p runs/main runs/attn
     wget -O runs/main/best.weights.h5 https://github.com/omarealmaz/ML-tasks-ST/releases/download/v1.0/best.weights.h5
     ```
2. Make sure each run folder also contains its `en_tok.json`, `fr_tok.json`, and `hparams.json` (already included in `runs/attn/` and `runs/main/` in this repository).

#### Option B: Train From Scratch

Train the **attention model** (`--attn`, recommended):

```bash
python train.py --run attn --attn
```

Or train the **baseline model** (without attention):

```bash
python train.py --run main
```

If you are on a CPU and just want a fast smoke test before running a full GPU training session on Colab:

```bash
python train.py --run smoke --attn --n 2000 --epochs 2
```

**Useful `train.py` CLI options:**

| Flag | Default | Description |
| --- | --- | --- |
| `--run` | `main` | Output subdirectory under `runs/` |
| `--attn` | `False` | Enable dot-product attention (`build_attn_models`) |
| `--n` | `None` (all) | Limit number of raw training pairs |
| `--epochs` | `20` | Maximum training epochs |
| `--batch` | `128` | Training batch size |
| `--units` | `512` | LSTM hidden state size (with `EMB_DIM = 256`) |
| `--vocab` | `16000` | BPE vocabulary size per language |
| `--drop` | `0.2` | Dropout rate |
| `--overfit` | `False` | Sanity check mode (`drop=0.0`, no early stopping) |

### 5. Translate Your Own Sentences

Translate custom English text using the attention model (pass `--run main` to use the baseline instead):

```bash
python translate.py --run attn --text "Hello, how are you?" "Where is the nearest train station?"
```

Run `translate.py` on its built-in sample sentences:

```bash
python translate.py --run attn
```

Or launch an interactive prompt (prints both greedy and beam `k=4` outputs; enter an empty line to quit):

```bash
python chat.py attn
```

### 6. Evaluate on the Test Set

Run `sacreBLEU` evaluation (`BLEU` and `chrF`) on 300 sampled test sentences (`SEED = 42`):

```bash
python evaluate.py --run attn --split test --n 300
```

Additional flags:
- `--k 4`: set beam width (default `4`)
- `--no-beam`: evaluate greedy decoding only (much faster on CPU)
- `--max-src-len 40`: evaluate only sentences up to `N` English BPE tokens

## Results

Both full models were trained on the IWSLT 2017 English-French dataset (`204,796` filtered training pairs, `748` filtered validation pairs, `MAX_LEN = 40`, `VOCAB_SIZE = 16,000`, `EMB_DIM = 256`, `UNITS = 512`, `dropout = 0.2`) on a Google Colab GPU, and evaluated on the same `300` test sentences (`SEED = 42`, sampled from `8,597` test pairs).

### Test Set Comparison (`sacreBLEU`, `N = 300`)

| Model | Run | Params | Decoding Strategy | Beam Width ($k$) | BLEU | chrF |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline LSTM | `runs/main/` | `19,549,824` | Greedy | `1` | `7.9` | `29.0` |
| Baseline LSTM | `runs/main/` | `19,549,824` | Beam Search ($\alpha = 0.7$) | `4` | `8.6` | `29.1` |
| **LSTM + Attention (`--attn`)** | `runs/attn/` | `20,336,768` | **Greedy** | `1` | **`21.4`** | **`45.6`** |
| **LSTM + Attention (`--attn`)** | `runs/attn/` | `20,336,768` | **Beam Search ($\alpha = 0.7$)** | `4` | **`23.4`** | **`47.8`** |

Adding dot-product attention improves test **BLEU by `+13.5` (greedy) / `+14.8` (beam)** and **chrF by `+16.6` (greedy) / `+18.7` (beam)** with only `~4%` more parameters (`+786,944` weights).

### Training Curves

| Baseline (`runs/main/`) | Attention (`runs/attn/`) |
| :---: | :---: |
| ![Baseline training and validation loss curve](assets/loss_curve.png) | ![Attention training and validation loss curve](assets/attn_loss_curve.png) |

### Run Summary

| Run | Attention | Dropout | Epochs | Final Train Loss | Best / Final Val Loss | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `runs/main/` | `False` | `0.2` | `14` (`0`–`13`, early stopped) | `2.2444` | `3.7425` (best at epoch `10`) / `3.7476` | Full training set (`204,796` filtered pairs) |
| `runs/attn/` | `True` | `0.2` | `20` (`0`–`19`) | `1.8816` | `2.9719` (best at epoch `17`) / `2.9751` | Full training set (`204,796` filtered pairs) |
| `runs/overfit/` | `False` | `0.0` | `150` (`0`–`149`) | `0.0453` | `8.3123` (epoch `0`) / `14.1526` | `--overfit` memorisation sanity check |

## Sample Translations (Baseline vs. Attention)

All examples below are actual beam (`k=4`) outputs on sentences from the IWSLT 2017 `test` split (`SEED = 42`):

| English Source | Reference (French) | Baseline Beam (`runs/main/`) | Attention Beam (`runs/attn/`) |
| --- | --- | --- | --- |
| Now, this sounds crazy, right? | Cela paraît incroyable, non? | Ça sonne bien, n'est-ce pas ? | Ça a l'air fou, n'est-ce pas ? |
| This is an amazing story and adventure for you to go on. | Cela devient une histoire extraordinaire et une aventure à vivre. | C'est une histoire incroyable et amusante pour vous joindre. | C'est une histoire incroyable et aventure. |
| Now we talk about water wars. | Nous parlons des guerres de l'eau. | Maintenant, nous parlons de pollution de pluie. | Maintenant nous parlons de guerre à l'eau. |
| The reason they're often subject to various kinds of surgeries is because they threaten our social categories. | La raison pour laquelle ils subissent souvent différentes opérations est qu'ils menacent nos catégories sociales. | La raison pour laquelle ils sont nombreux experts en groupement particulièrement, parce que les systèmes socio-économiques. | La raison pour laquelle ils sont souvent à différents types d'opérations sont parce qu'ils menacent nos catégories sociales. |
| I didn't know the future of Emma's career, and no one knows the future of work, but I do know this: Identity capital begets identity capital. | Je ne savais pas quel serait la carrière future d'Emma, personne ne connaît son avenir professionnel mais je sais ceci : le capital identitaire génère le capital identitaire. | Je ne connaissais pas le futur de la comédie et peut-être pas le cas, mais je ne savais pas que le système de Higgs a la biologie et la collaboration. | Je ne savais pas le futur de Emma la carrière, et personne ne sait le futur du travail, mais je sais ceci : Idorsité capitale. |
| and never let go -- that small girl now living in San Francisco and speaking to you today? | et ne l'ont jamais lâchée - cette petite fille qui vit maintenant à San Francisco et qui s'adresse à vous aujourd'hui? | et ne jamais y aller plus loin, et je me suis demandé pourquoi je vais vous parler de Mars ? | et ne laisserait jamais -- que petite fille vit dans San Francisco et parler à vous aujourd'hui aujourd'hui ? |

Notice how attention preserves core semantics and named entities across longer clauses (`menacent nos catégories sociales`, `San Francisco`, `petite fille`, `guerre à l'eau`, `futur du travail`, `Ça a l'air fou`) where the baseline bottleneck vector hallucinated unrelated words (`Mars`, `pollution de pluie`, `système de Higgs`).

## Limitations and What I Learned

### Known Limitations

- **Source truncation at `40` tokens:** Sequences longer than `MAX_LEN = 40` BPE tokens are truncated in `Translator._src`, so very long multi-clause sentences (such as the 50+ token IPCC paragraph in `test`) lose trailing content.
- **Unidirectional encoder & single-layer LSTM:** The encoder processes tokens left-to-right only; rare/capitalised terms and multi-clause agreement can still break down (e.g., `Idorsité capitale`, repeated `aujourd'hui`).
- **Keras LSTM mask warning:** `Embedding(..., mask_zero=True)` attaches a mask that `enc_lstm` / `dec_lstm` does not propagate past the LSTM in this Keras setup, meaning `layers.Attention` does not receive an explicit padding mask on `memory` when decoding short unpadded sequences vs. batched padded training sequences.

### What I Learned

- **Attention removes the fixed-state bottleneck:** Letting the decoder attend dynamically over every encoder timestep (`enc_out`) raised `k=4` test BLEU from `8.6` to `23.4` (`+14.8` BLEU) and lowered best validation loss from `3.7425` to `2.9719`.
- **BPE & masking hygiene:** Keeping `[PAD]=0` aligned with `SparseCategoricalCrossentropy(..., ignore_class=0)` prevents padding tokens from skewing the training loss (`tests.py` verifies `keras_loss == real-token mean`).
- **Training vs. inference separation:** Teacher forcing trains efficiently over full padded sequences, whereas inference splits shared Keras layers into a one-shot `encoder_model` and an autoregressive `step_model`.
- **Beam search & length normalisation:** Length normalisation (`alpha=0.7`) improves test BLEU over greedy decoding on both models (`7.9` → `8.6` baseline; `21.4` → `23.4` attention).

## Future Work

- **Bidirectional encoder + attention masking:** Use a `Bidirectional(LSTM(...))` encoder and pass explicit source padding masks into `layers.Attention`.
- **Attention weight visualisation:** Return attention scores from `step_model` to plot English-to-French alignment heatmaps.
- **Transformer architecture:** Replace the LSTM encoder-decoder with multi-head self-attention and cross-attention for better parallelism and long-range fidelity.
- **PyTorch version:** Re-implement the pipeline in PyTorch for direct framework comparison and batched beam search.

## Acknowledgements and License

- **Dataset:** [IWSLT 2017 English-French (`IWSLT/iwslt2017`, `iwslt2017-en-fr`)](https://huggingface.co/datasets/IWSLT/iwslt2017)
- **Libraries & Compute:** TensorFlow/Keras (`2.22.0rc1`), Hugging Face `datasets` (`3.6.0`), Hugging Face `tokenizers` (`0.23.3`), `sacrebleu` (`2.6.0`), `numpy` (`2.5.5`), `matplotlib` (`3.11.2`), `tqdm` (`4.70.1`), and Google Colab GPU
- **License:** No `LICENSE` file is currently present in this repository (add a `LICENSE` file and update the badge at the top if publishing openly).
