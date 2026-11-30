# Hierarchical Multi-Head Attention for Evidence-Aware Fake News Detection

A PyTorch replication and extension of hierarchical multi-head attention for fake news classification. This project studies how claim text, retrieved evidence articles, publication sources, and social-media posts can be combined to classify a claim as **true** or **false**.

<div align="center">

<a href="NLP%201011%20Poster.pdf">
  <img src="NLP_1011_Poster.png" alt="NLP 1011 research poster" width="900">
</a>

</div>

## Research Overview

The implementation follows the evidence-aware design of the EACL 2021 **Hierarchical Multi-head Attentive Network (MAC)**: a claim is encoded, relevant documents are encoded hierarchically, and source information is incorporated before binary classification.

This repository provides:

- a five-fold experiment for **PolitiFact** and **Snopes**;
- a second implementation for the collected **FakeNewsNet+** dataset;
- article-evidence, tweet-evidence, and combined-evidence modes;
- source embeddings for claim publishers and evidence publishers;
- macro/micro F1, per-class precision/recall/F1, and AUC evaluation;
- checkpoint selection based on validation macro F1.

## Model

The MAC architecture has four stages:

1. **Text encoding**  
   Claims, evidence articles, and optional tweets are lowercased and tokenized with NLTK. GloVe 840B 300-dimensional vectors provide the initial word representations.

2. **Hierarchical sequence encoding**  
   Separate bidirectional LSTM encoders model the claim and document/tweet sequences.

3. **Hierarchical attention**  
   First-level attention identifies informative content within evidence items. Second-level attention aggregates those items into a claim-level representation.

4. **Binary classification**  
   A two-layer feed-forward classifier predicts whether the claim is true or false.

The `FakeNewsNet+` variant contains independent article and tweet branches, supporting article-only, tweet-only, or combined inference.

## Supported Data

| Dataset | Script | Split format | Evidence |
|---|---|---:|---|
| PolitiFact | `mac.py` | Five-fold TSV | Claim and retrieved web articles |
| Snopes | `mac.py` | Five-fold TSV | Claim and retrieved web articles |
| FakeNewsNet+ | `mac_tweet.py` | Train/validation/test JSON | Claim, retrieved articles, and tweets |

The repository includes mapped PolitiFact and Snopes splits under `dataset/`. The complete original data should be obtained according to its source license or terms. Runtime preprocessing creates pickle artifacts that are not committed.

### FakeNewsNet+

The collection utilities in `dataset/FakeNewsNet+/` reproduce an enhanced FakeNewsNet workflow with article, tweet, retweet, profile, and engagement collection support. The supplied CSV files provide the seed news metadata for Politifact and GossipCop.

Twitter/FakeNewsNet data may be incomplete or subject to API and redistribution restrictions. Consult the upstream [FakeNewsNet repository](https://github.com/KaiDMML/FakeNewsNet) and [Twitter/X developer terms](https://developer.twitter.com/) before collecting or redistributing social data.

## Repository Layout

```text
.
├── mac.py                 # MAC training/evaluation for PolitiFact and Snopes
├── mac_tweet.py           # MAC training/evaluation with article and tweet evidence
├── preprocess.py          # Tokenization and pickle generation for five-fold datasets
├── preprocess_tweet.py    # Tokenization and pickle generation for FakeNewsNet+
├── framework.jpeg         # Architecture overview
├── Untitled0.ipynb        # Exploratory notebook
└── dataset/
    ├── PolitiFact/
    ├── Snopes/
    └── FakeNewsNet+/
        ├── code/          # FakeNewsNet collection utilities
        └── dataset/       # Seed metadata CSV files
```

## Environment

Recommended environment:

- Python 3.8
- PyTorch 1.13
- CPU or CUDA-enabled GPU

Core dependencies:

```text
nltk==3.7
numpy==1.23.5
scikit_learn==1.1.3
torch==1.13.0
tqdm==4.64.1
transformers==4.24.0
```

Install the experiment dependencies:

```bash
python -m pip install -r dataset/FakeNewsNet+/requirements.txt
python -m pip install torch nltk numpy scikit-learn tqdm transformers
python -m nltk.downloader punkt
```

The collection utilities have their own historical requirements in `dataset/FakeNewsNet+/requirements.txt`.

## Data Preparation

Download the GloVe 840B 300d embeddings:

```bash
wget https://huggingface.co/stanfordnlp/glove/resolve/main/glove.840B.300d.zip
unzip glove.840B.300d.zip
```

Create any required pickle directories, then preprocess the mapped splits:

```bash
mkdir -p dataset/PolitiFact/pkl dataset/Snopes/pkl dataset/FakeNewsNet_plus/pkl

python preprocess.py --dataset PolitiFact --embeddings_file glove.840B.300d.txt
python preprocess.py --dataset Snopes --embeddings_file glove.840B.300d.txt
python preprocess_tweet.py --dataset FakeNewsNet_plus --embeddings_file glove.840B.300d.txt
```

Preprocessing generates:

- `embedding_weight.pt`
- claim pickle files;
- evidence-article pickle files;
- tweet pickle files for the FakeNewsNet+ path.

## Running Experiments

Run from the repository root.

### PolitiFact

```bash
python mac.py \
  --dataset PolitiFact \
  --use_post_sources \
  --use_article_sources \
  --mac_nhead_1 3 \
  --mac_nhead_2 1
```

The run uses five folds and reports pooled test metrics.

### Snopes

```bash
python mac.py \
  --dataset Snopes \
  --use_post_sources \
  --use_article_sources \
  --mac_nhead_1 5 \
  --mac_nhead_2 2
```

The Snopes runner explicitly disables claim-post-source embeddings in `mac.py`.

### FakeNewsNet+

```bash
python mac_tweet.py --dataset FakeNewsNet_plus
```

Useful ablation modes:

```bash
# Articles only
python mac_tweet.py --dataset FakeNewsNet_plus --only_article

# Tweets only
python mac_tweet.py --dataset FakeNewsNet_plus --only_tweet

# Save the best validation checkpoint
python mac_tweet.py --dataset FakeNewsNet_plus --save_model --save result
```

## Evaluation

The training scripts report:

- validation and test macro F1;
- final AUC;
- macro and micro F1;
- true/false precision;
- true/false recall;
- true/false F1.

For reproducible reporting, run multiple seeds and report mean and standard deviation rather than the result from one process. The repository's default random seed is `9`.

No benchmark values are embedded in this README because the repository does not include a verified consolidated experiment log or saved metric file.

## Training Parameters

Common options include:

| Option | Default | Description |
|---|---:|---|
| `--epochs` | `50` | Maximum training epochs |
| `--batch_size` | `32` | Training batch size |
| `--lr` | `1e-3` | Adam learning rate |
| `--early_stop` | `5` | Epochs without validation improvement |
| `--mac_dropout_doc` | `0.2` | Document-encoding dropout |
| `--mac_dropout_query` | `0.2` | Claim/query dropout |
| `--relevant_articles_num` | `30` | Maximum article documents per claim |
| `--relevant_tweets_num` | `50` | Maximum tweets per claim |
| `--device` | Auto-detected | CUDA is selected automatically by the scripts |

## Implementation Notes

- Labels are encoded internally as `true = 0` and `false = 1`.
- The GloVe matrix is frozen by default; pass `--unfreeze_embedding` to enable fine-tuning.
- PolitiFact and Snopes use 5-fold cross-validation.
- FakeNewsNet+ uses explicit train, validation, and test JSON splits.
- Checkpoint saving is optional and selected by validation macro F1.
- The scripts print detailed progress and final metrics to standard output.

## References

The project builds on:

- the hierarchical multi-head evidence-attention model described in Nguyen Vo and Kyumin Lee's EACL 2021 work;
- the DeClarE evidence-aware fake news detection implementation;
- the FakeNewsNet data repository and collection framework;
- GloVe pretrained word representations.

Original upstream projects and data sources should be cited according to their respective licenses and publication requirements.
