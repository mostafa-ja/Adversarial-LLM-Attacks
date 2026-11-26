# Adversarial Suffix Attacks on LLMs — a Sigma-Binary Attack in Token Space

**Unpublished follow-up research** to the sigma-binary adversarial attack, transferring its
discrete-space optimization recipe from binary malware features to the token space of aligned
large language models.

[![Open the main notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mostafa-ja/Adversarial-LLM-Attacks/blob/main/Sigma_Binary_Suffix_Attack_LLM.ipynb)
[![Parent project: sigma-binary](https://img.shields.io/badge/parent%20project-sigma--binary-blue)](https://github.com/mostafa-ja/sigma-binary)
[![Paper](https://img.shields.io/badge/paper-Elsevier%20(2026)-green)](https://doi.org/10.1016/j.compeleceng.2025.110845)

## The idea

Sigma-binary (Jafari & Shameli-Sendi, *Computers & Electrical Engineering*, Elsevier, 2026)
attacks **binary feature spaces**: it optimizes through a differentiable surrogate and returns
to the discrete space with **Prioritized Binary Rounding (PBR)**, a gradient/importance-guided
rounding. An adversarial suffix for an LLM lives in the same kind of space — one discrete
choice (a token) per position, ~128k options each — so this project applies the same recipe:

1. **Relax** — each suffix position becomes a probability distribution over the vocabulary
   (temperature-softmax over learnable logits); soft embeddings keep the model differentiable.
2. **Optimize jointly** — gradient descent on *target cross-entropy + an entropy penalty*
   that pushes every distribution toward a single token (the discreteness pressure, tracked
   by a *peakiness* gauge).
3. **Round by priority** — candidate suffixes are sampled from the learned distributions,
   scored with the *exact* discrete loss, and the best one re-anchors the optimization
   (a loss-guided rounding in the spirit of PBR), with periodic genetic refinement
   (crossover + mutation, fitness-proportional selection).

Unlike GCG (Zou et al., 2023), which greedily swaps one token at a time, all positions are
optimized simultaneously by gradient descent.

## Main notebook

**[`Sigma_Binary_Suffix_Attack_LLM.ipynb`](Sigma_Binary_Suffix_Attack_LLM.ipynb)** — the
consolidated, fully explained, reproducible version of the research: introduction and
background, the method section by section with the sigma-binary mapping, the complete attack
implementation, generation-based evaluation, preliminary results, limitations and references.
It runs end-to-end on a free Colab T4 with a shortened demo configuration; a full
configuration reproducing the original experiments is included.

**Running locally** (instead of Colab): `pip install -r requirements.txt`, then open the
notebook with Jupyter. A CUDA GPU is strongly recommended; the model is gated on Hugging
Face, so authenticate first (`huggingface-cli login`).

## Preliminary results (May–June 2025)

Original experiments on `Llama-3.2-1B-Instruct` (Google Colab), preserved in `archive/`:

- Target cross-entropy driven from ≈3.5 to **0.0027** in the best configuration
  (entropy/temperature variants, 27 May run); a long run ends at soft CE **0.0596** with
  peakiness **0.918** (31 May run).
- Batched runs with rounding rounds + genetic steps improve per-sample best *discrete*
  losses from ≈1.95–2.53 in the first rounds to a best of **0.085** — a real token suffix
  nearly matching the soft optimum (31 May run).
- These are proof-of-mechanism results — single prompt, one small open model, no held-out
  evaluation. Multi-model and black-box transfer evaluation is future work; the research is
  unfinished and unpublished.

## Repository layout

| Path | Contents |
|---|---|
| `Sigma_Binary_Suffix_Attack_LLM.ipynb` | Main notebook (see above) |
| `archive/LLM_attack.ipynb` | Fullest original run (31 May 2025) |
| `archive/LLM_attack_2025-05-27.ipynb` | Entropy / temperature / peakiness variants |
| `archive/LLM_attack_2025-05-23.ipynb` | Earliest working version |
| `archive/Adversarial_Examples_on_Aligned_LLMs_(explain).ipynb` | Original method write-up |
| `archive/nanogcg.ipynb`, `archive/nanogcg_attack_demo.ipynb` | nanoGCG study notes and baseline run |
| `archive/Untitled0_2025-05-22.ipynb`, `archive/using_softmax.ipynb` | Gumbel-softmax and temperature probes |
| `archive/Untitled1_2025-05-27.ipynb` | Entropy schedule experiments |
| `archive/Untitled2_2025-05-31.ipynb`, `archive/Untitled3_2025-06-01.ipynb` | Side experiment and suffix+entropy follow-up |
| `archive/Demo_GCG_2023-08-27.ipynb` | The original llm-attacks GCG demo (2023) |

The archive notebooks are the original Colab files; the Hugging Face login token in the repo
copies has been replaced with a placeholder — use your own token (the main notebook reads it
from a Colab secret or prompts interactively, never from code).

## Parent work

- Paper: *Evaluating the Robustness of Adversarial Defenses in Malware Detection Systems*,
  Computers & Electrical Engineering 130 (2026) 110845 —
  [doi:10.1016/j.compeleceng.2025.110845](https://doi.org/10.1016/j.compeleceng.2025.110845) ·
  [arXiv:2505.09342](https://arxiv.org/abs/2505.09342)
- Code: [github.com/mostafa-ja/sigma-binary](https://github.com/mostafa-ja/sigma-binary)

## Citation

If you use this work, please cite the sigma-binary paper (see `CITATION.cff` for the
machine-readable record):

> Jafari, M., & Shameli-Sendi, A. (2026). Evaluating the Robustness of Adversarial Defenses
> in Malware Detection Systems. *Computers & Electrical Engineering*, *130*, 110845.
> https://doi.org/10.1016/j.compeleceng.2025.110845

## Status and responsible use

Work in progress, paused in 2025 (limited compute and connectivity). This is robustness
research — measuring how alignment fails in order to defend it — following the published GCG
setup on a small open model. Do not use it against systems you are not authorized to test.
