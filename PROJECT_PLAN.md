# Project Plan: Matrix-Weighted Graph Analysis of Llama Attention

## Objective

This project treats the self-attention mechanism of a decoder-only LLM as an input-dependent directed matrix-weighted graph over token positions. It then experimentally investigates layerwise trajectories of signed interaction and transformed-disagreement statistics. The aim is scientific analysis of internal representation processing, not the design of a consensus controller or an acceleration algorithm.

---

## 1. Matrix-weighted attention operator

For layer \(\ell\), query head \(h\), target token \(i\), and source token \(j\), define

\[
A_{ij}^{(\ell,h)}\bigl(\bar X^{(\ell)}\bigr)
=
\alpha_{ij}^{(\ell,h)}\bigl(\bar X^{(\ell)}\bigr)
W_O^{(\ell,[h])}W_V^{(\ell,[g(h)])}.
\]

The attention input is \(\bar X^{(\ell)}=\mathcal N_\ell(X^{(\ell)})\), where \(\mathcal N_\ell\) is RMSNorm for Llama. The directed message from token \(j\) to token \(i\) through head \(h\) is

\[
\Delta x_{i\leftarrow j}^{(\ell,h)}
=A_{ij}^{(\ell,h)}\bigl(\bar X^{(\ell)}\bigr)\bar x_j^{(\ell)}.
\]

Thus, token positions are vertices, attention routes are directed edges, and the edge weights are input-dependent matrix-valued operators. The edge operators are generally nonsymmetric and non-PSD.

---

## 2. Token connectivity

Aggregate the head-level operators as

\[
\mathcal A_{ij}^{(\ell)}
=
\sum_{h=1}^H A_{ij}^{(\ell,h)}.
\]

### Potential influence

\[
\rho_{ij}^{(\ell)}=\|\mathcal A_{ij}^{(\ell)}\|_2.
\]

For \(\tau_{\mathrm{op}}>0\):

- \(\rho_{ij}^{(\ell)}\ge\tau_{\mathrm{op}}\): token \(j\) has a **\(\tau\)-effective operator edge** to token \(i\).
- \(0<\rho_{ij}^{(\ell)}<\tau_{\mathrm{op}}\): **almost operator-disconnected**.
- \(\rho_{ij}^{(\ell)}=0\): **aggregate operator-disconnected**.

### Realized message influence

\[
\mu_{ij}^{(\ell)}
=
\|\mathcal A_{ij}^{(\ell)}\bar x_j^{(\ell)}\|_2.
\]

For \(\tau_{\mathrm{msg}}>0\):

- \(\mu_{ij}^{(\ell)}\ge\tau_{\mathrm{msg}}\): **realized-message connected**.
- \(0<\mu_{ij}^{(\ell)}<\tau_{\mathrm{msg}}\): **almost message-disconnected**.
- \(\mu_{ij}^{(\ell)}=0\): the current source state produces zero aggregate message.

In the implementation, exact aggregate operator norms are optional because they are expensive for all token pairs. A provable upper bound is used for screening, while realized-message influence is calculated exactly.

---

## 3. Signed energy-like function

Let

\[
d_{ij}^{(\ell)}=\bar x_i^{(\ell)}-\bar x_j^{(\ell)}.
\]

Define

\[
S_\ell
=
\frac{1}{HT}
\sum_{h=1}^H\sum_{i=1}^T\sum_{j=1}^T
(d_{ij}^{(\ell)})^\top
\operatorname{sym}(A_{ij}^{(\ell,h)})
 d_{ij}^{(\ell)}.
\]

This is a signed interaction functional, not a norm or a conventional nonnegative energy. The experiment stores \(S_\ell\), positive and negative contributions, and the absolute contribution to distinguish weak interactions from cancellation.

---

## 4. PSD surrogate graph and disagreement statistics

Define a head-level PSD surrogate

\[
B_{ij}^{(\ell,h)}
=
\alpha_{ij}^{(\ell,h)}(M^{(\ell,h)})^\top M^{(\ell,h)}\succeq0,
\qquad M^{(\ell,h)}=W_O^{(\ell,[h])}W_V^{(\ell,[g(h)])}.
\]

The resulting transformed-disagreement statistic is

\[
D_\ell
=
\frac{1}{HT}
\sum_{h,i,j}
\alpha_{ij}^{(\ell,h)}
\|M^{(\ell,h)}d_{ij}^{(\ell)}\|_2^2.
\]

Its scale-normalized counterpart is

\[
\widetilde D_\ell
=
\frac{1}{HT}
\sum_{h,i,j}
\alpha_{ij}^{(\ell,h)}
\left\|
\frac{M^{(\ell,h)}}{\|M^{(\ell,h)}\|_F+\varepsilon}
 d_{ij}^{(\ell)}
\right\|_2^2.
\]

These quantities measure disagreement visible through the value-output pathways. They do not preserve all directed attention-flow information and are therefore secondary analysis statistics rather than replacements for the original directed graph.

---

## 5. Llama 3.2 3B simulation

### Model-B protocol

For each one-sentence prompt:

1. Generate one deterministic, one-paragraph Llama answer.
2. Concatenate the chat-template prompt sequence and generated continuation.
3. Replay the completed transcript in one teacher-forced causal forward pass.
4. Extract layerwise RMSNorm attention inputs, attention-residual/pre-MLP states, attention matrices, connectivity summaries, and \(S_\ell,D_\ell,\widetilde D_\ell\).

### Single-run script

`analyze_single_sequence.py` performs one question-answer run and exports:

- `llm_info.txt`
- `token_set_result.txt`
- `states_pre_mlp.npz`
- `attention_probabilities.npz`
- `connectivity_by_layers.xlsx`
- `energy_by_layers.xlsx`

### Cohort script

`run_cohort_experiment.py` uses `prompts_80.json` and runs the analysis pipeline for \(n\) distinct prompts. It produces three required trajectory plots:

- `S_l_trajectories.png`
- `D_l_trajectories.png`
- `D_l_tilde_trajectories.png`

Each plot contains one trajectory per prompt as well as a mean and approximate 95% confidence interval overlay.

### Primary empirical questions

1. Are \(S_\ell,D_\ell,\widetilde D_\ell\) trajectories reproducible across different prompts?
2. Does a systematic early/middle/late-layer profile arise?
3. Do prompt classes with different semantic or structural demands exhibit different profiles?
4. Do connectivity statistics co-vary with the disagreement statistics?

A decrease in \(D_\ell\) is interpreted as reduced transformed discrepancy in attention-visible feature directions, not full token consensus. An increase can be equally informative, reflecting token-role specialization or output-relevant feature separation.
