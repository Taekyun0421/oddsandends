# LLM Self-Attention의 Directed Matrix-Weighted Graph 정식화

## 0. 적용 범위와 표기

본 정식화는 causal decoder-only Transformer의 한 forward pass를 대상으로 한다. Llama 3.2 3B Instruct는 pre-norm 구조의 RMSNorm과 grouped-query attention(GQA)을 사용하므로, 일반적인 LayerNorm 표기 대신 정규화 연산을

\[
\bar X^{(\ell)} = \mathcal N_\ell\bigl(X^{(\ell)}\bigr)
\]

로 둔다. Llama에서 \(\mathcal N_\ell\)은 RMSNorm이다.

- \(\ell=1,\dots,L\): Transformer layer index
- \(h=1,\dots,H\): query attention head index
- \(g(h)\): query head \(h\)가 공유하는 KV-head index
- \(i,j\in\{1,\dots,T\}\): token position
- \(C\): hidden/residual dimension
- \(d_h\): head dimension
- \(\bar x_i^{(\ell)}\in\mathbb R^C\): token \(i\)의 attention input representation

Causal attention에서는 \(j>i\)가 mask되므로, token \(i\)는 \(j\le i\)인 token만 참고한다.

---

## 1. Attention operator와 directed matrix-weighted edge

한 attention head \(h\)에서 value-output pathway를

\[
M^{(\ell,h)}
:=
W_O^{(\ell,[h])}W_V^{(\ell,[g(h)])}
\in\mathbb R^{C\times C}
\]

로 정의한다. 여기서 \(W_O^{(\ell,[h])}\in\mathbb R^{C\times d_h}\)는 output projection에서 head \(h\)에 대응하는 column block이고, \(W_V^{(\ell,[g(h)])}\in\mathbb R^{d_h\times C}\)는 해당 query head가 사용하는 value projection block이다.

Attention probability를 \(\alpha_{ij}^{(\ell,h)}(\bar X^{(\ell)})\)라고 하면, token \(j\to i\)의 head-level matrix-valued edge operator를

\[
\boxed{
A_{ij}^{(\ell,h)}\bigl(\bar X^{(\ell)}\bigr)
:=
\alpha_{ij}^{(\ell,h)}\bigl(\bar X^{(\ell)}\bigr)
M^{(\ell,h)}
}
\]

로 둔다.

이때 token \(j\)가 token \(i\)의 attention residual에 주는 head-level message는

\[
\Delta x_{i\leftarrow j}^{(\ell,h)}
=
A_{ij}^{(\ell,h)}\bigl(\bar X^{(\ell)}\bigr)
\bar x_j^{(\ell)}.
\]

실제 연산 순서를 드러내면

\[
\Delta x_{i\leftarrow j}^{(\ell,h)}
=
W_O^{(\ell,[h])}
\left[
\alpha_{ij}^{(\ell,h)}(\bar X^{(\ell)})
W_V^{(\ell,[g(h)])}\bar x_j^{(\ell)}
\right].
\]

\(\alpha_{ij}\)는 scalar이므로 위 식은 \(\alpha_{ij}W_OW_V\bar x_j\)와 동치이다.

모든 head를 합친 multi-head aggregate operator는

\[
\boxed{
\mathcal A_{ij}^{(\ell)}\bigl(\bar X^{(\ell)}\bigr)
:=
\sum_{h=1}^{H}
A_{ij}^{(\ell,h)}\bigl(\bar X^{(\ell)}\bigr)
}
\]

이다. 따라서 multi-head aggregate message는

\[
\Delta x_{i\leftarrow j}^{(\ell)}
=
\mathcal A_{ij}^{(\ell)}\bigl(\bar X^{(\ell)}\bigr)
\bar x_j^{(\ell)}.
\]

이로부터 고정된 input과 layer에 대해 token positions를 vertex로, \(j\to i\)를 directed edge로, \(A_{ij}^{(\ell,h)}\)를 matrix-valued edge operator로 하는 **input-dependent directed matrix-weighted attention-flow graph**를 정의한다.

> 주의: \(A_{ij}^{(\ell,h)}\)는 일반적으로 nonsymmetric이며 PSD일 필요가 없다. 따라서 이것은 교과서의 symmetric-PSD matrix-weighted graph와 구별되는 확장 setting이다.

---

## 2. Token connectivity 정의

### 2.1 Potential influence

Potential influence는 source token state와 무관하게 edge가 가질 수 있는 최대 선형 gain을 뜻한다.

\[
\rho_{ij}^{(\ell)}
:=
\left\|
\mathcal A_{ij}^{(\ell)}\bigl(\bar X^{(\ell)}\bigr)
\right\|_2.
\]

threshold \(\tau_{\mathrm{op}}>0\)에 대해,

\[
\boxed{
j\xrightarrow[\ell]{\tau_{\mathrm{op}},\mathrm{op}} i
\quad\Longleftrightarrow\quad
\rho_{ij}^{(\ell)}\ge \tau_{\mathrm{op}}
}
\]

이면 token \(j\)가 token \(i\)에 **\(\tau\)-effectively connected**라고 한다. 즉, token \(j\) has a \(\tau\)-effective operator edge to token \(i\).

\[
0<\rho_{ij}^{(\ell)}<\tau_{\mathrm{op}}
\]

이면 **almost disconnected**라고 부른다.

\[
\rho_{ij}^{(\ell)}=0
\]

이면 aggregate operator가 영행렬이므로, 모든 source state에 대해 aggregate message가 0이다. 이 경우 **operator-disconnected**라고 한다.

> 중요한 보정: \(\mathcal A_{ij}=0\)은 모든 head의 message가 각각 0이라는 뜻은 아니다. 여러 head contribution이 aggregate level에서 상쇄될 수도 있다. 따라서 이는 "aggregate operator-disconnected"를 뜻한다.

### 2.2 Realized message influence

현재 forward pass에서 token \(j\)가 실제로 전달한 message의 크기는

\[
\mu_{ij}^{(\ell)}
:=
\left\|
\mathcal A_{ij}^{(\ell)}\bigl(\bar X^{(\ell)}\bigr)
\bar x_j^{(\ell)}
\right\|_2.
\]

threshold \(\tau_{\mathrm{msg}}>0\)에 대해,

\[
\boxed{
j\xrightarrow[\ell]{\tau_{\mathrm{msg}},\mathrm{msg}}i
\quad\Longleftrightarrow\quad
\mu_{ij}^{(\ell)}\ge \tau_{\mathrm{msg}}
}
\]

이면 **realized-message connected**라고 한다.

\[
0<\mu_{ij}^{(\ell)}<\tau_{\mathrm{msg}}
\]

이면 **almost message-disconnected**,

\[
\mu_{ij}^{(\ell)}=0
\]

이면 현재 input \(\bar x_j\)에 대해서는 realized message가 0인 것이다. 이 경우 \(\mathcal A_{ij}\ne0\)일 수도 있으며, \(\bar x_j\in\ker(\mathcal A_{ij})\)인 경우가 대표적이다.

### 2.3 구현상의 계산 주의점

\(\rho_{ij}=\|\mathcal A_{ij}\|_2\)를 모든 token pair에 대해 정확히 계산하는 것은 3B 모델에서 비용이 매우 크다. 따라서 코드에는 다음 두 모드를 둔다.

1. `upper_bound` 모드: 
\[
\rho_{ij}\le \sum_h \alpha_{ij}^{(\ell,h)}\|M^{(\ell,h)}\|_2
\]
을 이용한 screening upper bound.
2. `power` 모드: 상위 candidate edge에 대해 power iteration으로 \(\|\mathcal A_{ij}\|_2\)를 근사.

Cohort 실험에서는 realized-message connectivity를 primary statistic으로, operator upper bound를 screening statistic으로 쓰는 것이 계산상 현실적이다.

---

## 3. Signed energy-like function

pairwise normalized state difference를

\[
d_{ij}^{(\ell)}
:=
\bar x_i^{(\ell)}-
\bar x_j^{(\ell)}
\]

로 둔다. Directed edge operator의 skew-symmetric part는 quadratic form에서 사라지므로,

\[
d^\top A d=d^\top\operatorname{sym}(A)d,
\qquad
\operatorname{sym}(A)=\frac{A+A^\top}{2}.
\]

Layer \(\ell\)의 signed attention interaction functional은

\[
\boxed{
S_\ell
=
\frac{1}{HT}
\sum_{h=1}^{H}
\sum_{i=1}^{T}
\sum_{j=1}^{T}
\left(d_{ij}^{(\ell)}\right)^\top
\operatorname{sym}\left(A_{ij}^{(\ell,h)}\right)
 d_{ij}^{(\ell)}
}
\]

로 정의한다. Causal mask된 future edge는 \(\alpha_{ij}=0\)이므로 자동으로 기여가 없다.

이 값은 일반적으로 양수, 음수, 0 모두 가능하다. 따라서 \(S_\ell\)은 norm이나 distance가 아니라 **signed directional coupling statistic**이다.

해석을 보강하기 위해 다음도 함께 저장한다.

\[
S_\ell^+=\frac{1}{HT}\sum_{h,i,j}\max(s_{i\leftarrow j}^{(\ell,h)},0),
\]

\[
S_\ell^-=\frac{1}{HT}\sum_{h,i,j}\min(s_{i\leftarrow j}^{(\ell,h)},0),
\]

\[
S_\ell^{\mathrm{abs}}=\frac{1}{HT}\sum_{h,i,j}\left|s_{i\leftarrow j}^{(\ell,h)}\right|,
\]

where

\[
s_{i\leftarrow j}^{(\ell,h)}
=
(d_{ij}^{(\ell)})^\top
\operatorname{sym}(A_{ij}^{(\ell,h)})
 d_{ij}^{(\ell)}.
\]

---

## 4. PSD Laplacian-energy surrogate graph와 disagreement statistic

### 4.1 PSD head-level surrogate weight

\[
B_{ij}^{(\ell,h)}
:=
\alpha_{ij}^{(\ell,h)}
\left(M^{(\ell,h)}\right)^\top M^{(\ell,h)}
\succeq 0.
\]

이 quantity는 원래 operator \(A_{ij}\)의 sign, output orientation, skew-symmetric coupling을 보존하지 않는다. 대신

\[
(d_{ij})^\top B_{ij}^{(\ell,h)}d_{ij}
=
\alpha_{ij}^{(\ell,h)}
\left\|
M^{(\ell,h)}d_{ij}
\right\|_2^2
\]

라는 정확한 transformed-discrepancy 의미를 가진다.

### 4.2 Symmetric PSD surrogate graph

교과서형 undirected Laplacian을 만들고 싶다면,

\[
\Omega_{ij}^{(\ell)}
=
\frac{1}{2}
\sum_{h=1}^H
\left(
B_{ij}^{(\ell,h)}+B_{ji}^{(\ell,h)}
\right),
\qquad i\ne j
\]

로 둔다. 그러면

\[
\Omega_{ij}^{(\ell)}
=
\Omega_{ji}^{(\ell)}
\succeq0.
\]

Block Laplacian은

\[
[L_\ell]_{ij}=
\begin{cases}
-\Omega_{ij}^{(\ell)}, & i\ne j,\\
\sum_{r\ne i}\Omega_{ir}^{(\ell)},&i=j.
\end{cases}
\]

이다.

### 4.3 Disagreement energy

본 프로젝트에서 직접 계산하는 normalized layerwise statistic은

\[
\boxed{
D_\ell
=
\frac{1}{HT}
\sum_{h=1}^{H}
\sum_{i=1}^{T}
\sum_{j=1}^{T}
\alpha_{ij}^{(\ell,h)}
\left\|
M^{(\ell,h)}d_{ij}^{(\ell)}
\right\|_2^2
}
\]

이다.

이는 PSD surrogate Laplacian energy의 scale-normalized directed-edge form으로 이해할 수 있다. \(D_\ell\)은 **attention-weighted transformed disagreement statistic**이며, original directed attention-flow graph의 모든 정보를 보존하는 Laplacian energy가 아니다.

Layer마다 operator scale이 다를 수 있으므로,

\[
\widetilde M^{(\ell,h)}
=
\frac{M^{(\ell,h)}}{
\|M^{(\ell,h)}\|_F+\varepsilon
}
\]

에 대해

\[
\boxed{
\widetilde D_\ell
=
\frac{1}{HT}
\sum_{h=1}^{H}
\sum_{i=1}^{T}
\sum_{j=1}^{T}
\alpha_{ij}^{(\ell,h)}
\left\|
\widetilde M^{(\ell,h)}d_{ij}^{(\ell)}
\right\|_2^2
}
\]

도 계산한다.

참고로 실제 directed edge gain을 보고 싶다면

\[
D_\ell^{\mathrm{gain}}
=
\frac{1}{HT}
\sum_{h,i,j}
\left\|A_{ij}^{(\ell,h)}d_{ij}^{(\ell)}\right\|_2^2
=
\frac{1}{HT}
\sum_{h,i,j}
\alpha_{ij}^{(\ell,h)2}
\|M^{(\ell,h)}d_{ij}^{(\ell)}\|_2^2
\]

를 추가로 저장한다.

---

## 5. Layerwise trajectory의 과학적 해석

이 프로젝트는 Transformer가 consensus를 수행한다는 주장을 하지 않는다.

- \(D_\ell\downarrow\): attention pathway가 관측하는 feature subspace에서 transformed token discrepancy가 감소하는 경향
- \(D_\ell\uparrow\): token-role specialization 또는 attention-visible feature separation이 강화되는 경향
- \(D_\ell\)의 U-shape / oscillation: contextual integration과 output-specific feature specialization이 layer별로 교대할 가능성
- \(S_\ell\): symmetric interaction geometry에서 positive/negative coupling tendency

\(D_\ell\approx0\)은 active path가 보는 subspace에서 agreement가 형성된다는 뜻일 수 있지만, 전체 token representation이 동일하다는 뜻은 아니다. \(M^{(\ell,h)}\)의 kernel에 token difference가 남을 수 있기 때문이다.
