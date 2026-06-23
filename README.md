# Llama 3.2 3B의 Directed Matrix-Weighted Attention Graph 분석

이 프로젝트는 Llama 3.2 3B Instruct의 self-attention을 token-level **input-dependent directed matrix-weighted graph**로 정식화하고, 다음 layerwise statistic의 trajectory를 탐색한다.

- `S_l`: signed attention interaction functional
- `D_l`: attention-weighted transformed disagreement
- `D_l_tilde`: operator-scale-normalized transformed disagreement
- potential influence와 realized message influence 기반 token connectivity

정의의 수학적 상세는 `THEORY.md`를 참조한다.

---

## 1. 중요한 실행 전제

Ollama에 설치된 Llama 모델은 보통 Ollama/llama.cpp runtime용 GGUF 또는 양자화된 형태다. Ollama는 답변 생성에는 사용할 수 있지만, 이 프로젝트는 layer별 attention probability, RMSNorm 이후 state, `W_V`, `W_O` block을 직접 읽어야 한다. 따라서 **Hugging Face Transformers에서 읽을 수 있는 native Llama 3.2 3B safetensors checkpoint**가 필요하다.

즉, Ollama 설치는 유지해도 되지만 본 분석 코드는 Ollama API가 아니라 다음 backend를 쓴다.

```text
PyTorch + Hugging Face Transformers + native Llama checkpoint
```

Meta의 Llama 3.2 3B Instruct checkpoint는 Hugging Face에서 접근 승인이 필요한 gated model일 수 있다. 먼저 모델 라이선스를 수락하고 Hugging Face access token으로 로그인해야 한다.

---

## 2. 권장 실험 환경

- Python: `3.10.12`
- GPU: CUDA GPU 권장
- Model: `meta-llama/Llama-3.2-3B-Instruct` 또는 동일한 native HF weight의 local directory
- Precision: GPU가 BF16을 지원하면 BF16 권장, 그렇지 않으면 FP16
- Attention backend: `eager`

3B model의 full teacher-forced replay와 attention tensor extraction은 generation만 할 때보다 메모리를 더 사용한다. 짧은 one-paragraph 답변으로 제한하고, 처음에는 `--max-new-tokens 96` 또는 `128`로 실행하는 것을 권장한다.

---

## 3. 가상환경 생성과 패키지 설치

```bash
cd /path/to/llm_matrix_weighted_attention_project
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3.1 PyTorch 설치

GPU CUDA version에 맞는 PyTorch wheel을 PyTorch 공식 selector에서 선택해 설치한다. CUDA setup이 확실하지 않으면 먼저 아래의 확인 명령을 실행한다.

```bash
nvidia-smi
```

CPU-only 환경의 예시는 다음과 같다.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

GPU 환경에서는 PyTorch 공식 설치 selector가 제시하는 CUDA-compatible `pip install torch ...` 명령을 사용한다.

### 3.2 나머지 패키지 설치

```bash
pip install -r requirements.txt
```

설치 확인:

```bash
python - <<'PY'
import torch
import transformers
print('torch:', torch.__version__)
print('transformers:', transformers.__version__)
print('cuda available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('gpu:', torch.cuda.get_device_name(0))
PY
```

---

## 4. Hugging Face 인증 및 모델 다운로드

### 4.1 모델 접근 권한

Hugging Face에서 `meta-llama/Llama-3.2-3B-Instruct`의 라이선스를 수락한다.

### 4.2 CLI 로그인

```bash
hf auth login
```

### 4.3 local directory로 다운로드

```bash
mkdir -p models
hf download meta-llama/Llama-3.2-3B-Instruct \
  --local-dir models/Llama-3.2-3B-Instruct
```

다운로드 후 모델 argument에는 Hugging Face ID 또는 local path 둘 다 쓸 수 있다.

```bash
--model meta-llama/Llama-3.2-3B-Instruct
```

또는

```bash
--model models/Llama-3.2-3B-Instruct
```

---

## 5. Model-B 분석 절차

본 코드는 다음을 수행한다.

1. System instruction과 user prompt로 Llama 답변을 deterministic decoding으로 생성한다.
2. 생성된 answer token을 포함한 전체 conversation sequence를 얻는다.
3. 전체 sequence를 causal mask와 함께 teacher-forced replay로 한 번 forward한다.
4. 각 layer에서 다음을 추출한다.
   - `Xbar_l`: attention input RMSNorm output
   - `Xplus_l`: attention residual 이후, MLP 직전 state
   - attention probability `alpha_ij^(l,h)`
   - `S_l`, `D_l`, `D_l_tilde`, `D_l_gain`
   - potential / realized-message connectivity summary

Teacher-forced replay는 미래 token을 보도록 허용하는 것이 아니다. causal mask가 유지되므로 token `i`는 여전히 자기 자신과 앞쪽 token만 참고한다. 이 방법은 generation 중 KV cache에 분산된 tensor를 다시 조립하지 않고도, 전체 transcript에 대해 일관된 `[head, target token, source token]` attention tensor를 얻기 위한 것이다.

---

## 6. 단일 prompt 분석

기본 prompt는 요청한 control theory 질문이다.

```bash
python analyze_single_sequence.py \
  --model models/Llama-3.2-3B-Instruct \
  --prompt "Tell me what the control theory is in one paragraph." \
  --output-dir results/single_control_theory \
  --max-new-tokens 128 \
  --tau-operator 0.10 \
  --tau-message 0.10
```

처음에는 exact aggregate operator norm을 계산하지 않는 것이 좋다. `operator_upper_bound`는

\[
\|\mathcal A_{ij}\|_2
\le
\sum_h \alpha_{ij}^{(h)}\|M^{(h)}\|_2
\]

을 이용한 screening upper bound다.

상위 candidate edge에 대한 실제 aggregate operator norm의 power-iteration estimate도 필요하면 다음처럼 실행한다.

```bash
python analyze_single_sequence.py \
  --model models/Llama-3.2-3B-Instruct \
  --output-dir results/single_power_estimate \
  --exact-operator-power \
  --power-candidates-per-target 2 \
  --power-iterations 8
```

이 옵션은 상당히 느릴 수 있다.

### 단일 run 출력 파일

| 파일 | 내용 |
|---|---|
| `llm_info.txt` | model/config/head/layer/GQA/threshold/device 정보 |
| `response.txt` | user prompt와 generated one-paragraph answer |
| `token_set_result.txt` | raw user prompt tokenization과 teacher-forced replay sequence |
| `states_pre_mlp.npz` | 각 layer의 `Xbar` 및 attention residual 후/MLP 전 state |
| `attention_probabilities.npz` | layer별 head attention probability tensor |
| `connectivity_by_layers.xlsx` | layer별 edge count, score summary, top edges |
| `connectivity_matrices.npz` | operator upper bound 및 realized message norm matrix |
| `energy_by_layers.xlsx` | `S_l`, `S_l_positive`, `S_l_negative`, `S_l_abs`, `D_l`, `D_l_tilde`, `D_l_gain` |
| `run_metadata.json` | reproducibility metadata |

모든 raw vector를 text file에도 기록하려면 `--write-text-vectors`를 추가한다. 다만 파일이 매우 커질 수 있으므로 기본 결과는 `.npz`를 사용한다.

---

## 7. 80개 prompt cohort 실험

`prompts_80.json`에는 서로 다른 80개의 한 문장 prompt가 들어 있으며, 모두 one-paragraph answer를 요청한다. 동일한 prompt를 80회 반복하는 대신, 서로 다른 prompt에 대해 layerwise trajectory를 비교하는 방식이다.

```bash
python run_cohort_experiment.py \
  --model models/Llama-3.2-3B-Instruct \
  --prompts-json prompts_80.json \
  --n 80 \
  --output-dir results/cohort_80 \
  --max-new-tokens 128 \
  --tau-operator 0.10 \
  --tau-message 0.10
```

Cohort script는 model을 한 번만 load하고, 80개의 서로 다른 prompt에 대해 single-run 분석 논리를 반복한다. 따라서 3B model을 매 run마다 다시 load하지 않는다.

### Cohort 출력 파일

| 파일 | 내용 |
|---|---|
| `cohort_energy_all_runs.xlsx` | 모든 run의 energy trajectory와 layer summary |
| `cohort_connectivity_all_runs.xlsx` | 모든 run의 connectivity summary |
| `cohort_answers.csv` | 각 prompt와 generated answer |
| `run_manifest.csv` | completed/failed run 상태 |
| `plots/S_l_trajectories.png` | n개의 `S_l` trajectory + mean/CI |
| `plots/D_l_trajectories.png` | n개의 `D_l` trajectory + mean/CI |
| `plots/D_l_tilde_trajectories.png` | n개의 `D_l_tilde` trajectory + mean/CI |

기본값에서는 cohort의 disk usage를 줄이기 위해 각 run의 raw tensor archive를 저장하지 않는다. 모든 run의 raw state archive까지 남기고 싶다면 `--save-each-run`을 추가한다. n=80인 경우 수 GB가 필요할 수 있다.

---

## 8. Threshold 해석

- `tau_operator`: potential influence threshold
- `tau_message`: realized message threshold

두 threshold는 raw model scale에 의존한다. 따라서 첫 pilot run에서 `connectivity_by_layers.xlsx`의 `operator_upper_p95`, `realized_message_p95`를 확인한 뒤 threshold sensitivity experiment를 수행하는 것이 좋다.

예:

```bash
# Low / medium / high threshold sensitivity runs
--tau-operator 0.01 --tau-message 0.01
--tau-operator 0.05 --tau-message 0.05
--tau-operator 0.10 --tau-message 0.10
```

Causal softmax attention은 허용된 과거 위치에 대해 대체로 positive weight를 주므로, `tau=0`을 사용하면 almost 모든 causal edge가 존재하는 자명한 dense graph가 된다. 본 프로젝트에서는 `tau>0`을 사용한다.

---

## 9. 해석상 주의점

1. `S_l`은 signed function이며 distance가 아니다. `S_l≈0`은 positive/negative interaction의 cancellation일 수도 있다.
2. `D_l`과 `D_l_tilde`는 original directed attention graph의 모든 정보를 보존하지 않는다. 이들은 value-output pathway에서 관측되는 transformed discrepancy를 측정하는 secondary statistic이다.
3. `D_l`이 감소한다고 해서 모든 token hidden state가 consensus하는 것은 아니다. token identity, syntax, position, role information은 다른 feature direction 또는 operator kernel direction에 유지될 수 있다.
4. `D_l`의 단조 감소는 Transformer architecture에서 보장되지 않는다. 감소, 증가, U-shape, oscillation 모두 관찰 가능한 과학적 결과다.
5. Multi-head aggregate operator가 0이어도 head별 message가 각각 0이라는 뜻은 아니다. head contribution이 aggregate level에서 상쇄될 수 있다.

---

## 10. 재현성 기록 권장사항

논문/보고서에는 아래를 함께 기록한다.

- model ID 또는 local checkpoint hash
- transformers / PyTorch version
- GPU 및 dtype
- `attn_implementation=eager`
- prompt set version
- max new tokens
- deterministic generation 여부 (`do_sample=False`)
- threshold 값과 sensitivity analysis
- head-level vs multi-head aggregate statistic 사용 여부
