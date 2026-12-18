# Qwen3.5-4B 네이티브 CUDA decode 실행기

**RTX 2080 SUPER에서 batch 1 decode가 약 127 tok/s로, 같은 GGUF를 돌린 llama.cpp(약 99 tok/s)보다 1.28배 빠르다.** BF16 대비 KL은 llama.cpp와 같은 수준이다. 커널은 [qwen.c](https://github.com/Jake-Song/qwen.c)(`0bcdc59`)에서 가져왔다. Q4_K/Q8_0 행렬-벡터 곱(GEMV)은 qwen.c에 없어서 새로 작성했다. 목표 GPU는 A100이지만 A100에서는 아직 실행하지 않았다.

## 결과

QAT Q4_K_M GGUF를 2,048토큰 프롬프트 뒤에 256토큰 생성하는 조건으로 쟀다. llama.cpp는 [decode_profile.cpp](../native/decode_profile.cpp)로 같은 토큰을 넣어 쟀고, 두 실행기를 번갈아 두 번씩 실행했다.

| 실행기 | decode tok/s (1회, 2회) | 토큰당 커널 수 | BF16 대비 평균 KL | Top-1 일치 | PPL |
|---|---:|---:|---:|---:|---:|
| llama.cpp `a4d4f2f` | 97.5, 100.7 | 886 | 0.02781 | 93.32% | 8.907 |
| 네이티브 실행기 | 129.2, 125.5 | 317 | 0.02789 | 93.26% | 8.889 |

- KL은 dev 텍스트 32청크(16,352토큰)에서 llama-perplexity가 저장한 BF16 log-prob와 비교했다. BF16 기준 PPL은 양쪽 모두 8.8487로 같다.
- p99.9 KL은 llama.cpp 3.13, 네이티브 실행기 3.57이다. 16토큰으로 정해지는 값이라 차이를 판단하기 어렵다.
- 공식 Q4_K_M에서도 decode는 125 tok/s다.
- 이 WSL2 환경에서는 CUDA 이벤트 시계가 호스트 시계보다 5~10% 빠르게 간다. 10초를 재면 이벤트는 10,544ms, `CLOCK_MONOTONIC`과 `CLOCK_REALTIME`은 10,002ms다. 위 tok/s는 llama-server와 같은 호스트 시계 값이다. 이벤트로 계산한 GB/s는 실제보다 낮게 나온다.

## 시간 분해

CUPTI로 기록한 토큰당 GPU 시간이다(GPU 시계, 생성 248토큰 평균).

| 구간 | 비율 |
|---|---:|
| GEMV Q8_0 입력 투영 (GDN qkv·z·β·α, attention q·k·v) | 27.7% |
| GEMV Q4_K gate+up (SwiGLU 포함) | 24.0% |
| GEMV Q4_K down | 14.1% |
| GEMV Q8_0 출력 투영 | 12.3% |
| GEMV Q4_K logits | 9.3% |
| 그 밖의 커널 (attention, 잔차+RMSNorm, GDN 등) | 11.0% |
| 스텝 사이 호스트 시간 | 1.0% |

llama.cpp는 GEMV 밖에서 토큰당 약 2.8ms를 썼다(작은 커널 약 670개 1.76ms, CPU 쪽 1.07ms). 이 실행기는 이 부분을 약 1.1ms로 줄였다.

- 같은 입력을 쓰는 가중치를 로드할 때 이어 붙인다.
- 입력 양자화를 GEMV 안에 넣었다.
- decode 한 스텝을 CUDA Graph 하나로 실행한다.
- 다음 토큰은 GPU에서 고른다.

남은 시간의 87%는 GEMV다. 가중치 3.02GB를 실제 대역폭으로 읽는 하한은 약 6.1ms이고, 현재 GEMV는 그 약 82% 속도다.

## 구조

| 부분 | 출처 | 파일 |
|---|---|---|
| RMSNorm, 잔차+RMSNorm, attention 준비(q/k norm, 부분 RoPE, KV 쓰기), tensor core attention, split 병합과 출력 게이트, conv1d, GDN 입력·순환·gated norm, 샘플링 | qwen.c | [qwenc_kernels.cuh](../native/qwen35/qwenc_kernels.cuh) |
| Q4_K/Q8_0 GEMV (dp4a, SwiGLU·FP32 출력), Q4_K 임베딩, Turing용 attention, KL 비교 | 새로 작성 | [quant_kernels.cuh](../native/qwen35/quant_kernels.cuh) |
| GGUF 로드, 스텝 실행, CLI | 새로 작성 | [main.cu](../native/qwen35/main.cu), [gguf_model.hpp](../native/qwen35/gguf_model.hpp) |

**qwen.c 커널.** 활성화는 qwen.c처럼 BF16이다. 커널 본문은 그대로 두고 아래만 바꿨으며, 바꾼 곳에는 `qat-model:` 주석을 달았다.
- llama.cpp는 GGUF로 변환할 때 GDN value head 순서를 바꾼다. 그래서 `delta_scan`에서 value head h가 쓰는 key head를 `h % 16`으로 바꿨다. HF 순서에서는 `h / 2`다.
- 샘플링이 FP32 logits를 받도록 했다.
- SM80 전용 명령(`cp.async`, BF16 `mma.sync`)을 Turing 빌드에서 감쌌다.

**GGUF와 HF 원본의 나머지 차이**는 로드할 때 맞춘다.
- norm 가중치는 GGUF에 1이 더해져 있으므로 1을 뺀다.
- `ssm_a`는 −exp(A_log)로 저장되어 있으므로 log(−a)로 되돌린다.
- conv1d 가중치는 BF16으로 바꾼다.

**GEMV.** 입력을 llama.cpp의 q8_1처럼 32개 단위 int8로 양자화해 shared memory에 두고, 가중치 16바이트 조각마다 `dp4a`로 곱한다.
- Q8_0은 34바이트 블록 그대로면 정렬된 로드를 할 수 없어서, 로드할 때 int8 값과 FP16 스케일로 나눠 둔다. 바이트 수는 같다.
- 실제 텐서에서 FP64 기준값과의 상대 오차는 0.5%다. int8 입력 양자화에서 예상되는 크기다([gemv_test.cu](../native/qwen35/gemv_test.cu)).
- 한 행을 맡는 lane 수(8, 16, 32)는 Turing에서 행렬별로 골랐다.

**Attention.** SM80 이상에서는 qwen.c의 tensor core 커널을 쓴다. 그보다 낮은 GPU에서는 같은 중간 결과 형식을 내는 CUDA 코어 커널을 쓰고, 병합은 qwen.c의 `merge_attention`이 한다. 이번 검증과 측정은 모두 이 CUDA 코어 경로로 했다.

## 한계

- **A100에서 실행하지 않았다.** SM80 빌드는 되지만, qwen.c attention 경로와 A100용 GEMV 설정은 검증하지 않았다. A100은 SM당 대역폭이 이 GPU의 약 2.5배라 GEMV 설정을 다시 골라야 할 가능성이 높다.
- **prefill이 없다.** 프롬프트도 토큰마다 decode 스텝으로 넣으므로 2,048토큰에 약 16초가 걸린다. llama.cpp는 약 0.7초다.
- Qwen3.5-4B 구조와 Q4_K/Q8_0 텐서만 지원한다. 공식과 QAT Q4_K_M은 돌아가지만, Q5_K/Q6_K를 쓰는 Unsloth 파일은 돌아가지 않는다.
- 탐욕 샘플링만 한다. 문맥 길이는 실행할 때 정하며 96의 배수로 올린다.

## 재현

```bash
CUDA_ARCH=75 BUILD="$PWD/build/local" scripts/build.sh local      # llama.cpp, decode 프로파일러, CUPTI 기록기
ARCH=75 BUILD="$PWD/build/local" scripts/build-qwen35.sh             # A100은 ARCH=80
M=runs/qat-001/Qwen3.5-4B-QAT-Q4_K_M.gguf; K=runs/kl-dev/teacher.kld   # K: qat.compare가 남긴 BF16 log-prob
build/local/bin/qwen35-gemv-test $M                                  # GEMV 정확도와 대역폭
build/local/bin/qwen35-decode $M --bench $K --prompt 2048 --generate 256
build/local/bin/qwen35-decode $M --kl $K                             # 32청크 KL, 약 5분
build/local/bin/qat-decode-profile $M runs/check-dev-data/dev.txt    # 같은 조건의 llama.cpp
QAT_KERNELS=kernels.tsv LD_PRELOAD=build/local/bin/libqat-cupti.so build/local/bin/qwen35-decode $M --bench $K
```

`--bench`와 `--kl`은 KL 기준 파일(`teacher.kld`)에서 토큰 ID를 읽으므로 tokenizer가 필요 없다.
