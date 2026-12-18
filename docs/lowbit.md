# Qwen3.5-4B INT3 · INT2 · Ternary

**전체 INT3는 1.82GB, 144.74 tok/s로 로컬 INT4 QAT보다 파일이 40% 작고 decode가 39% 빨랐다.** 그 대가로 BF16과의 다음 토큰 일치율은 93.25%에서 80.82%로 낮아졌다. 정확도가 우선이면 INT4 QAT 유지가 적합하다. 저비트 후보 중에는 FFN INT3의 평균 KL이 가장 낮았다.

## 결과

BF16의 같은 구간 PPL은 6.99279다. 속도는 예열 후 평균이고 배수는 INT4 QAT 기준이다. GB는 10⁹바이트다. GPU 열은 문맥 576에서 실행기가 유지하는 가중치·KV·GDN·작업 버퍼의 합이다. CUDA 런타임, 그래프, 로딩 중 임시 할당, 다른 프로그램 사용량은 포함하지 않는다.

| 모델 | GGUF GB | GPU MiB | tok/s | 배수 | PPL ↓ | 평균 KL ↓ | Top-1 ↑ | KMMLU /16 | MMLU-Pro /16 | 정답 /32 | 유효 선택 /32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| INT4 QAT | 3.032 | 2,948 | 103.84 | 1.00× | 6.97 | 0.0302 | 93.25% | 12 | 11 | 23 | 31 |
| FFN INT3 | 2.731 | 2,695 | 112.91 | 1.09× | 7.45 | 0.1280 | 86.74% | 9 | 9 | 18 | 31 |
| FFN INT2 | 2.501 | 2,442 | 118.52 | 1.14× | 8.68 | 0.4034 | 76.37% | 6 | 5 | 11 | 23 |
| FFN Ternary | 2.236 | 2,290 | 124.93 | 1.20× | 51.72 | 2.2017 | 39.77% | 0 | 0 | 0 | 0 |
| 전체 INT3 | 1.822 | 1,856 | 144.74 | 1.39× | 8.67 | 0.2737 | 80.82% | 10 | 6 | 16 | 28 |
| 전체 INT2 | 1.395 | 1,386 | 160.58 | 1.55× | 32.64 | 1.7634 | 47.65% | 4 | 0 | 4 | 7 |
| 전체 Ternary | 0.902 | 1,104 | 178.97 | 1.72× | 21,049.37 | 8.2280 | 2.54% | 0 | 0 | 0 | 0 |

- 전체 INT3와 FFN INT2는 PPL이 8.67과 8.68로 비슷했다. 전체 INT3가 약 680MB 작고 KL이 0.2737로 더 낮았다.
- 전체 INT2는 PPL이 32.64로 상승했다. 두 Ternary 모델 모두 유효 선택지가 0개였다. 유효 선택은 채점기가 답변 첫머리의 대문자를 인식하고 그 문자가 실제 보기 중 하나인 경우다. 따라서 오답에는 형식 오류와 출력 길이 제한도 영향을 준다.
- 이 결과는 기존 BF16 가중치를 변환한 결과다. 처음부터 삼진 가중치로 학습한 모델에 일반화할 수 없다.

## 반복별 속도

첫 측정은 예열 없이 3회, 재측정은 표의 역순으로 모델마다 2회 예열하고 3회 측정했다. 속도 단위는 tok/s다. 중앙값과 변동계수(CV)는 재측정 기준이다. p99는 한 번에 생성한 256스텝의 토큰당 지연 p99를 구한 뒤 3회 중앙값을 취했다.

| 모델 | 초기 평균 | 예열 2회 | 예열 후 3회 | 중앙값 | CV | p99 ms |
|---|---:|---|---|---:|---:|---:|
| INT4 QAT | 106.60 | 112.84, 104.14 | 104.49, 104.76, 102.26 | 104.49 | 1.32% | 10.50 |
| FFN INT3 | 114.87 | 121.71, 114.77 | 114.04, 112.38, 112.32 | 112.38 | 0.86% | 9.74 |
| FFN INT2 | 124.51 | 128.86, 118.49 | 117.70, 118.42, 119.45 | 118.42 | 0.74% | 9.31 |
| FFN Ternary | 129.13 | 125.66, 125.29 | 125.24, 124.25, 125.29 | 125.24 | 0.47% | 8.87 |
| 전체 INT3 | 150.24 | 163.28, 154.21 | 144.80, 144.88, 144.55 | 144.80 | 0.12% | 7.69 |
| 전체 INT2 | 183.01 | 197.02, 192.96 | 159.72, 160.23, 161.78 | 160.23 | 0.67% | 7.09 |
| 전체 Ternary | 198.83 | 220.09, 219.45 | 185.64, 176.27, 175.00 | 176.27 | 3.25% | 6.29 |

초기에는 저비트 6개 모델 모두 CV가 3%를 넘었다. 예열 뒤 전체 Ternary만 3.25%로 남았다. 같은 모델의 모든 반복에서 실행기가 기록한 앞 16개 토큰 ID가 일치했다. 측정 순서와 예열을 함께 바꿨으므로 초기와 재측정의 차이를 예열만으로 설명하기 어렵다.

## 비교 조건

- 로컬 RTX 2080 SUPER 8GB, CUDA 12.0, SM75, WSL2에서 [네이티브 실행기](native-decode.md)를 사용했다. 배치 1, CUDA Graph, BF16 활성값과 KV, FP32 GDN 상태, greedy 생성이다. 모든 행렬은 GPU에서 계산한다.
- **전체**는 BF16 원본의 행렬 249개(4,204,789,760개 가중치)를 변환한다. 공유 임베딩·출력층, attention, GDN, FFN을 포함한다. 원래 F32인 norm, conv, bias 등 177개 텐서는 유지한다.
- **FFN**은 32층의 gate, up, down 총 96개 행렬(2,264,924,160개 가중치, 전체의 53.85%)만 BF16에서 다시 계산한다. 나머지는 [로컬 INT4 QAT](qat.md)의 Q4_K 공유 임베딩과 Q8_0 투영 등을 그대로 쓴다. INT4 기준선은 이 로컬 모델이다. 따라서 INT4와의 차이는 비트 수와 학습 효과를 모두 포함한다.
- 새 후보 6개는 **PTQ**다. [GPTQ](../qat/gptq.py)와 [층별 STE 학습](../qat/train.py)도 세 형식에 연결했다. 로컬 메모리 여유를 위해 INT3 6개 층에서 학습을 중단했고 이 체크포인트는 비교에서 제외했다.
- **속도**는 같은 WikiText 입력 256토큰 뒤 256회 decode를 측정했다. 같은 모델을 한 번 로드하고 매회 위치 0에서 다시 시작한다. 호스트 시계로 입력 처리·로딩을 제외하고 GPU argmax와 결과 전송을 포함한다. 입력도 한 토큰씩 처리하므로 별도 prefill 처리량은 없다.
- **품질**은 기존 BF16 `teacher.kld`의 WikiText-2 raw validation 첫 4개 청크에서 측정한다. 청크당 1,024토큰 중 뒤쪽 511개 위치, 총 2,044개를 채점한다. KL은 BF16에서 후보 방향, Top-1은 BF16의 다음 토큰과 일치한 비율이다. BF16 분포는 llama-perplexity의 압축 로그 확률이다.
- **객관식**은 기존 295문항 중 시드 0으로 KMMLU dev와 MMLU-Pro validation에서 16문항씩 뽑았다. 같은 토큰 ID를 넣고 8토큰을 생성하고 EOS 뒤를 잘라 [기존 채점기](../qbench/server.py)를 적용한다. 알파벳 대문자로 답하지 않으면 오답 처리한다. 32문항으로 정답률의 작은 차이를 판정하기 어렵다.

## 형식과 구현

[양자화 및 패킹](../qat/lowbit.py) · [GGUF 변환](../qat/convert.py) · [CUDA 커널](../native/qwen35/lowbit.cuh) · [테스트](../tests/test_lowbit.py)

| 형식 | 256개당 GGUF 바이트 | 저장 bit/weight | GPU bit/weight | 스케일과 코드 |
|---|---:|---:|---:|---|
| Q3_K | 110 | 3.4375 | 3.5625 | 16개씩 −4~3, 부호 있는 6비트 하위 스케일 16개와 FP16 공통 스케일 |
| Q2_K | 84 | 2.625 | 2.625 | 16개씩 0~3, 4비트 하위 스케일과 최솟값 크기, FP16 공통 계수 2개 |
| TQ1_0 | 54 | 1.6875 | 2.0625 | −1, 0, +1과 FP16 스케일 1개. 3진 코드 52바이트 |

INT3는 절댓값이 가장 큰 쪽에 −4를 배치한다. INT2는 기울기와 절편을 함께 구한다. 둘 다 네 번 반올림과 최소제곱 보정을 반복한다. Ternary는 0이 아닌 값의 평균 절댓값으로 스케일을 8회 갱신한다. 모두 저장 가능한 FP16 계수로 마지막 코드를 정한다.

GPU에서는 INT3의 하위 스케일을 int8로, Ternary의 3진 코드를 2비트로 한 번 재배열한다. 한 lane이 가중치 32개를 처리한다. 16개씩 두 부분으로 나눠 입력 int8 코드와 `dp4a`로 내적하고 입력 코드 합으로 오프셋을 보정한다. 임베딩 조회와 logits 계산은 같은 GPU 테이블을 공유한다. 3개 형식 모두 첫 층의 FFN, GDN 입력·출력 투영, logits에서 ggml 복원 후 FP64 내적과 비교했다. 입력 양자화와 출력 반올림을 포함한 상대 L2 오차가 0.52~0.84%였고 임베딩 4개 행의 BF16 값은 일치했다.

## 재현

[네이티브 빌드](native-decode.md#재현)와 [QAT 환경](qat.md#재현)을 사용한다. 원본과 현재 로컬 INT4는 입력 파일이며 결과를 새 경로에 쓴다. 모델 변환과 평가는 순차 실행한다. 아래 명령은 이 장비에서 CPU 스레드 수를 2개로 제한하고, 각 측정 전에 GPU 여유가 5,632MiB 이상인지 확인한다. 이 확인은 GPU 0 기준이며 다른 프로세스의 메모리 할당을 막지 않는다.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export BUILD="$PWD/build/local"
ARCH=75 scripts/build-qwen35.sh
py=build/venv-qat/bin/python
T=runs/4b-files/ggml-org/Qwen3.5-4B-BF16.gguf
B=runs/qat-001/Qwen3.5-4B-QAT-Q4_K_M.gguf
D=runs/lowbit-new
for q in int3 int2 ternary; do
    "$py" -m qat.convert --base "$B" --teacher "$T" --format "$q" --device cuda --out "$D/$q-ptq.gguf"
    device=cuda
    if [ "$q" = int3 ]; then device=cpu; fi
    "$py" -m qat.convert --base "$T" --teacher "$T" --format "$q" --scope all --device "$device" --out "$D/$q-all.gguf"
    "$BUILD/bin/qwen35-gemv-test" "$D/$q-all.gguf" --stream
done
"$py" -m qat.benchmark screen --runner "$BUILD/bin/qwen35-decode" --out "$D/screen" \
    --kld runs/kl-dev/teacher.kld --chunks 4 --prompt 256 --generate 256 --repeats 3 \
    --tasks runs/check-dev-data/dev.jsonl --ids runs/local-q4-001/task-token-ids.json \
    --per-task 16 --min-free-mib 5632 int4="$B" \
    int3-ffn="$D/int3-ptq.gguf" int2-ffn="$D/int2-ptq.gguf" ternary-ffn="$D/ternary-ptq.gguf" \
    int3-all="$D/int3-all.gguf" int2-all="$D/int2-all.gguf" ternary-all="$D/ternary-all.gguf"
"$py" -m qat.benchmark speed --runner "$BUILD/bin/qwen35-decode" --out "$D/warm" \
    --kld runs/kl-dev/teacher.kld --prompt 256 --generate 256 --warmups 2 --repeats 3 --min-free-mib 5632 \
    ternary-all="$D/ternary-all.gguf" int2-all="$D/int2-all.gguf" int3-all="$D/int3-all.gguf" \
    ternary-ffn="$D/ternary-ptq.gguf" int2-ffn="$D/int2-ptq.gguf" int3-ffn="$D/int3-ptq.gguf" int4="$B"
"$py" -m unittest discover -s tests -v
```

기준 파일과 태스크 ID는 [로컬 qbench 실행](../README.md#로컬-gpu에서-측정)에 `--keep-kld`를 넣어 만든 `teacher.kld`와 `task-token-ids.json`이다. 이번에는 기존 파일을 재사용했다. `screen` 대신 `speed`, `quality`, `tasks`로 각 측정만 실행할 수 있다. `manifest.json`은 입력 해시와 형식을, `samples.json`은 반복별 측정값을, `result.json`은 요약을 담는다.

별도 학습 시에는 `qat.train`에 `--format int3`, `--format int2`, `--format ternary` 중 하나를 주고 형식별로 `--out`과 `--work`를 분리한다. 32개 층이 끝나면 `qat.convert`에 같은 형식과 `--base "$B" --trained 학습출력경로 --out 결과.gguf`를 준다. PTQ 변환에는 학습이 필요 없다.
