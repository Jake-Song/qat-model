# Qwen3.5-4B 양자화와 추론 평가

[PrismML Ternary Bonsai 2 4B 실측과 가중치 분석](docs/bonsai.md) · [INT3 · INT2 · Ternary 변환과 로컬 CUDA 벤치마크](docs/lowbit.md)

[QAT 공개 모델과 L4 학습 결과](docs/qat-l4.md) · [A100 decode 프로파일](docs/a100-decode-roof.md) · [L4 decode 프로파일과 속도 상한](docs/l4-decode-roof.md) · [Jetson Orin 8GB 포팅](docs/edge-decode.md)

[실험 설계와 판정 기준](docs/experiment.md) · [실험 실행 우선순위](docs/experiment.md#실험-실행-우선순위) · [양자화 기법과 지표](docs/quantization-guide.md) · [C++ 변환기](native/quantize/) · [네이티브 decode 실행기](docs/native-decode.md) · [CPU 검증 결과](docs/scale-smoke.md) · [실행 도구](qbench/__main__.py)

**[int4 QAT 모델](docs/qat.md)은 공식 Q4_K_M과 같은 크기에서 KL이 23~56% 낮다.** 품질은 로컬 GPU에서 평가했고, 공개 QAT 모델의 네이티브 decode 속도는 L4와 A100에서 측정했다. 1~3순위인 기준선 측정, FP16 스케일을 이용한 재반올림, 블록별 MSE 스케일 탐색을 구현했다. BF16에서 llama.cpp 기본 Q8_0을 생성하고, 공식·Unsloth·직접 변환한 후보 GGUF를 같은 실행 파일과 입력으로 비교한다. 모델을 한 번에 하나씩 실행한다. 저장소 밖의 llama.cpp 소스는 수정하지 않는다.

## 준비

Linux, Git, OpenMP를 지원하는 C++17 컴파일러, Python 3.11 이상, CMake가 필요하다. A100 빌드는 CUDA toolkit과 NVIDIA 드라이버가 필요하다. 아래 명령은 이 저장소 루트에서 실행한다. llama.cpp의 고정 커밋은 `a4d4f2fd4ec85ec6a0a9ece4870416c1b6cc24f5`다. 기존 체크아웃을 덮어쓰지 말고 해당 소스 경로를 지정한다.

```bash
export LLAMA_SRC="$HOME/llama.cpp"
git -C "$LLAMA_SRC" rev-parse HEAD
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install cmake ninja "$LLAMA_SRC/gguf-py"
export BUILD="$PWD/build/cpu"
scripts/build.sh cpu
python -m unittest discover -s tests -v
```

검증 환경은 Python 3.13.7, NumPy 2.5.5, 로컬 gguf-py 0.19.0, CMake 4.5.1, Ninja 1.13.2다. 빌드 병렬도 기본값은 4이며 `JOBS`로 조절한다.

## CPU 통합 검사

```bash
mkdir -p runs
curl -L -f https://huggingface.co/ggml-org/models/resolve/499bc8821c6b12b4e53c5bffcb21ec206f212d81/tinyllamas/stories15M.gguf -o runs/stories15M.gguf
scripts/smoke.sh runs/stories15M.gguf runs/check-dense
scripts/smoke.sh runs/stories15M.gguf runs/check-hybrid hybrid
```

공개 소형 모델 SHA256을 검사한다. 첫 실행은 Stories15M의 BF16과 Q8_0을 평가한다. 두 번째는 같은 tokenizer와 임의 가중치로 GDN 한 층, full attention 한 층으로 된 작은 qwen35 모델을 생성한다. 두 번 독립적으로 만든 Q8_0의 블록 코드·스케일·레이어·출력 지표 일치를 검사한다. 합성 모델의 태스크 정답률, 소형 모델의 처리량은 성능 판단에서 제외한다. 두 실행 모두 127.0.0.1의 임시 포트에 llama-server를 띄우고 종료한다.

## Q8_0 후보 만들기

평가와 함께 실행하려면 아래 A100 명령에 `--methods reference fp16 mse --steps 16`을 추가한다. 기본값은 기준선 측정만 수행한다. CPU 통합 검사 스크립트는 세 방식을 모두 실행한다.

| 방식 | 계산 | 검사 |
|---|---|---|
| `reference` | FP32 AbsMax와 역수를 사용해 기본 Q8_0 재현 | R2와 전체 파일 SHA256 일치 |
| `fp16` | 이미 저장된 FP16 스케일로 INT8 코드를 다시 계산 | 스케일 불변, 블록 복원 오차가 줄어들 때만 교체 |
| `mse` | FP16 재반올림, 인접 스케일, 클리핑, 격자 탐색, 최소제곱 보정 | FP16으로 저장할 수 있는 후보 중 가장 작은 블록 오차 선택 |

모델 변환만 할 때는 다음처럼 실행한다. 첫 번째 인자는 원본 고정밀 GGUF, 두 번째는 그 원본에서 llama.cpp로 생성한 단일 파일 R2다. R2의 텐서 배치와 나머지 데이터를 그대로 사용한다. 각 Q8_0 블록은 원본에서 다시 계산해 R2와 대조한다. 입력 불일치나 출력 경로 중복은 오류로 처리한다.

```bash
"$BUILD/bin/llama-quantize" /data/R0-BF16.gguf runs/R2.gguf Q8_0 4
"$BUILD/bin/qat-quantize" /data/R0-BF16.gguf runs/R2.gguf runs/C.gguf mse 16 4
```

마지막 두 인자는 탐색 해상도(16, 64, 256 중 하나, `mse`에서만 사용)와 CPU 스레드 수다. 변환기는 소요 시간과 변경된 코드·스케일 개수, Q8_0 블록의 변환 전후 MSE를 JSON으로 출력한다. 변환 중에는 최대 32,768개 블록씩 처리한다. 결과 경로에는 하드 링크가 가능한 파일시스템이 필요하다. Qwen3.5-4B의 경우 원본 8.4GB와 R2 4.5GB 외에 후보마다 약 4.5GB를 추가로 확보한다.

## A100 기준선

준비할 입력은 R0 BF16, R1 공식 Q8_0, R3 Unsloth Q8_0, 평가 텍스트, 태스크 JSONL이다. R0와 R1은 [ggml-org](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF/tree/8d43d974efc48399cb58957ad49c8b26bf5a109c), R3은 [Unsloth](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/tree/e87f176479d0855a907a41277aca2f8ee7a09523)의 고정한 revision에서 받는다. 사용자가 지정한 배포 경로를 R1/R3으로 기록하므로 배포처와 revision은 별도로 확인한다. `scripts/dev-data.sh`는 공개 개발셋을 내려받고 기록된 입력 해시를 확인한다.

```bash
GGML=https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF/resolve/8d43d974efc48399cb58957ad49c8b26bf5a109c
UNSLOTH=https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/e87f176479d0855a907a41277aca2f8ee7a09523
mkdir -p data
curl -L -f "$GGML/Qwen3.5-4B-BF16.gguf" -o data/R0-BF16.gguf
curl -L -f "$GGML/Qwen3.5-4B-Q8_0.gguf" -o data/R1.gguf
curl -L -f "$UNSLOTH/Qwen3.5-4B-Q8_0.gguf" -o data/R3.gguf
scripts/dev-data.sh data

export BUILD="$PWD/build/a100"
scripts/build.sh a100
python -m qbench --bin "$BUILD/bin" --gpu 0 \
    --bf16 data/R0-BF16.gguf --official data/R1.gguf --unsloth data/R3.gguf \
    --methods fp16 mse --steps 16 --threads 16 --chunks 16 \
    --corpus data/dev.txt --tasks data/dev.jsonl \
    --keep-kld --out runs/a100-dev-001
python -m qbench.gates runs/a100-dev-001/manifest.json > runs/a100-dev-001/gates.json
```

- `--candidate`로 같은 텐서 구성의 후보 GGUF를 추가할 수 있다. 기본 R2는 실행마다 R0에서 자동 생성한다. 출력은 새 디렉터리만 허용한다. 실패하면 manifest 상태와 원본 로그를 확인한다.
- 기본값은 실제 입력 2048, 출력 256, 단일 요청, warm-up 2회, 측정 10회다. `--server-ctx`는 프롬프트와 출력 합보다 크게 지정한다. 질의는 미리 렌더링된 토큰으로 고정한다. 속도 실험은 EOS를 무시하고 정해진 길이를 채운다. 과제에서는 EOS를 허용한다.
- `--ctx 2048 --chunks 4`는 첫 8,192개 토큰을 사용한다. llama-perplexity는 각 블록 후반의 1,023개 위치에서 다음 토큰을 평가하므로 실제 채점량은 4,092개다. 실제 채점량과 전체 입력량을 구분한다. 텍스트는 최소 max(2, chunks) × ctx 토큰 이상이어야 한다. 처음 `--probe 128`개 토큰으로 누적 레이어 오차를 측정한다.
- 기준 로그를 저장하는 동안 어휘 248,320 기준 채점 토큰당 약 497 KB가 필요하다. 기본 설정에서 약 2 GB, 100만 채점 토큰에서 약 497 GB가 필요하다. 기본적으로 완료 후 임시 기준 로그만 지운다. 보존하려면 `--keep-kld`를 준다. 큰 평가는 입력을 나누고 채점 토큰 수를 기준으로 NLL을 합산한다. 조각별 p99.9를 평균해서 전체 p99.9로 사용하지 않는다.
- A100 80GB 장치, 고정 소스 커밋, 전체 레이어 GPU offload, 모델 구조, tokenizer 메타데이터, 실제 과제 토큰, 요청별 캐시·출력 길이를 확인한다. KV는 FP16, Flash Attention은 on을 요청한다. CUDA Graph 적용과 실제 커널 선택은 별도 프로파일 검증이 필요하다.

## 로컬 GPU에서 측정

`--local`은 A100이 아닌 NVIDIA GPU를 허용하고 R1/R3을 선택 사항으로 바꾼다. BF16이 VRAM보다 크면 `--r0-gpu-layers`로 일부 층만 올린다. 이때 R0의 속도는 비교하지 않는다. `--extra`에는 Q4_K_M처럼 형식이 다른 GGUF도 넣을 수 있다.

```bash
CUDA_ARCH=75 BUILD="$PWD/build/local" scripts/build.sh local
python -m qbench --local --r0-gpu-layers 18 --bin build/local/bin --bf16 data/R0-BF16.gguf \
    --extra G4=data/Q4_K_M.gguf --threads 8 --ctx 1024 --chunks 32 \
    --corpus data/dev.txt --tasks data/dev.jsonl --out runs/local-001
```

RTX 2080 SUPER에서 Q8_0의 평균 KL은 기본 0.00329, `fp16` 0.00346, `mse` 0.00340이었다. 가중치 오차를 줄인 두 방식 모두 KL 기준(기본 대비 +2% 이내)을 통과하지 못했다.

## 태스크 입력

한 줄에 한 문항이며 `id`는 전체 파일에서 고유해야 한다. [입력 예제](examples/smoke.jsonl)는 채점기 테스트 전용이다.

```json
{"id":"math-01","task":"arithmetic","mode":"number","prompt":"3 + 5 = ","answer":"8","max_tokens":16}
```

`prompt`는 동일한 chat template과 thinking 설정으로 미리 렌더링한 문자열이다. `choice`는 첫 대문자 선택지, `number`는 마지막 숫자 문자열(천 단위 쉼표 제거), `exact`는 양끝 공백 제거 후 완전 일치로 채점한다. 숫자 정답은 같은 표기로 준비한다. 외부 벤치마크를 자동 다운로드하거나 생성 코드를 실행하지 않는다. HumanEval 실행 및 공식 벤치마크별 프롬프트·파서는 별도의 최종 검증 단계다.

## 결과 해석

| 파일 | 확인할 내용 |
|---|---|
| summary.md | 모델별 PPL, 평균 KL, p99.9, Top-1 일치율, 처리량, 과제 점수, 복원 오차와 비트 일치율 |
| manifest.json | 실행 설정, 입력·바이너리 해시, 상태, 채점 토큰 수, 레이어별 MSE/NRMSE, paired_tasks의 정답 손실·회복 및 %p 변화 |
| 각 모델의 gguf.json, weights.json | 파일 SHA256, dtype, shape, 텐서별 오차, 누락 텐서. 전체 MSE는 대응되는 원소 수로 가중 |
| 각 모델의 samples.jsonl, answers.jsonl | 반복별 생성 결과, 서버 처리 시간과 토큰 수, 클라이언트 첫 내용 도착 시간과 SSE 간격, 문항별 정오 |
| 각 모델의 layers/, *.log, commands.json | 레이어 출력 원본, 실행 명령, llama.cpp 로그 |
| prompt.json, task-token-ids.json | 서버에 직접 넣은 고정 토큰 ID |

- KL은 llama-perplexity가 저장한 16비트 압축 기준 분포와 비교한다. R0 자기 비교도 0과 조금 다를 수 있다. Top-1은 다음 토큰 일치율이다.
- PP와 decode는 서버가 보고한 tok/s다. E2E는 생성 토큰 수를 요청 전송부터 마지막 SSE 종료 이벤트까지의 시간으로 나눈 값이다. 서버의 토큰 간격과 클라이언트의 내용 도착 간격을 구분한다. GPU 메모리는 서버 실행 중 200ms마다 표집한 장치 전체 사용량이다. 전용 GPU에서 측정하며 표집 사이의 순간 피크는 놓칠 수 있다.
- 속도 CV가 3%를 넘으면 재측정 표시를 남긴다. CPU smoke와 단일 요청 기준선은 최종 채택 판정을 내리지 않는다. 동시 부하, 교차 반복과 통계 판정, 전체 데이터셋 평가는 [후속 실험](docs/experiment.md) 범위다.

## 이어서 실행하기와 커널 분석

`--reuse-conversions DIR`은 같은 원본과 바이너리로 생성한 신뢰할 수 있는 이전 실행의 R2 및 후보를 읽는다. `--reuse-teacher DIR`은 같은 장비와 설정에서 R0까지 마친 실행의 결과, 토큰 ID, 보존한 KLD 파일을 사용한다. 새 출력 디렉터리와 같은 파일시스템에 있어야 한다. R0와 R3은 어휘와 병합 규칙이 같지만 패딩 ID, NFC 정규화, 명시적 false 설정이 다르다. 이 차이는 허용하고, 모든 태스크의 실제 입력 토큰 ID가 같은지 실행 중에 검사한다.

`scripts/profile.sh runs/a100-dev-001/R2-Q8_0.gguf data/dev.txt runs/profile`은 Nsight Systems로 배치별 CUDA 커널 시간과 호출 수를 집계한다. Unsloth판은 양자화하지 않는 `ssm_a` 값이 R2와 다르다. `python -m qbench.ssm_control`로 그 영향만 분리할 수 있다.
