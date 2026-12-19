# Qwen3.5-4B 삼진 양자화와 CUDA 구현

[자체 삼진 PTQ와 Bonsai 비교](bonsai.md) · [양자화와 패킹](../qat/lowbit.py) · [GGUF 변환](../qat/convert.py) · [CUDA 커널](../native/qwen35/lowbit.cuh) · [테스트](../tests/test_lowbit.py)

## BF16에서 TQ1_0으로 변환

`qat.convert`의 `--format ternary`는 각 가중치를 `−d`, `0`, `+d` 중 하나로 근사한다. 한 행에서 연속한 가중치 256개가 FP16 스케일 `d` 하나를 공유한다.

1. 블록 내 절댓값 평균의 1.5배로 `d`를 초기화한다.
2. 절댓값이 `d/2`를 초과하는 원소를 골라 그 절댓값의 평균으로 `d`를 갱신한다. 이 과정을 8회 반복한다.
3. 스케일을 FP16으로 반올림하고 최종 코드를 정한다. 저장 코드 `q`는 0, 1, 2이며 복원값은 `d × (q − 1)`이다.
4. 앞의 240개 코드는 바이트당 5개씩, 나머지 16개는 바이트당 4개씩 묶는다. 코드 52바이트와 스케일 2바이트를 합쳐 가중치당 1.6875비트다.

| 변환 범위 | 교체 대상 | 유지 대상 |
|---|---|---|
| `--scope all` | 공유 임베딩, attention, GDN, FFN 등 BF16 행렬 249개 | 원본 F32 텐서 177개 |
| `--scope ffn` | 32층의 gate, up, down 행렬 96개 | `--base`에서 가져온 나머지 텐서 |

아래 명령은 같은 BF16 파일을 원본과 기반 모델로 사용한다. [저장소 준비 절차](../README.md#준비)에 따라 설정한 llama.cpp 소스와 PyTorch, NumPy, gguf-py가 설치된 Python 환경이 필요하다. CPU에서 변환하려면 `--device cpu`를 사용한다.

```bash
py=build/venv-qat/bin/python
T=runs/4b-files/ggml-org/Qwen3.5-4B-BF16.gguf
D=runs/ternary-new
"$py" -m qat.convert --base "$T" --teacher "$T" --format ternary \
    --scope all --device cuda --out "$D/ternary-all.gguf"
```

FFN만 학습할 때는 [층별 학습 코드](../qat/train.py)에 `--format ternary`를 지정한다. 변환할 때는 `--scope ffn`과 함께 `--teacher` 자리에 `--trained 학습출력경로`를 사용한다.

## CUDA에서 가중치 읽기

로딩 시 3진 코드를 가중치당 2비트로 재배열한다. GPU에서는 256개당 코드 64바이트와 FP16 스케일 2바이트를 사용한다. 한 lane이 가중치 32개를 16개씩 나누어 입력 INT8 코드와 `dp4a`로 내적한다. 저장 코드의 오프셋 1을 보정하기 위해 입력 코드의 합을 뺀다. 임베딩 조회와 logits 계산은 같은 테이블을 공유한다.

아래는 SM75용 빌드와 GEMV 검증 예시다. 다른 GPU에서는 두 아키텍처 값을 함께 바꾼다.

```bash
export BUILD="$PWD/build/local"
CUDA_ARCH=75 scripts/build.sh local
ARCH=75 scripts/build-qwen35.sh
"$BUILD/bin/qwen35-gemv-test" "$D/ternary-all.gguf" --stream
```
