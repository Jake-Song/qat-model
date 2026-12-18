# Qwen3.5-4B int4 QAT 결과

**공식 Q4_K_M과 형식, 크기(3.03GB)가 같은 GGUF에서 BF16 대비 KL을 23~56% 줄였다.** RTX 2080 SUPER 8GB 한 장으로 학습하고 같은 GPU에서 llama.cpp로 평가했다.

## 결과

| 모델 | 크기 | KL, wikitext | KL, 혼합 텍스트 | Top-1 일치 (wikitext / 혼합) | 생성 속도 | 정답 (295문항) |
|---|---:|---:|---:|---:|---:|---:|
| 공식 Q4_K_M | 3.03GB | 0.0361 | 0.0260 | 91.8% / 92.3% | 99.1 tok/s | 172 |
| Unsloth Q4_K_M | 2.74GB | 0.0337 | 0.0190 | 93.0% / 93.8% | 104.3 tok/s | 173 |
| **QAT Q4_K_M** | 3.03GB | **0.0278** | **0.0114** | 93.3% / 95.2% | 99.0 tok/s | 177 |
| 공식 Q8_0 | 4.48GB | 0.0033 | 0.0011 | 98.5% / 98.5% | 76.3 tok/s | 172 |

- 공식 대비 KL 변화의 95% 신뢰구간은 wikitext −37.4~−5.9%, 혼합 텍스트 −60.0~−51.6%다. 1,024토큰 구간을 단위로 부트스트랩했다.
- wikitext는 학습 데이터에 없는 종류의 글이다. 혼합 텍스트는 학습 데이터와 출처가 같지만 문서는 겹치지 않는다. 따라서 일반적인 개선 폭은 wikitext 쪽에 가깝게 보는 것이 안전하다.
- 과제 정답 수의 차이는 295문항으로 판정할 수 없다. BF16도 173개다.
- Unsloth 파일은 10% 더 작다. 같은 크기로 비교한 결과가 아니다.

## 방법

공식 파일은 attention과 SSM을 Q8_0, FFN과 임베딩을 Q4_K로 저장하며 imatrix를 쓰지 않았다. 여기서 FFN 96개와 임베딩 1개, 총 97개 텐서의 값만 바꿨다.

1. **임베딩 ([embed.py](../qat/embed.py))**: 출력층을 겸하므로 BF16 모델의 최종 은닉 상태로 GPTQ를 적용한다. 출력층에서 생기는 KL이 0.0067에서 0.0022로 줄었다.
2. **FFN 초기값 ([gptq.py](../qat/gptq.py))**: ggml이 정한 Q4_K 스케일 위에서 GPTQ로 반올림한다.
3. **FFN QAT ([train.py](../qat/train.py))**: 순전파에 실제 Q4_K 반올림을 적용하고 STE로 학습한다. 앞 층의 오차가 포함된 입력으로 BF16 블록의 출력을 맞춘다. 층마다 1,000스텝, 배치 8×512토큰, Adam, 학습률은 양자화 간격의 0.005배다. 검증용 32개 시퀀스에서 나빠진 층은 GPTQ 결과를 유지한다.
4. **저장 ([export.py](../qat/export.py))**: 공식 GGUF를 복사해 해당 텐서의 바이트만 교체한다.

PyTorch 모델의 32개 층 출력은 llama.cpp와 최대 0.024% 차이다([check.py](../qat/check.py)).

## 해석과 한계

- **개선의 대부분은 GPTQ에서 나왔을 가능성이 높다.** 층 출력 오차는 GPTQ에서 평균 8.4% 줄었다. QAT는 첫 층에서 40%를 더 줄였지만 나머지 층의 추가 감소는 평균 0.7%이고, 9개 층은 GPTQ를 유지했다. GPTQ만 적용한 GGUF의 KL은 따로 재지 않았다.
- 층별 학습이므로 최종 KL을 직접 줄이지 않는다. 다음 단계는 Q4_K 스케일과 norm을 모델 전체의 KL로 학습하는 것이다.
- 8GB GPU에서 한 번 학습하고 평가했다. 다른 시드, 긴 생성, 큰 과제 평가는 하지 않았다.

## 재현

```bash
CUDA_ARCH=75 BUILD="$PWD/build/local" scripts/build.sh local   # CUDA_ARCH는 GPU에 맞춘다
cmake --build build/local --target llama-tokenize
uv venv --python 3.13 build/venv-qat
uv pip install --python build/venv-qat/bin/python torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --python build/venv-qat/bin/python numpy pyarrow "$HOME/llama.cpp/gguf-py"

PY=build/venv-qat/bin/python; T=data/R0-BF16.gguf; Q=data/Q4_K_M.gguf; LIB=build/local/bin/libggml-base.so
$PY -m qat.data RAW_DIR "$HOME/llama.cpp" build/local/bin/llama-tokenize $Q runs/qat-data 1536
$PY -m qat.embed --teacher $T --base $Q --tokens runs/qat-data/train.npy --sequences 544 \
    --lib $LIB --work runs/qat-work --out runs/qat-001/token_embd.weight.npy
$PY -m qat.train --teacher $T --base $Q --tokens runs/qat-data/train.npy --steps 1000 \
    --lib $LIB --embedding runs/qat-001/token_embd.weight.npy --work runs/qat-work --out runs/qat-001
$PY -m qat.export $Q runs/qat-001/QAT-Q4_K_M.gguf runs/qat-001/*.weight.npy
python -m qat.compare --bin build/local/bin --teacher $T --teacher-gpu-layers 18 \
    --text runs/qat-data/heldout.txt --chunks 48 --out runs/kl-heldout G4=$Q QAT=runs/qat-001/QAT-Q4_K_M.gguf
```

`RAW_DIR`의 파일은 C4 영어·한국어 검증 샤드(`c4-en.json.gz`, `c4-ko.json.gz`), `alpaca.parquet`, `koalpaca.parquet`, `gsm8k.parquet`이다. 코드는 고정한 llama.cpp 소스를 쓴다. wikitext, MMLU-Pro, KMMLU는 학습에 쓰지 않았다. 중간 파일에 약 20GB가 필요하다.
