# Qwen3.5-4B QAT 공개본

[Hugging Face에서 모델 받기](https://huggingface.co/Jakemu/Qwen3.5-4B-QAT-GGUF) · [A100 decode 프로파일](a100-decode-roof.md) · [L4 decode 속도 상한](l4-decode-roof.md) · [Orin과 Raspberry Pi 사용법](edge-decode.md)

이 공개본은 Colab L4에서 새로 학습했다. [RTX 2080 SUPER 실험](qat.md)과는 학습 데이터, 시퀀스 수, 스텝 수가 다르다. 텍스트용 GGUF 한 파일에 공유 임베딩 1개와 FFN 가중치 96개를 교체했다. 해당 영역 밖의 1,400,490,944바이트는 원본과 일치한다. 형식과 차원이 동일해 기존 네이티브 실행기의 GEMV를 그대로 사용한다.

- 파일명은 `Qwen3.5-4B-QAT-Q4_K_M.gguf`, 크기는 3,032,091,584바이트다.
- SHA-256은 `726b05814bb4e1ed3094efd737245c1581f0c2b9073f677c1762d87f595798cd`다.
- GPTQ로 임베딩과 FFN을 초기화하고 FFN 32개 층에 각각 400스텝의 QAT를 적용했다. 검증 오차 기준으로 31개 층은 학습 결과를, 0부터 세어 18번 층은 GPTQ 값을 채택했다. 건너뛴 스텝은 없었다.

## 학습 재현

[ggml-org 리비전](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF/tree/8d43d974efc48399cb58957ad49c8b26bf5a109c)의 BF16과 Q4_K_M, [원본 토크나이저](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/tokenizer.json)를 쓴다. llama.cpp는 `a4d4f2fd4ec85ec6a0a9ece4870416c1b6cc24f5` 소스와 해당 빌드의 libggml-base.so를 사용한다. 환경은 PyTorch 2.14.1+cu130, NumPy 2.4.6, tokenizers 0.23.3, PyArrow와 llama.cpp의 gguf-py다.

```bash
mkdir -p raw runs/qat-release
c4=https://huggingface.co/datasets/allenai/c4/resolve/1588ec454efa1a09f29cd18ddd04fe05fc8653a2
curl -fLsS "$c4/en/c4-validation.00000-of-00008.json.gz" -o raw/c4-en.json.gz
curl -fLsS "$c4/multilingual/c4-ko-validation.tfrecord-00000-of-00001.json.gz" -o raw/c4-ko.json.gz
curl -fLsS https://huggingface.co/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet -o raw/gsm8k.parquet
export OMP_NUM_THREADS=6
out=runs/qat-release
python -m qat.release_data raw "$LLAMA_SRC" tokenizer.json "$out/train.npy"
common=(--teacher BF16.gguf --base Q4_K_M.gguf --tokens "$out/train.npy" --lib build/bin/libggml-base.so --work "$out/work" --sequences 512 --val 32)
python -m qat.embed "${common[@]}" --out "$out/token_embd.weight.npy"
python -m qat.train "${common[@]}" --out "$out" --embedding "$out/token_embd.weight.npy" --steps 400
python -m qat.export Q4_K_M.gguf "$out/Qwen3.5-4B-QAT-Q4_K_M.gguf" "$out"/*.weight.npy
```

영어와 한국어 C4 각 192개, llama.cpp 코드 96개, GSM8K 학습 분할 32개를 각각 512토큰씩 구성했다. 전체를 시드 0으로 섞은 후 마지막 32개를 검증에 썼다. C4의 validation 샤드는 이번 실험에서는 학습에 사용했다. 생성한 train.npy의 SHA-256은 `28fbc2f148b72d15e91c895bcd18ac2899c0c085a6b742b607012bfc5472a276`이다.

## L4 검증

- L4에서 네이티브 CUDA 실행기와 CUDA Graph로 측정했다. 입력 2,048토큰, 탐욕 생성 256토큰, 배치 1에서 프롬프트 처리 시간을 제외한 처리량은 72.34, 72.22 tok/s로 평균 **72.28 tok/s**였다.
- llama.cpp 프로파일러에서는 입력 처리 후 8스텝을 예열하고 코퍼스 토큰 256개를 차례로 넣어 CPU에서 argmax를 구했다. 두 번의 처리량은 63.33, 63.30 tok/s였다. 두 실행기는 예열과 토큰 선택 방법이 다르다.
- WikiText-2 raw validation 첫 100행을 이어 붙였다. BF16 GGUF를 llama-perplexity로 실행해 각 1,024토큰인 4개 청크의 기준 log-prob를 얻었다. 각 청크의 뒤쪽 511개 위치, 합계 2,044개 위치에서 네이티브 실행기의 평균 KL은 0.023961, Top-1 일치율은 93.542%, PPL은 6.36378이었다. 교사 PPL은 6.30043이었다. 작은 영어 표본이어서 한국어 및 일반 태스크 품질로 일반화할 수 없다.
- Orin 설정을 강제로 선택한 L4 검증에서는 모델과 버퍼에 2,996.2 MiB를 할당했다(문맥 2,112). 5개 GEMV 테스트의 FP64 대비 상대 L2 오차는 0.521~0.815%였다. Jetson에서 직접 잰 수치는 아니다.
