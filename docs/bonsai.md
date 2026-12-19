# Ternary Bonsai 2 4B와 자체 삼진 PTQ 비교

[PrismML 배포 파일](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf/tree/50ebba61be85e5be07e8083db468ace0fc1bac43) · [자체 TQ1_0 구현](lowbit.md) · [가중치 비교 코드](../qat/bonsai.py) · [평가 코드](../qat/bonsai_bench.py)

## 모델과 저장 형식

공식 Bonsai 세 파일은 같은 삼진 코드와 스케일을 서로 다른 방식으로 저장한다. 자체 PTQ는 Qwen3.5-4B BF16에서 코드를 새로 계산한다. 비교할 때는 변환 대상과 그룹 크기를 함께 확인한다.

| 모델 | 형식 | 가중치 묶음 | 코드와 FP16 스케일 |
|---|---|---:|---|
| 공식 Bonsai | PTQ1_0 | 128개 | 3진 코드 26바이트 + 스케일 2바이트 |
| 공식 Bonsai | PQ2_0 | 128개 | 2비트 코드 32바이트 + 스케일 2바이트 |
| 공식 Bonsai | Q2_0 | 64개 × 2 | 2비트 코드 32바이트 + 동일한 스케일을 두 번 저장해 4바이트 |
| 자체 전체 PTQ | TQ1_0 | 256개 | 3진 코드 52바이트 + 스케일 2바이트 |

Bonsai는 공유 임베딩을 포함한 201개 행렬을 삼진화하고 GDN의 `ssm_alpha`, `ssm_beta` 등 225개 텐서를 F32로 저장한다. 자체 전체 PTQ는 BF16 행렬 249개를 변환한다. 로컬 BF16이 PrismML의 학습 원본과 동일한지는 확인되지 않았다.

## 보관한 PTQ1_0 실행

PTQ1_0과 PQ2_0에는 [PrismML llama.cpp 빌드 12368](https://github.com/PrismML-Eng/llama.cpp/releases/tag/prism-b12368-cefef7c)을 사용한다. 아래 명령은 저장소 루트에서 실행한다.

```bash
P=build/llama-prism-b12368-cefef7c
M=runs/bonsai-001/Ternary-Bonsai-2-4B-PTQ1_0.gguf
"$P/llama-cli" -m "$M" -ngl 999 -fa on -c 4096 \
    --reasoning off --temp 0 --single-turn -n 1024 \
    -p '한 상자에 연필이 12자루씩 3상자가 있다. 5자루를 쓰면 몇 자루가 남는지 식과 답을 적어 줘.'
```

## 동일한 실행기에서 비교하기

[자체 TQ1_0 변환](lowbit.md#bf16에서-tq1_0으로-변환)을 먼저 실행한다. 아래 명령은 BF16 기준 분포와 평가용 토큰 ID를 새로 생성한다. `qbench`는 기준선용 Q8_0 모델도 생성한다. 기존 경로와 겹치지 않도록 각 평가에 새 출력 디렉터리를 사용한다.

```bash
py=build/venv-qat/bin/python
T=runs/4b-files/ggml-org/Qwen3.5-4B-BF16.gguf
D=runs/ternary-new
R="$D/reference"
P=build/llama-prism-b12368-cefef7c
M=runs/bonsai-001/Ternary-Bonsai-2-4B-PTQ1_0.gguf
"$py" -m qat.bonsai repack "$D/ternary-all.gguf" "$D/ptq-q2.gguf"
"$py" -m qbench --local --r0-gpu-layers 18 --bin build/local/bin \
    --bf16 "$T" --threads 8 --ctx 1024 --chunks 32 --keep-kld \
    --corpus runs/check-dev-data/dev.txt --tasks runs/check-dev-data/dev.jsonl --out "$R"
bench=("$py" -m qat.bonsai_bench --reference "$R" --kld "$R/teacher.kld" --prism-bin "$P")
"${bench[@]}" --model "$M" --out "$D/bonsai"
"${bench[@]}" --model "$D/ptq-q2.gguf" --out "$D/ptq"
```

- `repack`은 자체 TQ1_0을 Q2_0으로 변환한 뒤 복원값이 하나라도 달라지면 중단한다. 두 모델에서 저장 형식까지 맞추려면 아래의 공식 Q2_0도 같은 명령으로 평가한다.
- 품질은 WikiText-2에서 PPL, BF16 기준 KL, 다음 토큰 Top-1 일치율로 비교한다. KMMLU와 MMLU-Pro는 같은 토큰 ID를 넣고 정답 수와 유효한 답변 수를 따로 집계한다.
- 속도는 같은 GPU와 실행기에서 입력 2,048토큰과 출력 256토큰으로 비교한다. Prefill과 decode를 구분하고 GPU에 올라간 층 수를 확인한다. BF16 일부만 GPU에 올린 경우 BF16은 품질 기준으로만 쓴다.

## 코드와 스케일을 분리해서 비교하기

공식 파일 간 검증이나 가중치 교체 실험에는 Q2_0이 추가로 필요하다. `verify`는 텐서 이름과 형상, 삼진 코드, 스케일, F32 값과 추론 메타데이터를 대조한다. PQ2_0도 같은 방식으로 검사할 수 있다.

```bash
url=https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf/resolve/50ebba61be85e5be07e8083db468ace0fc1bac43
Q="$D/Ternary-Bonsai-2-4B-Q2_0.gguf"
curl -fL "$url/${Q##*/}" -o "$Q"
curl -fL "$url/SHA256SUMS" -o "$D/SHA256SUMS"
(cd "$D" && sha256sum --check --ignore-missing SHA256SUMS)
"$py" -m qat.bonsai verify "$Q" "$M"
"${bench[@]}" --model "$Q" --out "$D/bonsai-q2"
"$py" -m qat.bonsai analyze "$T" "$Q" "$D/analysis" --controls --swaps
"$py" -m qat.bonsai split "$D/analysis/restore.gguf" "$D/analysis/recode.gguf" "$D/split"
```

`analyze`는 BF16 가중치에 Bonsai의 부호와 정규화한 512차원 Hadamard 변환을 적용한다. GDN의 `ssm_out`은 먼저 헤드 순서를 맞춘다. 대조군은 모두 같은 201개 행렬을 Q2_0으로 저장하고 나머지는 BF16 원본에서 읽은 값을 F32로 저장한다.

| 대조군 | 삼진 코드 | 스케일 |
|---|---|---|
| `plain` | 회전 없이 최소제곱 | 자체 |
| `rotated` | 회전 후 최소제곱 | 자체 |
| `capped` | 회전 후 128개당 0을 최대 42개로 제한 | 자체 |
| `recode` | 공식 스케일로 다시 계산하고 같은 0 개수 제한 적용 | 공식 |
| `refit` | 공식 | 회전한 가중치에 최소제곱으로 적합 |
| `restore` | 공식 | 공식 |

`restore`와 `recode`를 비교하면 코드 교체의 영향을, `restore`와 `refit`을 비교하면 스케일 교체의 영향을 볼 수 있다. `split`은 임베딩, FFN, GDN, attention 중 한 종류씩만 `recode`로 교체한다. 각 대조군은 위의 평가 명령에 `--quality-only`를 추가해 같은 BF16 기준 분포로 비교할 수 있다.
