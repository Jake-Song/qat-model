# Qwen3.5-4B Q4_K_M을 엣지 기기에서 실행하기

## Jetson Orin Nano 및 Orin NX 8GB

[NVIDIA의 CUDA GPU 목록](https://developer.nvidia.com/cuda/gpus)에서 두 기기의 compute capability는 8.7이다. JetPack과 CUDA 개발 도구가 있는 Jetson에서 아래 명령으로 빌드한다. llama.cpp는 GGUF 파서만 빌드하며 GPU 계산은 이 저장소의 CUDA 커널로 실행한다.

```bash
# qat-model 저장소 루트에서 실행
export LLAMA_SRC="$HOME/llama.cpp"
# llama.cpp가 없는 경우에만 복제
git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_SRC"
git -C "$LLAMA_SRC" checkout a4d4f2fd4ec85ec6a0a9ece4870416c1b6cc24f5
scripts/build-jetson.sh
M=/path/to/Qwen3.5-4B-QAT-Q4_K_M.gguf
build/orin/bin/qwen35-gemv-test "$M" --orin
```

실행기는 SM87에서 Orin 설정을 자동으로 선택한다. 행 하나를 워프 하나가 처리한다. 너비 2,560에서는 블록당 128스레드, 4,096 및 9,216에서는 256스레드를 쓴다. 동시에 상주할 수 있는 블록 수만큼만 실행해 공유 메모리에 양자화한 입력을 여러 행에 재사용한다. Q4_K 임베딩과 각 층의 복사 후 CPU 쪽 파일 매핑의 페이지를 반납하고, 로딩이 끝나면 매핑을 해제한다. QAT가 공식 모델과 같은 텐서 배치와 형식을 사용하므로 두 모델 모두 같은 경로를 쓴다.

다음은 토크나이저 없이 실행을 확인하는 합성 입력이다. 실제 문장의 생성 품질 평가에는 쓸 수 없다. `--bench`는 헤더와 토큰 ID만 읽는다. 정확도 측정용 `--kl`에는 BF16 교사 모델의 log-prob까지 포함한 파일이 필요하다.

```bash
python3 - <<'PY'
import random, struct
rng = random.Random(7)
with open("smoke.ids", "wb") as f:
    f.write(struct.pack("<8s3i2304i", b"_logits_", 2304, 248320, 1,
                        *(rng.randrange(100, 30000) for _ in range(2304))))
PY
build/orin/bin/qwen35-decode "$M" --bench smoke.ids --prompt 128 --generate 32
build/orin/bin/qwen35-decode "$M" --bench smoke.ids --prompt 2048 --generate 256
```

- CUDA Graph 경로에서 문제가 생기면 같은 명령에 `--eager`를 추가해 비교한다. 다른 GPU에서 Orin 설정을 시험할 때는 해당 GPU 아키텍처로 다시 빌드하고 실행 시 `--orin`을 추가한다.
- 8GB는 CPU와 GPU가 공유한다. 실행기가 출력하는 device buffers는 모델과 요청에 직접 할당한 버퍼의 합계다. CUDA 컨텍스트, 운영체제, 파일 캐시 등까지 포함한 실측 최대치는 Jetson에서 `tegrastats`로 따로 확인한다. 프롬프트도 한 토큰씩 처리하므로 먼저 짧은 입력으로 확인한다.
- SM87 기계 코드 생성은 Colab에서 확인했다. Orin 커널 경로의 수치 검증은 L4용 SM89로 다시 컴파일해 수행했다. Jetson의 ARM64 호스트 빌드와 실기기 처리량 및 8GB 환경의 최대 메모리 사용량은 아직 검증하지 않았다.

## Raspberry Pi 5 8GB + Hailo-10H

### 같은 QAT GGUF를 유지하는 경우

64비트 Raspberry Pi OS에서 [llama.cpp의 CPU 빌드](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)를 사용한다. 위와 같은 llama.cpp 소스와 모델 경로를 지정한 뒤 시작할 수 있다. CPU 메모리를 사용하며 Hailo 가속은 사용하지 않는다.

```bash
cmake -S "$LLAMA_SRC" -B build/pi -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build/pi --target llama-cli -j 2
build/pi/bin/llama-cli -m "$M" -ngl 0 -t 4 -c 2048 -n 128 -p "한국어로 자기소개를 해 줘."
```

### 가속기 사용이 필요한 경우

[Hailo-10H의 실행 형식](https://community.hailo.ai/t/request-hailo-10h-needs-gguf-support/20052)은 HEF다. [Hailo GenAI Model Zoo](https://github.com/hailo-ai/hailo_model_zoo_genai/blob/main/docs/MODELS.rst)의 Qwen3-4B-Instruct-2507은 Qwen3.5-4B와 구조가 다르다. HEF에 이 GGUF의 가중치를 바로 대입할 수 없다.

1. [Raspberry Pi AI HAT+ 2 설치 안내](https://www.raspberrypi.com/documentation/accessories/ai-hat-plus.html)에 따라 드라이버와 HailoRT를 설치하고 호환되는 공식 HEF로 장치 동작을 확인한다.
2. 자체 모델의 경우 Qwen3.5의 Gated DeltaNet 순환 상태, 1D 합성곱 이력, 부분 RoPE와 attention KV 캐시를 프롬프트 및 한 토큰 생성 경로에서 유지할 수 있는지 Hailo에 먼저 확인한다. 공개된 공식 목록에서 해당 모델의 HEF를 확인하지 못했다.
3. 컴파일 지원을 확보하면 Q4_K 스케일과 최솟값을 적용해 학습 가중치를 복원하고 대상 연산과 양자화 형식에 맞게 변환한다. 재양자화 후에는 원래 QAT의 효과가 유지된다고 가정할 수 없다. 동일한 토큰 열로 BF16 대비 KL과 PPL, 토큰당 지연을 다시 측정한다.

Pi 및 Hailo 실기기에서는 아직 실행하지 않았다.
