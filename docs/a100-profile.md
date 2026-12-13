# Qwen3.5-35B-A3B Q8_0 커널 분석

Vast.ai A100 PCIe 80GB 한 장에서 llama.cpp `a4d4f2fd4ec85ec6a0a9ece4870416c1b6cc24f5`로 변환한 R2를 측정했다. CUDA 12.8.1, 드라이버 595.91.07, Nsight Systems 2025.6.3을 사용했다. R2 SHA256은 `fe86b31a2c21bb220e2a5332f95780b41442c9f8140e4291261d64e03d6ed706`이다.

**다음 커널 실험은 배치 8과 9의 경계에서 시작한다.** 배치 8은 반복마다 MMVQ 계열 311회, 배치 9는 MMQ 391회가 실행됐다. 배치 9의 MoE MMQ 타일에서 실제 토큰이 차지하는 비율은 21.6%다. 동일한 GGUF와 라우팅 조건에서 MMVQ를 더 큰 배치까지 사용하는 실험으로 지연 단축 가능성을 검증해야 한다. 관측한 전환만으로 최적 경계를 확정할 수 없다.

## 측정 범위

- `qat-profile`은 WikiText-2 입력에서 고정한 토큰을 사용한다. FP16 KV, Flash Attention, 전체 GPU 오프로딩(41/41), 통합 KV 버퍼, 문맥 8,192, 배치와 마이크로배치 상한 2,048, 최대 시퀀스 수 128이다.
- decode는 각 시퀀스에 서로 다른 16토큰을 넣고 4스텝을 예열한다. 이후 3스텝에서 각 시퀀스에 한 토큰씩 넣는다. prefill은 2,048토큰, 혼합은 16토큰 이력이 있는 시퀀스 40개에 한 토큰씩 넣고 새 시퀀스에 2,008토큰을 넣는다. 둘 다 2회 예열 후 3회 측정한다.
- 표의 시간은 NVTX 구간 안에서 실행된 CUDA 커널 지속시간의 합을 세 번 평균한 값이다. 동시 실행 시 시간이 중복될 수 있다. 프로파일링 당시 CPU에서 FP16 후보 변환을 시도했고 초기에 중단됐다. CUDA Graph 노드 추적 비용도 있어 서버 속도 판정에서는 이 값을 제외했다.
- Graph 열은 Nsight에서 graph ID가 있는 커널을 관측한 반복 수다. 별도 실행의 레이어별 top-8 라우팅과 추적에서 읽은 MoE MMQ 타일 너비 J를 결합했다. 유효 행 비율은 `Σ n_e / Σ (ceil(n_e/J) × J)`다. n_e는 expert별로 배정된 행 수다. 이 비율은 타일 내부 빈자리를 추정한다. 실제 DRAM 전송량과 하드웨어 사용률은 별도 측정이 필요하다.

| 입력 | 커널 합계 ms | 가장 긴 커널 유형 | 시간 비중 | Graph | MoE 타일 유효 행 |
|---|---:|---|---:|---:|---:|
| decode 1 | 6.93 | `mul_mat_vec_q` | 56.9% | 3/3 | — |
| decode 2 | 7.85 | `mul_mat_vec_q_moe` | 30.3% | 3/3 | — |
| decode 4 | 10.73 | `mul_mat_vec_q_moe` | 35.6% | 3/3 | — |
| decode 7 | 15.84 | `mul_mat_vec_q_moe` | 39.2% | 3/3 | — |
| decode 8 | 16.63 | `mul_mat_vec_q_moe` | 39.8% | 3/3 | — |
| decode 9 | 18.00 | `mul_mat_q` | 59.5% | 3/3 | 21.6% |
| decode 12 | 21.45 | `mul_mat_q` | 58.9% | 2/3 | 21.6% |
| decode 16 | 23.98 | `mul_mat_q` | 59.0% | 3/3 | 23.5% |
| decode 32 | 31.00 | `mul_mat_q` | 59.9% | 3/3 | 31.3% |
| decode 64 | 48.02 | `mul_mat_q` | 55.1% | 2/3 | 41.7% |
| decode 128 | 76.33 | `mul_mat_q` | 51.9% | 1/3 | 55.1% |
| prefill 2048 | 286.46 | `mul_mat_q` | 61.0% | 3/3 | 64.2% |
| mixed 40 2008 | 322.27 | `mul_mat_q` | 60.7% | 0/3 | 33.3%, 36.0%, 63.5% |

혼합 요청은 라우터에서 41토큰(기존 40개와 새 시퀀스 첫 토큰)과 2,007토큰으로 나뉘었다. 각 그룹의 마지막 층에서는 출력이 필요한 40토큰과 1토큰만 처리했다. 표의 혼합 유효 행 비율은 41행, 40행, 2,007행 순이다. 단일 prefill의 마지막 층도 1행만 쓴다. 1행은 MMVQ라서 타일 계산에서 제외했다.

[반복별 CUDA 커널 시간·호출 수·라우팅 집계](../benchmarks/a100-dev16/profile.json)는 나노초 단위다. 콜백으로 수집한 별도 경로에서 실행 순서와 수치가 달라질 수 있다.

## 재현

빌드 후 다음 명령을 실행한다. Nsight Systems의 CUDA Graph 노드 추적과 SQLite 내보내기가 필요하다.

```bash
export BUILD="$PWD/build"
scripts/profile.sh runs/dev16/R2-Q8_0.gguf data/dev.txt runs/profile
python -m qbench.profile runs/profile > runs/profile-summary.json
```
