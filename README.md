<h1 align="center">Selective SAM</h1>

<p align="center">Frozen SAM 2.1 Tiny · RGB–depth fusion · Input-aware adapter selection</p>

DeLiVER 전방 RGB와 원시 depth를 사용해 box prompt 대상 분할을 수행합니다. SAM은 고정하고 depth adapter만 학습한 뒤, 선택기가 입력마다 융합 여부를 결정합니다.

## 팀 공유 · 이번에 적용한 두 가지 개선

DeLiVER 공식 테스트 1,897장의 같은 물체 5,691개에서 **작은 대상 확대와 IoU 차이 가중 선택기를 함께 사용하자 평균 IoU가 0.7893에서 0.7991로 올랐습니다(+0.985%p)**. 원본 깊이와 합성 손상 깊이에 각각 50%를 배정한 결과입니다. 확대만 적용하면 +0.774%p, 새 선택기만 적용하면 +0.220%p였습니다.

| 변경 | 효과와 장점 | 한계와 다음 확인 사항 |
|---|---|---|
| 작은 대상은 전체 화면과 확대 화면에서 각각 분할하고 입력 박스에 더 잘 맞는 결과를 사용합니다. 마지막에 박스 밖 픽셀을 제거합니다. | 확대 대상 1,837개의 원본 깊이 평균 IoU가 0.7417에서 0.7700으로 올랐습니다. 재학습 없이 작은 물체의 누락을 줄인 사례가 있습니다. | 확대 모드에서 박스당 평균 추론 시간이 73.8 ms에서 91.6 ms로 늘었습니다(기존 선택기, RTX 4070 Ti SUPER, 96개 박스). 물체 일부가 박스 밖에 있으면 그 부분도 잘리므로, 실제 사용자나 검출기가 만든 박스에서 정확도와 지연 시간을 확인해야 합니다. |
| RGB 단독과 깊이 융합의 정답 마스크 IoU 차이가 큰 학습 사례에 더 큰 가중치를 줍니다. | 추론 때 선택기 구조나 호출 횟수는 같습니다. 확대를 끈 비교에서 IoU를 0.10 넘게 잃는 선택이 기존 배포본 대비 원본 깊이 296→264건, 손상 깊이 324→306건으로 줄었습니다. | 확대가 이미 켜져 있을 때 추가 이득은 +0.211%p였고 동시 95% 구간은 −0.055~+0.477%p였습니다. 여러 학습 시드와 실제 센서 손상에서도 이득이 반복되는지 확인해야 합니다. |

두 기능을 함께 쓴 설정의 평균이 가장 높았고, 기존 모델 대비 개선의 동시 95% 구간은 +0.630~+1.341%p입니다. 두 단독 개선량을 더한 값과 조합의 실제 개선량은 거의 같았습니다. [네 설정의 조건별 결과와 비교 방법](#확대와-선택기의-결합-효과--공식-테스트)

**코드 검토 순서**는 [확대 영역 계산 및 박스 일치도](selective_sam/zoom.py), [원본·확대 추론 및 결과 선택](selective_sam/infer_baseline.py), [학습 가중치 계산과 BCE 손실 적용](selective_sam/train_gate_baseline.py), [최종 선택기 임계값](checkpoints/iou_weighted/selection_policy.json)입니다.

아래 명령은 [준비](#준비)에 나온 SAM·어댑터와 DeLiVER 테스트 manifest를 사용합니다. 두 개선을 함께 쓰려면 확대 모드와 새 선택기 경로를 모두 지정합니다.

```bash
python -m selective_sam.infer --split test --index 0 --target-index 0 --mode selective_zoom --gate-dir checkpoints/iou_weighted --output results/combined_example.png
```

![Clean depth test example: RGB, depth, ground truth, original SAM, fusion, and selective masks](assets/examples/adapter_on.png)

Clean depth 테스트 예시. 원본 SAM IoU 0.002 → 선택적 융합 0.982. 그림의 색상은 같은 RGB 프레임 위에 실제 예측 마스크를 표시한 것입니다.

## 결과

DeLiVER 공식 train 3,983장으로 학습하고 validation 2,005장으로 checkpoint와 선택 임계값을 정했습니다. 아래는 공식 test 1,897장의 대상별 평균 IoU입니다.

| Test depth | SAM 2.1 Tiny | 항상 융합 | 선택적 융합 |
|---|---:|---:|---:|
| 원본 | 0.7370 | 0.7907 | 0.7962 |
| 손상 | 0.7370 | 0.7663 | 0.7823 |

손상 행은 각 이미지에 배정한 잡음·픽셀 결측·영역 결측 중 하나를 depth에 적용한 결과입니다. 세 경로 모두 같은 RGB와 GT에서 만든 box prompt를 사용했습니다. 이 지표는 box prompt 이진 분할의 대상별 평균 IoU입니다.

![Damaged depth test example: selector bypasses fusion and keeps original SAM mask](assets/examples/adapter_off.png)

영역 결측 테스트 예시. 항상 융합하면 IoU가 0.977에서 0.378로 떨어지지만, 선택기는 adapter를 우회해 원본 마스크를 유지합니다. 선택기는 원본 SAM 마스크도 입력으로 사용하므로 정확도 우선 구성입니다.

## 준비

| 항목 | 다운로드 | 저장 위치 |
|---|---|---|
| SAM 2 소스 | [공식 저장소](https://github.com/facebookresearch/sam2) | `third_party/sam2/` |
| SAM 2.1 Tiny | [공식 checkpoint](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt) | `checkpoints/sam2.1_hiera_tiny.pt` |
| DeLiVER | [공식 저장소](https://github.com/InSAI-Lab/DELIVER) · [데이터 다운로드](https://huggingface.co/datasets/InSAI-Lab/DELIVER) | `data/DELIVER/` |
| Depth adapter | [adapter_best.pt](https://github.com/singolbang/Selective_SAM/releases/download/v1.0.1/adapter_best.pt) | `checkpoints/adapter_best.pt` |
| 선택기 | [gate_best.pt](https://github.com/singolbang/Selective_SAM/releases/download/v1.0.1/gate_best.pt) | `checkpoints/gate_best.pt` |

DeLiVER에서는 `img`, `depth`, `semantic`을 사용합니다. box는 별도 제공 주석이 아니라 [`targets_from_labels()`](selective_sam/data.py)에서 semantic label의 연결 영역으로 생성합니다. 목록 생성 코드는 [`manifest.py`](selective_sam/manifest.py)에 있습니다.

Python 3.10, PyTorch 2.5.1/CUDA 12.1에서 실행했습니다. SAM 2 소스는 커밋 `2b90b9f5ceec907a1c18123530e92e794ad901a4`를 사용했습니다.

```bash
git clone https://github.com/facebookresearch/sam2.git third_party/sam2
git -C third_party/sam2 checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
SAM2_BUILD_CUDA=0 pip install --no-deps -e third_party/sam2
```

## 추론

두 추가 가중치와 `checkpoints/selection_policy.json`을 저장한 뒤 실행합니다. 직접 준비한 이미지에는 box 좌표를 입력합니다.

```bash
python -m selective_sam.infer \
  --rgb path/to/rgb.png --depth path/to/depth.png \
  --box 100 80 400 350 --mode selective --output results/prediction.png
```

`--mode`는 `baseline`, `fusion`, `selective`, `selective_zoom` 중 하나입니다. 배정된 손상 test 입력을 재현할 때는 manifest 생성 후 `--split test --index 0 --target-index 0 --damaged`를 사용합니다.

### 작은 대상 확대 추론

`--mode selective_zoom`은 대상 전체를 감싸는 박스를 입력받습니다. 먼저 기존 선택기로 전체 프레임을 분할합니다. 박스 너비와 높이가 각각 화면 너비와 높이의 25% 미만이면 박스 주변의 RGB·깊이·유효 픽셀 지도를 함께 잘라 최대 4배 확대해 같은 모델로 분할합니다. 전체 프레임 예측의 외접 사각형이 입력 박스와 이미 일치하면 확대 추론을 생략합니다.

두 예측의 외접 사각형을 각각 입력 박스와 비교해 사각형 IoU가 높은 예측을 채택합니다. 동점이면 전체 프레임 예측을 사용합니다. 최종 마스크는 원본 좌표로 돌려놓고 입력 박스 밖의 픽셀을 지웁니다. 박스가 실제 대상 일부를 잘라내면 해당 부분도 결과에서 빠지므로, 이런 입력에는 기존 `selective` 모드를 사용할 수 있습니다. 작은 대상은 RGB 인코딩이 최대 한 번 추가됩니다.

```bash
python -m selective_sam.infer --rgb path/to/rgb.png --depth path/to/depth.png --box 100 80 180 150 --mode selective_zoom
python -m selective_sam.evaluate_zoom --split val --limit 96
python -m selective_sam.evaluate_zoom --split test
```

비교 스크립트는 같은 대상과 깊이 손상 시드에 대해 기존 선택기, 기존 마스크의 박스 밖 픽셀만 제거한 결과, 확대 후보까지 비교한 결과의 IoU를 계산합니다. 대상별 기록은 `results/zoom_<split>_<이미지 수>.csv`에 저장됩니다. `--limit`을 지정하면 이미지 ID 해시 순으로 앞에서부터 선택합니다.

공식 validation에서 해시 순으로 뽑은 96장으로 방식을 정한 뒤, 공식 test 1,897장의 5,691개 대상에 적용했습니다. 아래 수치는 배포 가중치를 사용해 같은 실행에서 측정한 대상별 평균 IoU입니다.

| Test 깊이 | 기존 선택기 | 박스 밖만 제거 | 확대 후보 비교 + 박스 밖 제거 |
|---|---:|---:|---:|
| 원본 | 0.7962 | 0.7988 | **0.8063** |
| 손상 | 0.7823 | 0.7848 | **0.7877** |

확대 대상에 해당하는 작은 박스 1,837개에서 원본 깊이의 평균 IoU는 0.7417에서 0.7700으로, 손상 깊이에서는 0.7382에서 0.7523으로 올랐습니다. 전체 5,691개 중 기존보다 IoU가 낮아진 대상은 원본 깊이 310개, 손상 깊이 366개였습니다.

RTX 4070 Ti SUPER에서 테스트 이미지 32장의 원본 깊이와 박스 96개를 사용해 단일 박스 추론 시간을 측정했습니다. 워밍업 후 모델·파일 로딩을 제외한 평균은 기존 선택기 73.8 ms, 확대 후보 비교 91.6 ms였습니다. 측정 환경은 Python 3.12.10, PyTorch 2.12.0+cu126, FP32입니다.

![검증 예시. 화면 왼쪽의 장벽을 확대한 결과, 기존 마스크가 놓친 중앙 영역을 복원해 IoU가 0.570에서 0.867로 상승했습니다.](assets/examples/zoom_validation.png)

## 학습

설정은 `configs/final.yaml`과 `configs/gate_baseline.yaml`에 있습니다. SAM은 고정하며, adapter와 선택기를 같은 공식 train에서 순서대로 학습합니다.

```bash
python -m selective_sam.manifest
python -m selective_sam.train_adapter
python -m selective_sam.label_generation --split gate_train
python -m selective_sam.label_generation --split val
python -m selective_sam.train_gate_baseline
python -m selective_sam.label_generation --split test
python -m selective_sam.evaluate
```

Adapter를 다시 학습하면 해당 checkpoint로 선택기 라벨·가중치·정책도 다시 생성해야 합니다. 배포 가중치의 SHA256은 adapter `b7d437c3383dcd8e872895eb10d2847e4524a9da2ce3ff3001dd92bd22dbe82b`, 선택기 `e66a376b8570a198e540305e6efd1eef744e5b24c38718290e4a34cd9ee1df4a`입니다.

### IoU 차이를 반영하는 선택기

대상별로 RGB 마스크와 깊이 융합 마스크의 IoU 차이 절댓값을 구하고, 이를 학습셋의 평균 절댓값으로 나눈 값을 `r`로 둡니다. ON/OFF 정답과 추론 구조는 기존 선택기와 같습니다. BCE 손실에서 `none`은 모든 대상의 가중치가 1, `abs_iou_gap`은 `r`, `mixed_iou_gap`은 `(1 + r) / 2`입니다. 큰 이득을 놓치는 경우와 깊이를 켜서 크게 손해 보는 경우를 같은 기준으로 반영합니다.

배포된 SAM과 어댑터를 준비하고 위의 manifest 및 라벨 생성 단계를 실행한 뒤 다음 세 명령으로 비교할 수 있습니다. 각 실험의 가중치·임계값·설정은 `runs/gate_<방식>/`에 저장됩니다. 세 실험은 같은 초기화와 미니배치 순서를 사용하고, 각 실험의 체크포인트와 임계값은 손상 깊이 validation의 대상별 평균 IoU로 결정합니다.

```bash
python -m selective_sam.train_gate_baseline --sample-weight none
python -m selective_sam.train_gate_baseline --sample-weight abs_iou_gap
python -m selective_sam.train_gate_baseline --sample-weight mixed_iou_gap
```

공식 train 3,983장에서 학습한 뒤 공식 validation 2,005장의 손상 깊이로 선택했습니다. 평균 IoU는 무가중 대조군 0.8330, 혼합 가중치 0.8341, 절대 차이 가중치 0.8344였습니다. 최종 선택기는 `abs_iou_gap`의 7번째 epoch이고 깊이 융합 임계값은 약 0.90입니다.

아래는 확대를 끄고 공식 test 1,897장의 동일한 대상 5,691개를 깊이 조건별로 비교한 결과입니다. 큰 오판은 RGB와 융합 중 더 좋은 마스크를 골랐을 때보다 실제 선택의 IoU가 0.10 넘게 낮은 경우입니다.

| 선택기 | 원본 깊이 평균 IoU | 손상 깊이 평균 IoU | 원본 깊이 큰 오판 | 손상 깊이 큰 오판 |
|---|---:|---:|---:|---:|
| 기존 배포본 | 0.7962 | 0.7823 | 296 | 324 |
| 동일 초기값으로 재학습한 무가중 대조군 | 0.7963 | 0.7819 | 309 | 330 |
| IoU 절대 차이 가중치 | **0.7987** | **0.7842** | **264** | **306** |

같은 초기값의 대조군 대비 평균 IoU 상승 폭은 원본 깊이에서 0.24%p, 손상 깊이에서 0.23%p였습니다. 테스트 장면 188개를 짝지어 10,000회 복원추출한 95% 구간은 각각 [0.08, 0.41]%p와 [0.07, 0.40]%p입니다. 이 구간은 한 번 학습한 모델들의 테스트 장면 변동을 나타냅니다.

`checkpoints/iou_weighted/`에 최종 선택기의 가중치, 설정, 임계값이 들어 있습니다. 배포된 SAM과 깊이 어댑터를 준비하면 다음 명령으로 추론하거나 결과를 재현할 수 있습니다.

```bash
python -m selective_sam.infer --split test --index 0 --target-index 1 --damaged --mode selective --gate-dir checkpoints/iou_weighted --output results/iou_weighted/example.png
python -m selective_sam.evaluate --split test --gate-dir checkpoints/iou_weighted
```

확대 모드와의 결합은 이전과 동일한 validation 96장·288개 대상에서 확인했습니다. 확대 모드에서 기존 선택기를 새 선택기로 교체하면 원본 깊이 IoU는 0.8605에서 0.8592로, 손상 깊이 IoU는 0.8426에서 0.8441로 바뀌었습니다. 이 표본 비교는 `python -m selective_sam.evaluate_zoom --split val --limit 96 --gate-dir checkpoints/iou_weighted`로 재현할 수 있습니다.

### 확대와 선택기의 결합 효과 · 공식 테스트

학습한 가중치와 검증 단계에서 정한 임계값을 고정하고, 배포 선택기와 IoU 가중 선택기를 각각 확대를 끈 상태와 켠 상태로 비교합니다. 확대를 켠 설정에는 확대 후보 비교와 박스 밖 픽셀 제거가 함께 포함됩니다. 아래 두 평가 결과의 이미지 ID, 대상 ID, 깊이 조건을 테스트 manifest와 대조한 뒤 같은 대상끼리 비교합니다.

| 설정 | 원본 깊이 IoU | 손상 깊이 IoU | 전체 평균 IoU | 기존 대비 |
|---|---:|---:|---:|---:|
| 기존 선택기 | 0.7962 | 0.7823 | 0.7893 | 기준 |
| 확대만 | 0.8063 | 0.7877 | 0.7970 | +0.774%p |
| 새 선택기만 | 0.7987 | 0.7842 | 0.7915 | +0.220%p |
| 둘 다 | **0.8088** | **0.7894** | **0.7991** | **+0.985%p** |

테스트 1,897장·5,691개 대상에서 조합은 기존 모델보다 평균 IoU가 0.985%p 높았습니다(동시 95% 구간 +0.630~+1.341%p). 단일 기능끼리 비교하면 확대가 새 선택기보다 0.554%p 높았습니다(+0.261~+0.846%p). 조합은 확대 단독보다 0.211%p 높았으나, 이 차이의 동시 구간은 −0.055~+0.477%p였습니다. 해당 비교만 본 개별 95% 구간은 +0.038~+0.405%p였습니다. 두 단독 개선량의 합과 조합 개선량 사이의 차이는 −0.009%p(동시 구간 −0.175~+0.157%p)였습니다.

![조합과 세 비교 대상 사이의 평균 IoU 차이 및 장면 단위 동시 95% 신뢰구간](assets/examples/gate_zoom_comparison.png)

```bash
python -m selective_sam.evaluate_zoom --split test
python -m selective_sam.evaluate_zoom --split test --gate-dir checkpoints/iou_weighted
python -m selective_sam.compare_variants
```

전체 평균은 원본·손상 깊이의 대상별 평균 IoU에 각각 50%를 배정합니다. 같은 장면의 프레임·대상·두 깊이 조건·네 모델 출력을 함께 묶어 테스트 장면 188개를 100,000회 복원추출했습니다. `results/gate_zoom_comparison.json`에는 여섯 가지 모델 간 차이와 상호작용(확대를 켰을 때와 껐을 때 선택기 교체 효과의 차이)에 대해 개별 95% 구간과 동시 95% 구간이 있습니다. 동시 구간은 원본·손상·전체의 21개 비교를 함께 보정하며, 한 번 학습한 모델의 테스트 장면 변동을 반영합니다.
