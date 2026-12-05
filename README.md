# 사진 속 위치 노출 위험 분석 · 랜드마크 인식 모델

| 과목 | 기간 | 팀 · 역할 |
|---|---|---|
| 건국대학교 기계학습 | 2026.09 – | 팀 프로젝트 — 모델 비교 실험, 가림(occlusion) 실험 설계·분석, 팀 데이터 형식·일정 관리 |

> 원 작업은 위 기간에 진행했고, 공개용으로 코드와 문서를 정리해 2026.12에 올렸습니다.

SNS 사진은 배경만으로도 촬영 위치가 드러날 수 있습니다.
이 프로젝트는 CNN이 장소를 알아보는 **시각 단서가 어디에 있는지** 찾고, **어디를 얼마나 가려야 위치 노출을 막을 수 있는지** 정량적으로 분석합니다.
이 저장소에는 랜드마크 인식 모델의 학습 방식 비교 실험 코드와 가림 실험 결과를 담았습니다.

## 결과

| 지표 | 값 |
|---|---|
| 15개 랜드마크 인식 정확도 (Test) | **96.8%** (600장 중 581장) |
| Macro-F1 (Test) | **0.969** |
| 메인 모델 | ResNet-50 · LP-FT (Linear Probing → layer4 Fine-Tuning) |

<p align="center"><img src="assets/confusion_matrix.png" width="520"></p>

## 실험 설계

**데이터** — Google Landmarks Dataset v2에서 랜드마크 15곳 × 장소당 200장 (Train 120 / Val 40 / Test 40)

| 실험 | 학습 범위 | 설명 |
|---|---|---|
| 0. kNN · Centroid | 없음 | 사전학습 ResNet-50 특징(2048차원)만으로 분류하는 기준선 |
| A. Linear Probing | fc | backbone 전체 고정 |
| B. LP-FT | fc → layer4 + fc | fc 5 epoch 후 layer4까지 풀어 15 epoch |
| C. Full Fine-Tuning | 전 층 | 처음부터 전 층 학습 |

- 각 실험을 시드 3개(0, 1, 2)로 반복하고, **val Macro-F1**로만 메인 모델을 선택한 뒤 test는 마지막에 한 번 평가
- 사전 고정한 선택 규칙: 1위와의 차이가 `max(1%p, 시드 표준편차)` 이내면 **더 단순한 방식(A < B < C)**을 선택
- 고정한 층의 BatchNorm은 eval 모드로 유지해 running 통계가 변하지 않도록 처리

## 학습 방식 비교

| 실험 | Val Macro-F1 | Test Acc | Train–Val gap |
|---|---|---|---|
| 0. kNN (k=10) | 0.9386 | 0.9083 | — |
| A. Linear Probing | 0.9462 ± 0.0016 | 0.9278 ± 0.0042 | 0.050 |
| **B. LP-FT** | **0.9850 ± 0.0017** | **0.9694 ± 0.0019** | **0.015** |
| C. Full FT | 0.9827 ± 0.0025 | 0.9694 ± 0.0125 | 0.017 |

B와 C의 차이(0.23%p)가 선택 규칙의 동률 범위 안에 있어, 학습 범위가 더 작고 시드 간 편차가 6배 이상 작은 **LP-FT**를 메인 모델로 채택했습니다.

![learning curves](assets/learning_curves.png)

## 가림 실험: 어디를 가려야 위치가 숨겨지는가

메인 모델이 맞힌 Test 사진 581장을 가린 뒤, 모델이 더 이상 장소를 맞히지 못하게 된 비율(위치 보호 성공률)을 비교했습니다.

| 설계 요소 | 조건 |
|---|---|
| 가릴 위치 (6종) | Grad-CAM, RISE (모델이 보는 곳) · 무작위 3회 · Grad-CAM 위치를 다른 사진에 적용(대조군) |
| 가린 면적 | 5 · 10 · 15 · 20 · 25 · 30% — 면적을 먼저 고정해 모든 방법이 같은 넓이를 가리도록 하고 "어디를 가렸는가"만 비교 |
| 채우기 (4종) | 단색 · 블러 · 모자이크 · 텍스처 |
| 통계 | 사진 단위 부트스트랩 95% 신뢰구간 |

![occlusion results](assets/occlusion_results.png)

| 가린 면적 30% (단색) | 위치 보호 성공률 |
|---|---|
| RISE | **48.7%** (44.7–52.8) |
| Grad-CAM | **43.7%** (39.6–47.8) |
| Grad-CAM 위치를 다른 사진에 적용 | 20.5% (17.4–23.8) |
| 무작위 위치 | 12.2% (10.1–14.4) |

- **6개 면적 × 2개 방법(Grad-CAM, RISE) 12개 조건 모두** 무작위 가림보다 성공률이 높았고 신뢰구간도 겹치지 않았습니다. 4가지 채우기 방식에서 모두 같은 결과였습니다.
- 같은 Grad-CAM 위치라도 다른 사진에 옮겨 적용하면 효과가 절반 이하로 떨어져, 효과가 "가운데를 가렸기 때문"이 아니라 **사진마다 모델이 보는 곳을 정확히 가렸기 때문**임을 확인했습니다.
- 메인 모델로 찾은 위치를 가려도 학습 방식이 다른 두 모델(Linear Probing, Full FT)의 정답률이 비슷하게 떨어져, 장소 단서가 특정 모델에만 있는 것이 아님을 확인했습니다.
- 사용자 관점의 상한을 가림 면적 30%로 두었습니다. 그 이상이면 사진을 올리는 의미가 사라지기 때문입니다.

## 실행

Google Colab(GPU)에서 `notebooks/resnet50_transfer_experiments.ipynb`를 순서대로 실행합니다.
데이터는 용량 문제로 포함하지 않았습니다. [Google Landmarks Dataset v2](https://github.com/cvdfoundation/google-landmark)에서 위 15곳의 이미지를 내려받아 `Train/`, `Val/`, `Test/` 폴더 아래 장소별 하위 폴더(폴더 이름 = 라벨)로 나눠 두고, 노트북의 `DATA_ROOT`를 그 경로로 바꾸면 됩니다. 기본값은 Colab에서 구글 드라이브를 연결한 경로(`/content/drive/MyDrive/landmark_data`)입니다.

```bash
pip install -r requirements.txt
```

## 기술 스택

Python · PyTorch · torchvision (ResNet-50) · scikit-learn · Matplotlib
