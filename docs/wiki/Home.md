# Selective SAM

**도로 사진에서 물체를 박스로 지정하면, Selective SAM은 그 물체의 윤곽을 그릴 때 깊이 정보를 쓸지 결정합니다.** 같은 사진에서도 건물과 하늘에 서로 다른 결정을 내릴 수 있습니다.

[검증 콘솔 열기](https://941-life.github.io/selective_sam_console/console/s8fbe2b2f) · [모델 소스](https://github.com/singolbang/Selective_SAM/tree/add40bbf31f40ec1ee26baf549be97851c27eaf0) · [학습된 가중치 v1.0.1](https://github.com/singolbang/Selective_SAM/releases/tag/v1.0.1)

## 깊이를 언제 쓰면 좋을까?

아래 사진에서 분할할 대상은 **빨간 차량 뒤의 도로**입니다. 왼쪽 아래에서 원본 SAM은 차선을 따라 좁은 띠를 그렸습니다. 가운데 아래에서 깊이를 더한 모델은 두 차선 사이의 노면을 채웠습니다. IoU는 예측과 정답이 겹치는 정도로, 1에 가까울수록 두 영역이 잘 맞습니다.

![원본 깊이를 사용한 테스트 사례. RGB와 깊이 지도, 정답, 원본 SAM, 깊이 융합, 선택 결과를 비교한다.](https://raw.githubusercontent.com/singolbang/Selective_SAM/add40bbf31f40ec1ee26baf549be97851c27eaf0/assets/examples/adapter_on.png)

이 사례에서 깊이를 사용하자 IoU가 **0.002에서 0.982**로 올랐습니다. 반대로 깊이 지도의 일부가 비어 있으면 융합이 오히려 윤곽을 흐릴 수 있습니다. 선택기는 먼저 원본 SAM의 결과를 보고, 대상마다 깊이를 더할지 판단합니다.

## 문서 안내

| 궁금한 점 | 읽을 페이지 |
| --- | --- |
| 설치 없이 성공 사례와 실패 사례를 비교하려면? | [[시연 가이드]] |
| 깊이를 어디에 더하고, 누가 최종 마스크를 그릴까? | [[모델 구조]] |
| 깊이 지도와 대상 박스는 어디서 얻을까? | [[데이터와 평가 조건]] |
| 내 이미지나 공개 테스트 장면을 실행하려면? | [[설치와 추론]] |
| 어댑터와 선택기는 어떤 정답으로 학습할까? | [[학습과 재현]] |
| 선택기가 항상 융합할 때보다 얼마나 도움이 될까? | [[실험 결과]] |

## 테스트 결과 요약

DeLiVER 전방 영상 1,897장의 대상 5,691개에 **정답 영역에서 만든 박스**를 제공했습니다. 표의 각 값은 대상별 IoU의 평균입니다.

| 깊이 조건 | 원본 SAM 2.1 Tiny | 항상 융합 | 선택적 융합 |
| --- | ---: | ---: | ---: |
| 원본 깊이 | 0.7370 | 0.7907 | **0.7962** |
| 손상 깊이 | 0.7370 | 0.7663 | **0.7823** |

손상 조건에서는 선택적 융합이 항상 융합보다 평균 IoU를 **0.0160** 높였습니다. 손상 강도는 초기 테스트 확인 후 조정했으므로 이 행은 탐색적 결과로 해석합니다. [평가 설정](https://github.com/singolbang/Selective_SAM/blob/add40bbf31f40ec1ee26baf549be97851c27eaf0/configs/final.yaml) · [공개 결과표](https://github.com/singolbang/Selective_SAM/blob/add40bbf31f40ec1ee26baf549be97851c27eaf0/README.md#결과)
