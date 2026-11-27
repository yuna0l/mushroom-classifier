# 🍄 버섯 판별기 — 독버섯·식용버섯 이미지 분류

사진 한 장으로 독버섯인지 식용버섯인지 판별하는 웹사이트입니다. 모델은 브라우저 안에서 실행되며(onnxruntime-web), 사진은 서버로 전송되지 않습니다.

> ⚠️ 학습용 프로젝트입니다. 결과와 관계없이 야생 버섯은 절대 먹지 마세요.

## 데이터
- iNaturalist 관찰 사진 기반 [zkdeng/edible_mushroom_50](https://huggingface.co/datasets/zkdeng/edible_mushroom_50) 중 식용 15종 · 독 13종, 종당 50장 → 실제 사진 1,396장
- 종마다 학습 70 / 검증 15 / 테스트 15 % 분할
- 학습 사진에서만 좌우 반전 · AutoEncoder 변형으로 2,604장 생성 → **총 4,000장**

## 결과 (테스트셋 224장)
| 모델 | 정확도 | 독버섯 재현율 |
|---|---|---|
| CNN (실제 사진만) | 59.8% | 52.9% |
| CNN + 증강 (4,000장) | 60.7% | 56.7% |
| MobileNetV3 전이학습 (4,000장) | 74.1% | 72.1% |
| **MobileNetV3 28종 분류 → 식용/독 합산** (배포) | **79.0%** | **80.8%** |

## 구조
```
augment.py   반전·AutoEncoder 증강으로 4,000장 구성
train.py     4개 모델 학습·비교, 최고 모델을 site/model.onnx 로 내보내기
site/        정적 웹사이트 (index.html, model.onnx, metrics.json, aug_example.jpg)
```

## 다시 학습하기
```bash
pip install torch torchvision pillow onnx onnxscript
python augment.py <이미지폴더> <증강출력폴더> site
python train.py <이미지폴더> site <증강출력폴더>/manifest.json
```

## 로컬 실행 / 배포
```bash
python3 -m http.server 8765 -d site
```
Vercel은 `vercel.json`의 `outputDirectory: site` 설정으로 빌드 없이 정적 배포됩니다.
