# DPO 실험

## 1. 학습 데이터 구성
- 공통 Train 질문: 2,598개
- EXAONE 생성 답변: 12,990개
- 추가 검토 대상 제외: 1,202개
- 선호 쌍 구성에 사용한 질문: 761개
- 구성된 선호 쌍: 3,036개
- 동일 질문 내 정답을 chosen, 오답을 rejected로 구성
- 중복 답변 및 검토 필요 항목 제외
- 별도의 거절 선호 쌍은 구성하지 않음

## 2. 학습 설정
- Model: EXAONE-3.5-2.4B-Instruct
- 공통 SFT 없이 원본 모델에서 시작
- Method: DPO + LoRA
- Beta: 0.1
- Learning rate: 5e-6
- Epoch: 1 (실제 0.996)
- Batch size: 1
- Gradient accumulation steps: 16
- LoRA rank: 16
- LoRA alpha: 32
- Seed: 42
- Precision: BF16

## 3. 학습 결과
- GPU: NVIDIA RTX 4000 Ada Generation
- 파일럿 학습: 32개 선호 쌍, 8 steps
- 본학습: 189 steps
- 본학습 시간: 약 19분 10초
- 전체 GPU 작업 시간: 27분 29초
- 최대 GPU allocated memory: 6.61 GiB
- 최대 GPU reserved memory: 19.25 GiB
- Train loss: 0.683659
- 최종 LoRA 가중치 저장 및 검증 완료

Gradient accumulation에 따른 마지막 배치 처리로
실제 학습 epoch는 0.996으로 기록됨.

## 4. 평가
- Valid 288개 답변 생성 완료
- 공통 채점 기준에 따른 Valid 평가 예정
- Test 366개 최종 평가 예정
- 현재 성능 평가 지표는 미확정

## 5. 파일 관리
- scripts/: 데이터 구성, 학습, 생성, 채점 및 비교 코드
- configs/: DPO 학습 설정
- reports/: 데이터 구성 및 학습 결과 집계

의료 데이터 원문, 개별 생성 답변, 모델 가중치,
API 키는 DPO 폴더에 업로드하지 않음.
