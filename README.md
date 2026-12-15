# DeepLearning

통계적 딥러닝 과제: ETTh1 데이터의 과거 오일 온도(OT)와 전력 부하를 이용해 다음 1시간의 OT를 예측한다. Naive, Residual LSTM, Residual TCN을 비교하고, 입력 특징과 모델 설정을 탐색한 뒤 고정 비율 앙상블을 평가한다.

## 파일 구성

| 경로 | 내용 |
|---|---|
| [ETTh1_Fixed_Recipe_Submission.ipynb](ETTh1_Fixed_Recipe_Submission.ipynb) | 선택한 설정으로 새로 학습하고 평가하는 최종 제출용 노트북 |
| [notice/TCN_LSTM_assignment.ipynb](notice/TCN_LSTM_assignment.ipynb) | 과제 안내와 공통 조건 |
| [notice/ETTh1.txt](notice/ETTh1.txt) | 원본 데이터 |
| [notebooks/](notebooks/) | 모델·입력·앙상블 탐색 과정 |

## 예측 및 평가 조건

- 시간순 분할: Train `0:12194`, Validation `12194:14807`, Test `14807:17420` (Python 슬라이스 기준).
- 예측 대상: 예측 직전까지 관측한 값으로 다음 1시간의 OT 예측.
- 표준화: Train의 변수별 평균·표준편차를 모든 구간에 적용.
- 손실: 표준화 OT의 MSE. 평가: 원래 OT 단위의 RMSE.
- Naive: 직전 OT를 그대로 예측. LSTM·TCN: 직전 OT에 모델이 예측한 보정값을 더하는 잔차 예측.
- 모델 선택은 Validation RMSE를 사용하며 Test에서 epoch나 혼합 비율을 다시 선택하지 않는다.

## 최종 모델

입력은 OT, 전력 부하 원자료 6개(HUFL·HULL·MUFL·MULL·LUFL·LULL), OT의 1·3시간 변화량으로 총 9개다.

| 항목 | Residual LSTM | Residual TCN |
|---|---|---|
| 입력 길이 | 6시간 | 48시간 |
| 구조 | hidden size 32, 2층 | 채널 32, residual block 4개 |
| 출력 직전 Dropout | 0.2 | 0 |
| 추가 구조 설정 | 층 사이 Dropout 0 | 블록당 causal convolution 2개, kernel 3, dilation `(1, 1, 1, 1)` |
| 학습률 | 0.0026163616124778937 | 0.00019302426272700576 |

TCN 마지막 출력의 수용 영역은 입력 특징 기준 `1 + 2 × (3 − 1) × 4 = 17`시점이다. 변화량 특징은 더 이전 관측도 참조하므로 원시 관측까지의 의존 범위는 이보다 길다.

최종 예측은 **Naive 40% + LSTM 36% + TCN 24%**로 고정한다. 공통 학습 조건은 batch size 64, seed 42, Adam, 최대 200 epoch, early stopping patience 10이다.

최종 제출용 노트북에서는 참조 TCN(채널 16, Dropout 0, 학습률 0.001)을 먼저 단일 Validation RMSE로 선택한다. 그 예측을 고정해 LSTM을 학습하고, 선택된 LSTM을 고정해 최종 TCN을 학습한다. 최종 두 모델은 고정 비율 앙상블 Validation RMSE가 가장 낮은 epoch를 복원한다. 참조 TCN은 최종 앙상블에 포함하지 않는다.

## 실험 기록

| 노트북 | 주요 비교 |
|---|---|
| [01_experiment.ipynb](notebooks/01_experiment.ipynb) | Naive·LSTM·TCN, 입력 길이 6·24·48시간, TCN 수용 영역 |
| [02_experiment.ipynb](notebooks/02_experiment.ipynb) | LSTM 직접 예측과 잔차 예측 |
| [03_experiment.ipynb](notebooks/03_experiment.ipynb) | TCN 직접 예측과 잔차 예측 |
| [04_experiment.ipynb](notebooks/04_experiment.ipynb) | 급변 가중 학습과 앙상블 |
| [05_experiment.ipynb](notebooks/05_experiment.ipynb) | Naive·LSTM·TCN 혼합 비율 탐색 |
| [06_experiment.ipynb](notebooks/06_experiment.ipynb) | LSTM 추세·이동평균 특징과 Ridge 결합 |
| [07_experiment.ipynb](notebooks/07_experiment.ipynb) | 전력 부하 원자료 추가 효과 |
| [08_experiment.ipynb](notebooks/08_experiment.ipynb) | 급변 탐지와 위험도에 따른 앙상블 전환 |
| [09_experiment.ipynb](notebooks/09_experiment.ipynb) | TCN 추세·이동평균 특징 |
| [10_experiment.ipynb](notebooks/10_experiment.ipynb) | 추세 입력과 고정 비율 앙상블 |
| [11_experiment.ipynb](notebooks/11_experiment.ipynb) | Optuna 기반 LSTM·TCN 순차 튜닝 |
| [12_experiment.ipynb](notebooks/12_experiment.ipynb) | 입력 길이·집계·Dropout·TCN 구조 비교 |
| [13_experiment.ipynb](notebooks/13_experiment.ipynb) | 부하 변화량 추가와 급변 분류 보조 과제 |

최종 설정의 직접 출처는 `11_experiment.ipynb`의 Stage 2 TCN tuning이다. 당시 기록된 선택 과정은 다음과 같다.

| 단계 | Validation RMSE | Naive / LSTM / TCN 비율 |
|---|---:|---|
| 초기 모델·고정 비율 | 0.5737 | 0.50 / 0.25 / 0.25 |
| 초기 모델·비율 조정 | 0.5731 | 0.45 / 0.3575 / 0.1925 |
| LSTM 튜닝 후 | 0.5684 | 0.40 / 0.48 / 0.12 |
| TCN 튜닝 후 | **0.5603** | **0.40 / 0.36 / 0.24** |

위 수치는 이전 탐색 실행의 기록이다. 당시에는 epoch마다 비율도 탐색했지만, 최종 제출용 재학습은 비율을 고정한다. 따라서 재학습 결과가 위 수치와 같다고 보장하지 않으며, 최종 점수는 제출용 노트북 실행 출력과 `final_metrics.csv`를 기준으로 확인한다.

## 최종 제출용 노트북 실행

1. Python 환경에 PyTorch, NumPy, pandas, matplotlib와 Jupyter 실행 환경을 준비한다. 최종 제출용 실행에는 Optuna나 이전 체크포인트가 필요하지 않다.
2. 저장소 루트를 작업 폴더로 사용한다. 현재 코드는 `pd.read_csv("ETTh1.txt")`로 데이터를 읽으므로 원본을 루트에 복사한다.

   ```powershell
   Copy-Item -LiteralPath .\notice\ETTh1.txt -Destination .\ETTh1.txt
   ```

3. `ETTh1_Fixed_Recipe_Submission.ipynb`를 열어 **Run All**을 실행한다.
4. 실행이 완료되면 평가표와 그래프를 확인하고, 출력이 보존된 상태로 노트북을 저장한다.

실험용 노트북은 각 파일의 데이터 경로와 실행 옵션을 확인해 사용한다.

## 생성 결과

최종 실행 결과는 작업 폴더의 `fixed_recipe_results/`에 저장된다.

| 파일 | 내용 |
|---|---|
| `final_metrics.csv` | 최종 평가 지표 |
| `test_predictions.csv` | Test 관측값과 예측값 |
| `prediction.png` | 예측 비교 그래프 |
| `learning_curves.png` | 학습 곡선 |
| `fixed_recipe_ensemble.pt` | 최종 앙상블 체크포인트 |
| `*_best.pt` | 학습 과정에서 선택한 모델 체크포인트 |

Test를 여러 차례 확인한 뒤 진행한 후속 탐색과 평가가 포함되어 있다. 따라서 결과를 완전히 독립된 미관측 Test에 대한 평가로 해석하기에는 한계가 있다.
