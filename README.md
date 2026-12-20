# TelePIX · 로봇 팔의 부품 양면 검사와 분류

[9쪽 연구 요약 PDF](TelePIX/TelePIX.pdf) · [35쪽 상세 보고서 PDF](TelePIX/detail/report.pdf) · [실험별 근거](TelePIX/detail/evidence_map.md) · [연구 코드](TelePIX/detail/source/)

한쪽에서 정상으로 보이는 부품도 반대쪽 돌기가 빠져 있을 수 있다. 로봇이 전문가의 시범을 따라 부품을 집고 돌리는 동작을 배우면, 두 면의 결함을 확인하고 판정에 맞는 상자에 놓을 수 있을까?

**동작의 정확도가 높아져도 검사 성능이 함께 향상되지는 않았다.** 후속 실험에서 안전 파지는 24회 중 5회에서 12회로 늘었지만, 양면 촬영 기준을 충족한 횟수는 3회에서 0회로 줄었다. 별도의 공식 평가에서는 새로운 위치 100곳 모두에서 파지 전에 멈췄다.

## 보고서와 영상 열기

1. GitHub에서 **Code → Download ZIP**을 선택하고 전체 압축을 푼다. 이미 저장소를 복제했다면 이 단계는 건너뛴다.
2. 폴더 안의 [TelePIX/index.html](TelePIX/index.html)을 Chrome 또는 Edge에서 연다. 하단 메뉴나 방향키로 페이지를 이동하고, 이미지를 누르면 원본을 확대할 수 있다.
3. **실험 영상**에서 요약 영상 6편과 주요 시점을 확인한다. **상세 보고서**를 누르면 현재 쪽과 관련된 [상세 본문](TelePIX/detail/index.html)으로 이동한다. 상세본에는 비교 영상 8편과 실험 기록이 있다.

파일의 상대 위치를 유지하면 인터넷이나 별도 서버, Python 설치 없이 볼 수 있다. GitHub에서 바로 읽을 때는 상단의 PDF 링크를 이용한다.

## 같은 동작에서 촬영 시점만 바꾼 경우

| 10.60초 · 검사 영역이 가려진 상태 | 12.35초 · 돌기가 빠진 자리가 보이는 상태 |
|:---:|:---:|
| ![로봇 손목이 검사 영역을 가린 장면](TelePIX/detail/assets/img/T11_5300.png) | ![검사 높이에서 첫 번째 면이 보이는 장면](TelePIX/detail/assets/img/T11_6175.png) |
| 불량 확률 25.27% · 정상으로 오판 | 불량 확률 99.96% · 불량으로 판별 |

[같은 실행의 녹화 영상](TelePIX/media/timing.mp4)에서 첫 번째 사진의 시점만 1.75초 늦췄다. 반대쪽 사진은 21.00초로 고정하고 같은 판별 모델로 분석했다. 학습 위치 한 곳의 기록을 사후에 비교한 사례로, 공식 자율 검사 성공 횟수에는 포함하지 않았다.

## 연구 설계

MuJoCo에서 Doosan A0912 로봇 팔과 Robotiq 2F-85 그리퍼를 사용했다. 분류 오류가 어디에서 생겼는지 추적하기 위해 작업을 세 단계로 나눴다.

| 단계 | 구현과 역할 |
|---|---|
| A · 검사 행동 | 작업·검사 카메라 영상과 관절각, 그리퍼 간격을 바탕으로 행동 예측 모델(ACT)이 연속 명령을 예측한다. 유한 상태 기계(FSM)가 단계 전환과 촬영 시점을 관리한다. |
| B · 불량 판별 | ResNet18이 양면 사진을 함께 분석한다. 불량 확률이 50% 이상이면 불량 상자를 지정한다. |
| C · 분류 및 배치 | 분류용 ACT가 영상과 로봇 상태, 목적지를 바탕으로 부품을 옮기고 그리퍼를 여는 동작을 예측한다. |

[전문가 시범](TelePIX/media/demo.mp4)은 시뮬레이터의 부품 위치와 자세로 경로를 계산하고 목적지를 미리 지정했다. 시범 271회 중 저장 완료 기록이 없는 1회를 제외해 예비 20회, 학습 200회, 검증 50회로 나눴다.

## 평가 결과

### 공식 평가

| 평가 조건 | 결과 |
|---|---|
| [자율 검사와 분류](TelePIX/media/stop.mp4) · 학습과 모델 선택에 사용하지 않은 100곳 | **전체 작업 완수 0/100**. 처음 발생한 문제는 초기 안정화 시간 초과 90회, 접근 중 충돌 8회, 접근 시간 초과 2회였다. |
| 불량 판별만 평가 · 전문가가 촬영한 불량 50개와 정상 50개 | 한 면으로는 불량 25/50개, 양면으로는 50/50개를 검출했다. 두 조건 모두 정상 부품의 오판은 0/50개였다. |
| 분류 및 배치만 평가 · 파지 자세 36가지 × 목적지 2곳 | 안전 배치 기준을 충족하고 제어가 정상 종료된 경우는 **0/72**였다. |

통합 평가에서는 판별과 배치 단계에 도달하지 못했다. 초기 안정화가 지연된 원인은 확인되지 않았다.

### 후속 비교 실험

| 측정 항목 | 기준 모델 | 추가 학습 모델 |
|---|---:|---:|
| [손끝 위치 예측의 평균 오차](TelePIX/detail/assets/dev/paired_validation.csv) · 검증 시범 50회 | 3.48 mm | 2.67 mm |
| [안전 파지](TelePIX/detail/assets/dev/results.csv) · 같은 24곳 | 5/24 | 12/24 |
| [양면 촬영 기준 충족](TelePIX/detail/assets/dev/results.csv) · 같은 24곳 | 3/24 | 0/24 |

학습 위치 12곳과 검증 위치 12곳을 다시 사용했다. 추가 학습 후에도 [부품을 충분히 돌리지 못한 사례](TelePIX/media/turn.mp4)와 [손목 회전 속도가 촬영 기준을 넘은 사례](TelePIX/media/signal.mp4)가 있었다. 후속 실험에서는 상자 배치를 평가하지 않았다. 모든 실험은 시뮬레이션에서 진행했다.

## 저장된 결과 검증

아래 명령은 **저장소 루트**에서 실행한다. 보고서 열람에는 필요하지 않다.

### 상세 자료 무결성 확인

Windows PowerShell과 Python 3.11 기준이다. 표준 라이브러리만 사용한다.

```powershell
py -3.11 -I -B TelePIX/detail/reproduce.py verify
```

정상이면 `verified 261`이 출력된다. 검사 범위는 [상세본 파일 명세](TelePIX/detail/inventory.json)에 등록된 261개 파일과 관련 기록이다. 9쪽 요약본은 이 명세에 포함되지 않는다.

### 공식 통계 재계산

새 가상환경에 NumPy 1.26.4를 설치한다. 처음 설치할 때는 인터넷 연결이나 로컬 설치 파일이 필요하다.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: numpy==1.26.4
.\.venv\Scripts\python.exe -I -B TelePIX/detail/reproduce.py results --out stats-output
```

[공식 결과표](TelePIX/detail/data/table.json)에서 계산한 통계를 [배포 통계](TelePIX/detail/data/statistics.json)와 대조하고 `stats-output/`에 `statistics.json`과 `positions.svg`를 만든다. 출력 폴더는 매번 새 경로를 지정한다. 가상환경과 출력 폴더는 `TelePIX/detail/` 밖에 둔다.

후속 실험의 24곳을 다시 집계하는 방법은 [상세 실행 안내](TelePIX/detail/README.md)의 **수치 확인 3**에 있다. [기록 번호 대응표](TelePIX/detail/identifiers.md)에서 보고서의 모델 이름과 CSV 표기를 대조할 수 있다.

## 제공 범위

[시뮬레이션·학습·평가 코드](TelePIX/detail/source/sim/), [실험 설정](TelePIX/detail/source/configs/), [테스트](TelePIX/detail/source/tests/), [결과 데이터](TelePIX/detail/data/)를 포함한다. 전체 시범 데이터, 물리 로그 원본, 학습 가중치와 로봇 메시는 포함하지 않는다. 저장된 통계를 검증할 수 있으며, 학습이나 독립 평가 전체를 다시 실행하려면 별도 자료가 필요하다.

[로봇 자산 출처](TelePIX/detail/source/assets/README.md) · [자산 고지](TelePIX/detail/notices/) · [Pretendard 글꼴 라이선스](TelePIX/media/LICENSE.txt)
