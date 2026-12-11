# 손글씨 숫자 인식

웹 화면에 숫자를 그리면 어떤 숫자인지 예측하는 프로젝트입니다.
scikit-learn의 `load_digits` 데이터(8×8 이미지)로 모델을 학습하고, MLflow로 관리·서빙하며, FastAPI로 웹 화면을 제공합니다.

## 구조

```
브라우저  →  FastAPI (8000)  →  MLflow 모델 서버 (5001)
                                      ↑
train.py  →  MLflow 추적 서버 (5000) ─┘
```

| 파일 | 역할 |
|---|---|
| `train.py` | 모델 4개(LogisticRegression, SVC)를 학습하고 MLflow에 `digits` 이름으로 등록 |
| `app/main.py` | 웹 서버. 입력을 검사해 모델 서버에 예측 요청 |
| `app/static/index.html` | 숫자를 그리는 화면 |
| `tests/test_api.py` | API 테스트 |

## 설치

Python 3.11에서 작성했습니다. 아래 명령은 Windows PowerShell 기준입니다.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 실행

터미널 3개를 사용합니다. 각 터미널에서 먼저 가상환경을 켜주세요.

### 1. MLflow 추적 서버 (터미널 1)

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
```

### 2. 모델 학습 후 서빙 (터미널 2)

```powershell
python train.py
```

마지막 줄에 `서빙할 버전 : N`이 출력됩니다. 그 번호를 `N` 자리에 넣어 실행합니다.

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
mlflow models serve -m "models:/digits/N" --port 5001 --env-manager local
```

### 3. 웹 서버 (터미널 3)

```powershell
uvicorn app.main:app --port 8000
```

브라우저에서 http://127.0.0.1:8000 에 접속합니다.

## API

`POST /predict`

0~16 사이의 값 64개(8×8 이미지)를 보냅니다.

```json
{ "pixels": [0, 0, 5, 13, "... 총 64개"] }
```

응답:

```json
{ "digit": 7 }
```

| 상태 코드 | 의미 |
|---|---|
| 422 | 값의 개수나 범위가 잘못됨 |
| 503 | 모델 서버에 연결할 수 없음 |

## 환경 변수

| 이름 | 기본값 |
|---|---|
| `MLFLOW_TRACKING_URI` | `http://127.0.0.1:5000` |
| `MODEL_URL` | `http://127.0.0.1:5001/invocations` |

## 테스트

모델 서버를 켜지 않아도 실행할 수 있습니다.

```powershell
pytest
```
