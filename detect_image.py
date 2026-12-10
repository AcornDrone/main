"""
YOLO26 이미지 객체 탐지
detect_input 폴더의 사진을 전부 탐지해서 detect_output 폴더에 저장
VS Code에서 ▶ (Run Python File) 로 실행
"""
from pathlib import Path

import cv2
from ultralytics import YOLO

# ===== 1. 설정 =====
BASE_DIR = Path(__file__).resolve().parent                     # WORKPLACE 폴더

MODEL_PATH = BASE_DIR / "best.pt"
INPUT_DIR = BASE_DIR / "detect_input"      # 탐지할 사진 폴더 만들어서 탐지할 이미지 넣으면 됩니다.
OUTPUT_DIR = BASE_DIR / "detect_output"    # 결과 저장 폴더 만드시면 됩니다.
CONF = 0.25                                # 신뢰도 기준 (0.05~0.95)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# 폴더가 없으면 만들기
INPUT_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# ===== 2. 탐지할 사진 목록 =====
images = sorted(p for p in INPUT_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTS)
if not images:
    print(f"사진이 없습니다. 여기에 사진을 넣고 다시 실행하세요 → {INPUT_DIR}")
    raise SystemExit

# ===== 3. 모델 불러오기 =====
model = YOLO(str(MODEL_PATH))
print("클래스 목록:", model.names)
print(f"사진 {len(images)}장 탐지 시작\n")

# ===== 4. 사진마다 탐지 =====
for image_path in images:
    result = model.predict(source=str(image_path), conf=CONF, verbose=False)[0]

    counts = {}
    print(f"[{image_path.name}]")
    for box in result.boxes:
        class_id = int(box.cls)                  # 클래스 번호  예) 4
        name = model.names[class_id]             # 클래스 이름  예) "Soldier"
        conf = float(box.conf)                   # 신뢰도       예) 0.81
        x1, y1, x2, y2 = map(int, box.xyxy[0])   # 박스 좌표 (왼쪽 위, 오른쪽 아래)

        counts[name] = counts.get(name, 0) + 1
        print(f"  {name:15s} conf {conf:.2f}  box ({x1}, {y1}) ~ ({x2}, {y2})")

    print(f"  → 총 {len(result.boxes)}개 {counts}  ({result.speed['inference']:.1f} ms)")

    # 박스 그린 이미지 저장 (원래 이름 앞에 result_ 붙임)
    save_path = OUTPUT_DIR / f"result_{image_path.stem}.jpg"
    ok, buf = cv2.imencode(".jpg", result.plot())
    buf.tofile(str(save_path))                   # 한글 경로·파일명도 저장 가능
    print(f"  저장: {save_path.name}\n")

print("완료! 결과 폴더:", OUTPUT_DIR)
