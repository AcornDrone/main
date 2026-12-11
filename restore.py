"""
Team Dfence 악천후 이미지 복원 (단일 파일)

전체 흐름 (v4, 기본 --model deep)
  입력 사진 + 환경(dark/dust/fog/rain)
    1) 되살리기 : 딥러닝(DeepRestore)이 입력 사진만 보고 복원 이미지 R 출력
    2) 신뢰도   : 같은 딥러닝이 픽셀마다 "실제 정보가 남아 있는 정도" C (0~1)도 출력
                  학습 때만 고전 기법(물리 공식)을 선생님으로 사용
                  fog, dust, rain : 투과율 t 가 낮을수록(짙을수록) C 낮음
                  dark            : 밝기 L 이 낮을수록(빛이 없을수록) C 낮음
    3) 만들어내기: C 가 낮은 곳만 이미지 채우기(inpainting)로 채움 -> 표시용 이미지 D
    4) 탐지      : YOLO 는 R (images 폴더) 로만 탐지한다. D 는 사람이 보는 화면용
    5) 화면      : D 에서 생성된 영역은 빗금 + 테두리로 표시 (display 폴더)

모델 5종 (--model)
  deep   : [v4 기본] 순수 딥러닝. 복원할 때 공식 계산 없음 (학습 때만 고전 기법을 선생님으로 사용)
  hybrid : [v3] 고전 기법 결과 P 에 딥러닝 보정(최대 ±0.3)을 더함. 학습 시작점 = 고전 기법 그대로
  prior  : 고전 기법만 사용 (학습 없음, 비교 기준)
  phys   : v1, v2 물리 기반 딥러닝 (이전 버전)
  unet   : 기본 U-Net (이전 버전)

폴더 구조 (이 파일은 defence_project_1 바로 아래에 둔다):
defence_project_1/
  restore.py                      <- 이 파일
  data_set/                       <- synth_weather.py 결과 (pairs.csv, weather/...)
  runs/[모델]_[버전]/             <- 가중치(best.pt), 학습 기록, 확인용 이미지
  runs/prior_cache_p1/            <- 고전 기법 결과 저장(처음 한 번 계산, 이후 재사용). 지워도 다시 만들어짐
  restored/[모델]_[버전]/
    [환경]/[split]/images, labels <- 복원 이미지 R (YOLO 탐지용) + 라벨
    [환경]/[split]/display        <- 표시용 D (생성 영역 빗금 표시)
    [환경]/[split]/conf           <- 신뢰도 지도 (빨강 = 믿기 어려운 곳)
    [환경]/data.yaml              <- YOLO 평가용
    compare/                      <- 입력 | 복원 R | 표시용 D | 원본
    metrics_[split].csv, gen_[split].csv
    infer/[환경]/                 <- 실제 사진 결과 (R, display, conf, compare)

설치: pip install torch opencv-python numpy

실행:
  python restore.py train                                     (v4 순수 딥러닝 학습: runs/deep_v4)
  python restore.py test                                      (test 평가 + 복원/생성 이미지 저장)
  python restore.py infer --input runs/real_images/fog --weather fog
  python restore.py train --data both --tag v5                 (합성 + CycleGAN 생성 데이터로 학습: runs/deep_v5)
  python restore.py test --model prior                        (고전 기법만으로 평가: 학습 없음)
  python restore.py train --model hybrid --tag v3             (v3 학습)
  python restore.py test --model hybrid --tag v3              (test 평가 + 복원/생성 이미지 저장)
  python restore.py infer --model hybrid --tag v3 --input runs/real_images/fog --weather fog
  --gen-thr 0.5 : 신뢰도가 이 값보다 낮은 곳을 생성 영역으로 봄 / --no-gen : 생성 단계 끔
"""
import argparse
import csv
import os
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

BASE = Path(__file__).resolve().parent
DATASET = BASE / "data_set"
WEATHER_DIR = DATASET / "weather"
WEATHERS = ["dark", "dust", "fog", "rain"]
W2I = {w: i for i, w in enumerate(WEATHERS)}
IMG_EXTS = [".jpg", ".jpeg", ".png"]

RESTORED = BASE / "restored"   # 복원 이미지 저장 위치 (data_set 과 같은 높이)
PRIOR_VERSION = "p1"           # 고전 기법을 바꾸면 이 값을 바꿔서 캐시를 새로 만든다
PRIOR_CACHE = BASE / "runs" / f"prior_cache_{PRIOR_VERSION}"
CACHE_SIDE = 1024              # 캐시와 학습에 쓰는 최대 변 길이 (test/infer 의 --max-side 기본값과 같음)


def run_name(args):
    return f"{args.model}_{args.tag}"            # 예) hybrid_v3


def runs_dir(args):
    return BASE / "runs" / run_name(args)        # 가중치와 학습 기록


def restored_dir(args):
    return RESTORED / run_name(args)             # 복원 이미지


def uses_prior(model_name):
    """학습·평가 때 고전 기법 결과(캐시)가 필요한 모델"""
    return model_name in ("hybrid", "prior", "deep")


def prior_at_inference(model_name):
    """복원할 때도 고전 기법을 계산해서 입력으로 넣는 모델 (deep 은 학습 때만 씀)"""
    return model_name in ("hybrid", "prior")


def read_class_names():
    yml = DATASET / "KIIT-MiTA" / "KIIT-MiTA.yml"
    names, in_names = [], False
    if yml.exists():
        for line in yml.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("names:"):
                in_names = True
                continue
            if in_names and line.strip().startswith("- "):
                names.append(line.strip()[2:].strip())
            elif in_names and line.strip():
                break
    return names


# ============================================================
# 1. 이미지 입출력
# ============================================================

def read_image(path, flag=cv2.IMREAD_COLOR):
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flag)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img


def save_image(img, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(path.suffix, img)
    if ok:
        buf.tofile(str(path))


def limit_side(img, max_side):
    """최대 변을 max_side 이하로 줄임"""
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)


# ============================================================
# 2. 고전 기법(물리 공식) 복원 + 신뢰도 지도
# ============================================================

def _guided(I, p, r, eps):
    """가이드 필터: 경계는 살리고 값만 부드럽게 (I 는 기준 이미지, p 는 다듬을 값)"""
    box = lambda a: cv2.boxFilter(a, -1, (r, r))
    mI, mp = box(I), box(p)
    a = (box(I * p) - mI * mp) / (box(I * I) - mI * mI + eps)
    b = mp - a * mI
    return box(a) * I + box(b)


def _smooth(x, lo, hi):
    """lo 이하 0, hi 이상 1, 사이는 부드럽게 (신뢰도 계산용)"""
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32)


def _dehaze(img, omega=0.85, t0=0.25):
    """Dark Channel Prior 안개 제거. 대기 산란 모델 I = J*t + A*(1-t) 에서 J 를 역산. (J, t) 반환"""
    I = img.astype(np.float32) / 255
    patch = max(7, int(max(img.shape[:2]) / 40) | 1)
    kernel = np.ones((patch, patch), np.uint8)
    dark = cv2.erode(I.min(axis=2), kernel)
    n = max(1, int(dark.size * 0.001))                               # 가장 뿌연 상위 0.1% 픽셀 = 대기광 A
    A = I.reshape(-1, 3)[np.argsort(dark.ravel())[-n:]].mean(axis=0)
    t = 1 - omega * cv2.erode((I / np.maximum(A, 1e-3)).min(axis=2), kernel)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    t = np.clip(_guided(gray, t.astype(np.float32), max(15, patch * 4), 1e-3), 0, 1)
    J = (I - A) / np.maximum(t, t0)[..., None] + A
    return np.clip(J * 255, 0, 255).astype(np.uint8), t


def _gray_world(img, strength=0.8):
    """색 치우침 보정 (황사의 노란 빛 제거)"""
    x = img.astype(np.float32)
    m = x.reshape(-1, 3).mean(0)
    gain = 1 + (m.mean() / np.maximum(m, 1e-3) - 1) * strength
    return np.clip(x * gain, 0, 255).astype(np.uint8)


def _low_light(img, gamma=0.6):
    """야간 밝기 보정 (Retinex 방식). 조명 L 을 추정해 나눠 줌. (J, L) 반환"""
    I = img.astype(np.float32) / 255
    L = I.max(axis=2)
    L = np.clip(_guided(L, L, max(15, int(max(img.shape[:2]) / 30)), 1e-2), 1e-3, 1)
    J = np.clip(I / np.maximum(L ** gamma, 0.08)[..., None] * 255, 0, 255).astype(np.uint8)
    return cv2.bilateralFilter(J, 5, 25, 5), L


def prior_restore(img, weather):
    """
    고전 기법 복원. img: RGB uint8
    반환: P (RGB uint8, 1차 복원), C (float32 0~1, 신뢰도: 1 = 실제 정보가 충분, 0 = 정보 거의 없음)
    """
    if weather == "fog":
        P, t = _dehaze(img, omega=0.85, t0=0.25)
        C = _smooth(t, 0.20, 0.45)
    elif weather == "dust":
        P, t = _dehaze(_gray_world(img, 0.85), omega=0.8, t0=0.25)
        P = _gray_world(P, 0.5)
        C = _smooth(t, 0.20, 0.45)
    elif weather == "dark":
        P, L = _low_light(img)
        C = _smooth(L, 0.015, 0.08)
    elif weather == "rain":
        J, t = _dehaze(img, omega=0.6, t0=0.4)                          # 빗발 장막 약하게 제거
        base = cv2.bilateralFilter(J, 9, 40, 9).astype(np.float32)
        detail = J.astype(np.float32) - base
        detail = np.where(detail > 0, detail * 0.35, detail)            # 밝은 빗줄기(양의 디테일) 억제
        P = np.clip(base + detail, 0, 255).astype(np.uint8)
        C = _smooth(t, 0.20, 0.45)
    else:
        raise ValueError(weather)
    return P, C


# ---------- 고전 기법 결과 캐시 (학습 때 매번 계산하면 느리므로 처음 한 번만 계산) ----------

def cache_paths(inp_path, split, weather, identity):
    """identity=True 이면 '깨끗한 원본에 고전 기법을 적용한 결과' (맑은 곳을 건드리지 않게 학습할 때 사용)"""
    stem = inp_path.stem + ("_id" if identity else "")
    source = inp_path.parts[-5]                       # weather(합성) 또는 gan(생성): 이름이 같아도 섞이지 않게
    folder = PRIOR_CACHE / source / split / weather
    return folder / f"{stem}_P.jpg", folder / f"{stem}_C.png"


def build_one_cache(item):
    inp, tgt, w, split = item
    for identity, src in ((False, inp), (True, tgt)):
        p_path, c_path = cache_paths(inp, split, w, identity)
        if p_path.exists() and c_path.exists():
            continue
        img = limit_side(read_image(src), CACHE_SIDE)
        P, C = prior_restore(img, w)
        p_path.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(P, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        buf.tofile(str(p_path))
        save_image((C * 255).astype(np.uint8), c_path)


def build_cache(pairs, split):
    todo = [(inp, tgt, w, split) for inp, tgt, w in pairs
            if not all(p.exists() for idn in (False, True) for p in cache_paths(inp, split, w, idn))]
    if not todo:
        return
    print(f"고전 기법 결과 계산 중 ({split}, {len(todo)}쌍, 처음 한 번만): {PRIOR_CACHE / split}")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        for i, _ in enumerate(ex.map(build_one_cache, todo), 1):
            if i % 100 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  ({time.time() - t0:.0f}s)")


# ============================================================
# 3. 데이터: (합성 이미지, 원본 이미지, 환경) 쌍
# ============================================================

# 학습 데이터 종류 (--data)
#   synth : synth_weather.py 가 공식으로 만든 합성 (data_set/weather, pairs.csv)
#   gan   : weather_gan.py 가 CycleGAN 으로 만든 생성 (data_set/gan, pairs_gan.csv)
#   both  : 둘 다
DATA_SOURCES = {"synth": (DATASET / "pairs.csv", WEATHER_DIR, "python synth_weather.py"),
                "gan": (DATASET / "pairs_gan.csv", DATASET / "gan", "python weather_gan.py generate --weather [환경]")}


def find_pairs(split, limit=0, data="synth"):
    """split(train/val/test)의 (입력 경로, 정답 경로, 환경) 목록을 반환"""
    pairs = []
    for name in (["synth", "gan"] if data == "both" else [data]):
        csv_path, root, how = DATA_SOURCES[name]
        if not csv_path.exists():
            print(f"[오류] {csv_path} 가 없습니다. 먼저 {how} 를 실행하세요.")
            continue
        per_weather = {w: 0 for w in WEATHERS}
        with open(csv_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                w = r["weather"]
                if r["split"] != split or w not in per_weather:
                    continue
                if limit and per_weather[w] >= limit:
                    continue
                inp = root / w / split / "images" / r["image"]
                tgt = DATASET / r["clean"]                     # 정답: KIIT-MiTA 원본
                if inp.exists() and tgt.exists():
                    pairs.append((inp, tgt, w))
                    per_weather[w] += 1
        if data == "both":
            print(f"  {name} {split}: " + ", ".join(f"{w} {n}" for w, n in per_weather.items()))
    return pairs


def to_tensor(a):
    if a.ndim == 2:
        a = a[..., None]
    return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float() / 255.0


class PairDataset(Dataset):
    """
    학습: 같은 위치를 잘라낸 패치 + 뒤집기 / 평가: 고정 크기로 줄인 전체 이미지
    use_prior=True 이면 입력이 7채널: [원래 입력 3 | 고전 기법 결과 P 3 | 신뢰도 C 1]
    """

    def __init__(self, pairs, split, train, crop=128, eval_size=256, repeat=1, identity=0.0, use_prior=False):
        self.pairs = pairs
        self.split = split
        self.train = train
        self.identity = identity  # 학습 때 이 확률로 입력을 깨끗한 원본으로 바꿈 ("맑으면 그대로 두기" 학습)
        self.crop = crop
        self.eval_size = eval_size
        self.repeat = repeat
        self.use_prior = use_prior

    def __len__(self):
        return len(self.pairs) * (self.repeat if self.train else 1)

    def __getitem__(self, idx):
        inp_path, tgt_path, weather = self.pairs[idx % len(self.pairs)]
        identity = self.train and random.random() < self.identity
        y = read_image(tgt_path)
        x = y.copy() if identity else read_image(inp_path)   # 입력 = 정답: 악천후가 없으면 바꾸지 않아야 함
        layers = [x, y]
        if self.use_prior:
            p_path, c_path = cache_paths(inp_path, self.split, weather, identity)
            P, C = read_image(p_path), read_image(c_path, cv2.IMREAD_GRAYSCALE)
            h, w = P.shape[:2]
            layers = [cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA) if a.shape[:2] != (h, w) else a
                      for a in layers] + [P, C]

        if self.train:
            h, w = layers[0].shape[:2]
            if min(h, w) < self.crop:  # 너무 작은 이미지는 키움
                s = self.crop / min(h, w)
                size = (int(w * s) + 1, int(h * s) + 1)
                layers = [cv2.resize(a, size) for a in layers]
                h, w = layers[0].shape[:2]
            top, left = random.randint(0, h - self.crop), random.randint(0, w - self.crop)
            layers = [a[top:top + self.crop, left:left + self.crop] for a in layers]
            if random.random() < 0.5:
                layers = [a[:, ::-1] for a in layers]
            if random.random() < 0.5:
                layers = [a[::-1] for a in layers]
        else:
            size = (self.eval_size, self.eval_size)
            layers = [cv2.resize(a, size, interpolation=cv2.INTER_AREA) for a in layers]

        x, y = to_tensor(layers[0]), to_tensor(layers[1])
        if self.use_prior:
            x = torch.cat([x, to_tensor(layers[2]), to_tensor(layers[3])], dim=0)
        return x, y, W2I[weather]


# ============================================================
# 4. 모델
# ============================================================

class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x):
        return self.body(x)


class UNet(nn.Module):
    """3단계로 줄였다 키우는 U-Net. weather는 쓰지 않음 (블랙박스 방식)"""
    multiple = 8

    def __init__(self, base=16, cin=3):
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
        self.enc1, self.enc2, self.enc3 = ConvBlock(cin, c1), ConvBlock(c1, c2), ConvBlock(c2, c3)
        self.mid = ConvBlock(c3, c4)
        self.up3, self.dec3 = nn.ConvTranspose2d(c4, c3, 2, stride=2), ConvBlock(c3 * 2, c3)
        self.up2, self.dec2 = nn.ConvTranspose2d(c3, c2, 2, stride=2), ConvBlock(c2 * 2, c2)
        self.up1, self.dec1 = nn.ConvTranspose2d(c2, c1, 2, stride=2), ConvBlock(c1 * 2, c1)
        self.out = nn.Conv2d(c1, 3, 1)

    def features(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        m = self.mid(F.max_pool2d(e3, 2))
        d3 = self.dec3(torch.cat([self.up3(m), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        return self.dec1(torch.cat([self.up1(d2), e1], dim=1))

    def forward(self, x, weather=None):
        return torch.clamp(x + self.out(self.features(x)), 0, 1)


class HybridRestore(nn.Module):
    """
    v3: 고전 기법 결과 P 를 출발점으로, 딥러닝은 '얼마나 고칠지'만 학습 (최대 ±max_fix)
    입력: [원래 입력 3 | P 3 | 신뢰도 C 1] + 환경 정보 4 = 11채널
    출력: R = P + max_fix * tanh(보정값)
    출력층을 0으로 시작 -> 학습 전에는 고전 기법과 똑같음. 학습은 고전 기법보다 나아지는 방향으로만 진행
    """
    multiple = 8
    max_fix = 0.3

    def __init__(self, base=16):
        super().__init__()
        self.net = UNet(base, cin=7 + len(WEATHERS))
        nn.init.zeros_(self.net.out.weight)
        nn.init.zeros_(self.net.out.bias)

    def forward(self, x, weather):
        n, _, h, w = x.shape
        cond = F.one_hot(weather, len(WEATHERS)).float()[:, :, None, None].expand(n, len(WEATHERS), h, w)
        fix = self.net.out(self.net.features(torch.cat([x, cond], dim=1)))
        return torch.clamp(x[:, 3:6] + self.max_fix * torch.tanh(fix), 0, 1)


class DeepRestore(nn.Module):
    """
    v4: 순수 딥러닝 복원. 복원할 때는 [입력 사진 + 환경 정보]만 쓰고 공식 계산을 하지 않음
    출력 2개
      R : 복원 이미지 = 입력 + 보정값 (보정값 0에서 출발)
      C : 신뢰도 지도 (0~1) -> 생성 단계에서 채울 곳을 정함
    학습 때만 고전 기법을 '선생님'으로 사용
      손실 = |R - 원본|  +  prior_weight * |R - 고전 기법 결과|  +  conf_weight * |C - 고전 기법 신뢰도|
      두 번째 항: 합성 데이터만 외우지 말고 실제 사진에서도 통하는 공식의 방향을 따르게 함
    """
    multiple = 16
    predicts_conf = True

    def __init__(self, base=16):
        super().__init__()
        c1, c2, c3, c4, c5 = base, base * 2, base * 4, base * 8, base * 16
        self.enc1 = ConvBlock(3 + len(WEATHERS), c1)
        self.enc2, self.enc3, self.enc4 = ConvBlock(c1, c2), ConvBlock(c2, c3), ConvBlock(c3, c4)
        self.mid = ConvBlock(c4, c5)
        self.up4, self.dec4 = nn.ConvTranspose2d(c5, c4, 2, stride=2), ConvBlock(c4 * 2, c4)
        self.up3, self.dec3 = nn.ConvTranspose2d(c4, c3, 2, stride=2), ConvBlock(c3 * 2, c3)
        self.up2, self.dec2 = nn.ConvTranspose2d(c3, c2, 2, stride=2), ConvBlock(c2 * 2, c2)
        self.up1, self.dec1 = nn.ConvTranspose2d(c2, c1, 2, stride=2), ConvBlock(c1 * 2, c1)
        self.head_r = nn.Conv2d(c1, 3, 3, padding=1)      # 보정값
        self.head_c = nn.Conv2d(c1, 1, 3, padding=1)      # 신뢰도
        nn.init.zeros_(self.head_r.weight)
        nn.init.zeros_(self.head_r.bias)                  # 학습 전: 입력 그대로
        nn.init.constant_(self.head_c.bias, 3.0)          # 학습 전: 신뢰도 높음

    def forward(self, x, weather, return_conf=False):
        x = x[:, :3]                                      # 7채널이 들어와도 사진 3채널만 사용
        n, _, h, w = x.shape
        cond = F.one_hot(weather, len(WEATHERS)).float()[:, :, None, None].expand(n, len(WEATHERS), h, w)
        e1 = self.enc1(torch.cat([x, cond], dim=1))
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        e4 = self.enc4(F.max_pool2d(e3, 2))
        m = self.mid(F.max_pool2d(e4, 2))
        d4 = self.dec4(torch.cat([self.up4(m), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        f = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        R = torch.clamp(x + self.head_r(f), 0, 1)
        if return_conf:
            return R, torch.sigmoid(self.head_c(f))
        return R


class PriorOnly(nn.Module):
    """고전 기법만 (학습 없음). 입력 7채널 중 P 를 그대로 반환"""
    multiple = 1

    def forward(self, x, weather=None):
        return x[:, 3:6]


class PhysRestore(nn.Module):
    """
    v1, v2 물리 기반 모델 (이전 버전, 비교용)
    t(투과율), A(대기광), S(빗줄기 층), a(밝기 곡선)를 추정해 수식으로 복원한 뒤 보정망으로 다듬음
    """
    multiple = 16
    curve_steps = 8

    def __init__(self, base=16):
        super().__init__()
        c1, c2, c3, c4, c5 = base, base * 2, base * 4, base * 8, base * 16
        self.enc1 = ConvBlock(3 + len(WEATHERS), c1)
        self.enc2, self.enc3, self.enc4 = ConvBlock(c1, c2), ConvBlock(c2, c3), ConvBlock(c3, c4)
        self.mid = ConvBlock(c4, c5)
        self.up4, self.dec4 = nn.ConvTranspose2d(c5, c4, 2, stride=2), ConvBlock(c4 * 2, c4)
        self.up3, self.dec3 = nn.ConvTranspose2d(c4, c3, 2, stride=2), ConvBlock(c3 * 2, c3)
        self.up2, self.dec2 = nn.ConvTranspose2d(c3, c2, 2, stride=2), ConvBlock(c2 * 2, c2)
        self.up1, self.dec1 = nn.ConvTranspose2d(c2, c1, 2, stride=2), ConvBlock(c1 * 2, c1)

        self.head_t = nn.Conv2d(c1, 1, 3, padding=1)
        self.head_s = nn.Conv2d(c1, 3, 3, padding=1)
        self.head_a = nn.Sequential(nn.Linear(c5 + len(WEATHERS), 32),
                                    nn.LeakyReLU(0.1, inplace=True), nn.Linear(32, 3))
        self.head_curve = nn.Conv2d(c1, 3 * self.curve_steps, 3, padding=1)
        self.refine = nn.Sequential(
            nn.Conv2d(3 + c1, c1, 3, padding=1), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(c1, 3, 3, padding=1))

        nn.init.constant_(self.head_t.bias, 3.0)
        nn.init.constant_(self.head_s.bias, -5.0)
        nn.init.zeros_(self.head_curve.weight)
        nn.init.zeros_(self.head_curve.bias)

    def forward(self, x, weather, return_parts=False):
        n, _, h, w = x.shape
        onehot = F.one_hot(weather, len(WEATHERS)).float()
        cond = onehot[:, :, None, None].expand(n, len(WEATHERS), h, w)

        e1 = self.enc1(torch.cat([x, cond], dim=1))
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        e4 = self.enc4(F.max_pool2d(e3, 2))
        m = self.mid(F.max_pool2d(e4, 2))
        d4 = self.dec4(torch.cat([self.up4(m), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        f = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        t = 0.05 + 0.95 * torch.sigmoid(self.head_t(f))
        g = torch.cat([m.mean(dim=(2, 3)), onehot], dim=1)
        A = torch.sigmoid(self.head_a(g))[:, :, None, None]
        S = F.softplus(self.head_s(f))
        alphas = torch.tanh(self.head_curve(f))

        is_rain = (weather == W2I["rain"]).float()[:, None, None, None]
        is_dark = (weather == W2I["dark"]).float()[:, None, None, None]
        j_haze = (x - S * is_rain - A * (1 - t)) / t
        j_dark = x
        for k in range(self.curve_steps):
            a = alphas[:, 3 * k:3 * k + 3]
            j_dark = j_dark + a * j_dark * (1 - j_dark)
        j = torch.clamp(is_dark * j_dark + (1 - is_dark) * j_haze, 0, 1)
        out = torch.clamp(j + 0.2 * torch.tanh(self.refine(torch.cat([j, f], dim=1))), 0, 1)
        if return_parts:
            return out, {"t": t, "A": A, "S": S, "physics": j}
        return out


def build_model(name, base):
    if name == "hybrid":
        return HybridRestore(base)
    if name == "prior":
        return PriorOnly()
    if name == "deep":
        return DeepRestore(base)
    if name == "phys":
        return PhysRestore(base)
    return UNet(base)


# ============================================================
# 5. 평가 지표: PSNR, SSIM
# ============================================================

def psnr(pred, target):
    # 입력 = 정답인 경우 무한대로 튀지 않게 50dB 상한
    mse = F.mse_loss(pred, target, reduction="none").mean(dim=(1, 2, 3))
    return torch.clamp(10 * torch.log10(1.0 / torch.clamp(mse, min=1e-10)), max=50.0).tolist()


def ssim(pred, target):
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    k = torch.tensor(cv2.getGaussianKernel(11, 1.5) @ cv2.getGaussianKernel(11, 1.5).T, dtype=pred.dtype, device=pred.device)
    k = k.expand(3, 1, 11, 11)
    blur = lambda t: F.conv2d(t, k, padding=5, groups=3)
    mu_x, mu_y = blur(pred), blur(target)
    sxx = blur(pred * pred) - mu_x ** 2
    syy = blur(target * target) - mu_y ** 2
    sxy = blur(pred * target) - mu_x * mu_y
    m = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return m.mean(dim=(1, 2, 3)).tolist()


KEYS = ["psnr_before", "psnr_prior", "psnr_after", "ssim_before", "ssim_after"]


def evaluate(model, loader, device):
    """환경별 평균. before = 복원 전 입력, prior = 고전 기법만, after = 모델 복원 결과"""
    model.eval()
    stats = {}
    with torch.no_grad():
        for x, y, wid in loader:
            x, y, wid = x.to(device), y.to(device), wid.to(device)
            p = model(x, wid)
            raw = x[:, :3]
            pp = psnr(x[:, 3:6], y) if x.shape[1] == 7 else [float("nan")] * len(y)
            for wi, *vals in zip(wid.tolist(), psnr(raw, y), pp, psnr(p, y), ssim(raw, y), ssim(p, y)):
                s = stats.setdefault(WEATHERS[wi], [0] + [0.0] * len(KEYS))
                s[0] += 1
                for i, v in enumerate(vals, 1):
                    s[i] += v
    result = {w: dict(n=s[0], **{k: s[i + 1] / s[0] for i, k in enumerate(KEYS)}) for w, s in stats.items()}
    total = sum(r["n"] for r in result.values())
    result["all"] = {k: sum(r[k] * r["n"] for r in result.values()) / max(total, 1) for k in KEYS}
    result["all"]["n"] = total
    return result


def print_eval(title, result):
    print(f"  [{title}] 환경    장수   PSNR 입력 / 고전기법 / 결과      SSIM 입력→결과")
    for w in WEATHERS + ["all"]:
        if w in result:
            r = result[w]
            prior = "  -  " if np.isnan(r["psnr_prior"]) else f"{r['psnr_prior']:5.2f}"
            print(f"           {w:5s} {r['n']:5d}   {r['psnr_before']:5.2f} / {prior} / {r['psnr_after']:5.2f}"
                  f"      {r['ssim_before']:.3f} → {r['ssim_after']:.3f}")


def save_samples(model, dataset, device, path, per_weather=1):
    """환경별로 입력 | (고전 기법) | 복원 | 정답 을 가로로 붙인 확인용 이미지"""
    model.eval()
    rows, used = [], {}
    with torch.no_grad():
        for i in range(len(dataset)):
            x, y, wi = dataset[i]
            if used.get(wi, 0) >= per_weather:
                continue
            used[wi] = used.get(wi, 0) + 1
            p = model(x.unsqueeze(0).to(device), torch.tensor([wi], device=device))[0].cpu()
            parts = [x[:3]] + ([x[3:6]] if x.shape[0] == 7 else []) + [p, y]
            row = (torch.cat(parts, dim=2).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            row = np.ascontiguousarray(row)
            cv2.putText(row, WEATHERS[wi], (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            rows.append(row)
    if rows:
        save_image(np.vstack(rows), path)


def load_model(args, device):
    if args.model == "prior":
        print("모델: 고전 기법만 사용 (학습 없음)")
        return PriorOnly()
    ckpt_path = runs_dir(args) / "best.pt"
    if not ckpt_path.exists():
        print(f"[오류] 학습된 가중치가 없습니다: {ckpt_path}  먼저 python restore.py train --model {args.model} --tag {args.tag} 을 실행하세요.")
        return None
    ckpt = torch.load(ckpt_path, map_location=device)
    model = build_model(ckpt.get("model_name", args.model), ckpt["base"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"가중치: {ckpt_path} (에폭 {ckpt['epoch']}, 검증 PSNR {ckpt['psnr']:.2f})")
    return model


# ============================================================
# 6. 학습
# ============================================================

def train(args):
    if args.model == "prior":
        print("[안내] prior 는 학습이 필요 없습니다. python restore.py test --model prior 로 바로 평가하세요.")
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(os.cpu_count() or 4)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    train_pairs = find_pairs("train", args.limit, args.data)
    valid_pairs = find_pairs("val", args.limit, args.data)
    valid_split = "val"
    if args.limit:  # 외우기 테스트: 학습한 이미지로 그대로 평가
        valid_pairs, valid_split = train_pairs, "train"
    if args.repeat == 0:
        args.repeat = 40 if args.limit else 1
    if not train_pairs:
        print(f"[오류] 학습 데이터가 없습니다. {WEATHER_DIR} 안에 dark, dust, fog, rain 폴더가 있는지 확인하세요.")
        return
    use_prior = uses_prior(args.model)
    if use_prior:
        build_cache(train_pairs, "train")
        build_cache(valid_pairs, valid_split)

    out_dir = runs_dir(args)
    print(f"실행 이름: {run_name(args)} / 장치: {device} / 학습 {len(train_pairs)}쌍 x 패치 {args.repeat}개 / 검증 {len(valid_pairs)}쌍")

    train_ds = PairDataset(train_pairs, "train", train=True, crop=args.crop, repeat=args.repeat,
                           identity=args.identity, use_prior=use_prior)
    valid_ds = PairDataset(valid_pairs, valid_split, train=False, eval_size=args.eval_size, use_prior=use_prior)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    valid_dl = DataLoader(valid_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    model = build_model(args.model, args.base).to(device)
    print(f"모델 파라미터 수: {sum(p.numel() for p in model.parameters()):,}")
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs, eta_min=args.lr * 0.05)

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.csv"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("epoch,train_loss," + ",".join(KEYS) + ","
                + ",".join(f"psnr_{w}" for w in WEATHERS) + ",lr,seconds\n")

    best, result = -1.0, None
    if prior_at_inference(args.model):
        result = evaluate(model, valid_dl, device)
        print_eval("학습 전 = 고전 기법만", result)

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total, count = time.time(), 0.0, 0
        for x, y, wid in train_dl:
            x, y, wid = x.to(device), y.to(device), wid.to(device)
            if args.model == "deep":   # 원본 + 고전 기법(선생님) + 신뢰도
                R, C = model(x, wid, return_conf=True)
                loss = (F.l1_loss(R, y) + args.prior_weight * F.l1_loss(R, x[:, 3:6])
                        + args.conf_weight * F.l1_loss(C, x[:, 6:7]))
            else:
                loss = F.l1_loss(model(x, wid), y)
            optim.zero_grad()
            loss.backward()
            optim.step()
            total += loss.item() * x.size(0)
            count += x.size(0)
        sched.step()
        train_loss = total / count

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            result = evaluate(model, valid_dl, device)
            a = result["all"]
            sec = time.time() - t0
            per_w = " ".join(f"{w}:{result[w]['psnr_after']:.1f}" for w in WEATHERS if w in result)
            print(f"[{epoch:3d}/{args.epochs}] loss {train_loss:.4f} | "
                  f"PSNR {a['psnr_before']:.2f}→{a['psnr_after']:.2f} | "
                  f"SSIM {a['ssim_before']:.3f}→{a['ssim_after']:.3f} | {per_w} | {sec:.0f}s")
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"{epoch},{train_loss:.5f}," + ",".join(f"{a[k]:.4f}" for k in KEYS) + ","
                        + ",".join(f"{result[w]['psnr_after']:.3f}" if w in result else "" for w in WEATHERS)
                        + f",{sched.get_last_lr()[0]:.6f},{sec:.1f}\n")
            if a["psnr_after"] > best:
                best = a["psnr_after"]
                torch.save({"model": model.state_dict(), "model_name": args.model, "base": args.base,
                            "epoch": epoch, "psnr": best}, out_dir / "best.pt")
                save_samples(model, valid_ds, device, out_dir / "samples_best.jpg")
        else:
            print(f"[{epoch:3d}/{args.epochs}] loss {train_loss:.4f}")

    print_eval("검증 마지막 에폭", result)
    print(f"최고 검증 PSNR: {best:.2f} / 가중치: {out_dir / 'best.pt'}")
    print(f"확인용 이미지 (입력 | 고전 기법 | 복원 | 정답): {out_dir / 'samples_best.jpg'}")


# ============================================================
# 7. 복원(R) + 신뢰도(C) + 생성(D)
# ============================================================

def restore_full(model, img, weather, device, max_side, use_prior):
    """
    원래 크기 이미지 복원. 최대 변을 max_side로 줄여 복원한 뒤 원래 크기로 되돌림
    반환: R (RGB uint8), C (float32 0~1, use_prior 가 아니면 None)
    """
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    k = model.multiple
    nh, nw = max(k, int(round(h * s / k)) * k), max(k, int(round(w * s / k)) * k)
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    x = to_tensor(small)
    C = None
    if use_prior:
        P, C = prior_restore(small, weather)
        x = torch.cat([x, to_tensor(P), torch.from_numpy(C)[None]], dim=0)
    wid = torch.tensor([W2I[weather]], device=device)
    with torch.no_grad():
        if getattr(model, "predicts_conf", False):        # deep: 신뢰도도 딥러닝이 예측
            p, c = model(x.unsqueeze(0).to(device), wid, return_conf=True)
            p, C = p[0], c[0, 0].cpu().numpy().astype(np.float32)
        else:
            p = model(x.unsqueeze(0).to(device), wid)[0]
    p = (p.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    R = cv2.resize(p, (w, h), interpolation=cv2.INTER_CUBIC)
    if C is not None:
        C = cv2.resize(C, (w, h), interpolation=cv2.INTER_LINEAR)
    return R, C


SKY_TEXTURE = 0.004   # 이 값보다 무늬가 약하고 사진 위쪽 끝에 붙은 영역은 하늘로 보고 생성하지 않음


def generate_fill(R, C, src, thr=0.5, min_area=0.002):
    """
    신뢰도 C 가 thr 보다 낮은 곳을 '복원 불가 영역'으로 보고 이미지 채우기(inpainting)로 채움
    src: 원래 입력 (하늘 판별에 사용)
    반환: D (채운 이미지), display (D + 생성 영역 빗금·테두리), mask (생성 영역 0/1), 생성 비율
    """
    h, w = R.shape[:2]
    mask = (C < thr).astype(np.uint8)
    k = max(3, int(max(h, w) / 100) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))   # 작은 점 제거
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))  # 작은 구멍 메움
    # 하늘 판별용 무늬 세기: 하늘은 원래 무늬가 없어서 "정보 없음"으로 잡히지만 채울 대상이 아님
    gray = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    texture = cv2.blur(np.abs(cv2.Laplacian(cv2.GaussianBlur(gray, (3, 3), 0), cv2.CV_32F)), (15, 15))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    for i in range(1, n):
        region = lab == i
        if stats[i, cv2.CC_STAT_AREA] < min_area * h * w:                     # 너무 작은 영역 제외
            mask[region] = 0
        elif stats[i, cv2.CC_STAT_TOP] == 0 and texture[region].mean() < SKY_TEXTURE:
            mask[region] = 0                                                  # 위쪽 끝에 붙은 무늬 없는 영역 = 하늘
    ratio = float(mask.mean())
    if ratio == 0:
        return R.copy(), R.copy(), mask, 0.0

    # 채우기는 계산량이 커서 최대 변 512로 줄여서 함
    s = min(1.0, 512 / max(h, w))
    sw, sh = max(1, round(w * s)), max(1, round(h * s))
    small = cv2.resize(R, (sw, sh), interpolation=cv2.INTER_AREA)
    small_mask = (cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
    filled = cv2.inpaint(small, small_mask, 5, cv2.INPAINT_TELEA)
    filled = cv2.resize(filled, (w, h), interpolation=cv2.INTER_CUBIC)

    # 경계가 티 나지 않게 부드럽게 섞음 (생성 영역 안쪽일수록 채운 이미지 비중 큼)
    blur = max(3, int(max(h, w) / 60) | 1)
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (blur, blur), 0)[..., None]
    D = (R.astype(np.float32) * (1 - alpha) + filled.astype(np.float32) * alpha).astype(np.uint8)

    # 화면 표시용: 생성 영역에 노란 빗금 + 테두리
    display = D.copy()
    step = max(10, int(max(h, w) / 60))
    yy, xx = np.mgrid[0:h, 0:w]
    hatch = ((xx + yy) % step < max(2, step // 6)) & (mask > 0)
    display[hatch] = (0.5 * display[hatch] + 0.5 * np.array([255, 220, 0])).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(display, contours, -1, (255, 220, 0), max(2, int(max(h, w) / 400)))
    cv2.putText(display, f"GEN {ratio * 100:.0f}%", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 220, 0), 2)
    return D, display, mask, ratio


def conf_heatmap(C):
    """신뢰도 지도 그림: 빨강 = 믿기 어려운 곳(정보 부족), 파랑 = 믿을 만한 곳"""
    heat = cv2.applyColorMap(((1 - C) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)


def process_one(model, img, weather, device, args, use_prior):
    """복원 R, 신뢰도 C, 생성 D 를 한 번에. 반환: dict"""
    R, C = restore_full(model, img, weather, device, args.max_side, use_prior)
    out = {"R": R, "C": C, "display": None, "ratio": 0.0}
    if C is not None and not args.no_gen:
        _, out["display"], _, out["ratio"] = generate_fill(R, C, img, args.gen_thr)
    return out


def test(args):
    """split(기본 test) 평가 + 복원 이미지 저장"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args, device)
    if model is None:
        return
    model = model.to(device)
    use_prior = uses_prior(args.model)
    infer_prior = prior_at_inference(args.model)

    split = args.split
    if args.data == "both":
        print("[안내] test 는 --data synth 또는 --data gan 중 하나로 평가하세요 (파일 이름이 겹침).")
        return
    pairs = find_pairs(split, args.limit, args.data)
    if not pairs:
        print(f"[오류] {split} 데이터가 없습니다.")
        return
    if use_prior:
        build_cache(pairs, split)
    result = evaluate(model, DataLoader(PairDataset(pairs, split, train=False, eval_size=args.eval_size,
                                                    use_prior=use_prior), batch_size=args.batch), device)
    print_eval(split, result)

    out_root = restored_dir(args)
    out_root.mkdir(parents=True, exist_ok=True)
    compare, gen_rows = {}, []
    for i, (inp, tgt, w) in enumerate(pairs, 1):
        src = read_image(inp)
        o = process_one(model, src, w, device, args, infer_prior)
        folder = out_root / w / split
        save_image(o["R"], folder / "images" / inp.name)                # YOLO 탐지용 (이름은 입력과 같음)
        label = WEATHER_DIR / w / split / "labels" / f"{inp.stem}.txt"
        dst = folder / "labels" / label.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if label.exists():
            shutil.copy2(label, dst)
        else:
            dst.write_text("", encoding="utf-8")
        if o["C"] is not None:
            save_image(conf_heatmap(o["C"]), folder / "conf" / f"{inp.stem}.jpg")
            gen_rows.append((w, inp.name, o["ratio"], float(o["C"].mean())))
        if o["display"] is not None:
            save_image(o["display"], folder / "display" / f"{inp.stem}.jpg")
        if len(compare.setdefault(w, [])) < 3:                          # 환경별 비교 이미지 3장
            ims = [src, o["R"]] + ([o["display"]] if o["display"] is not None else []) + [read_image(tgt)]
            compare[w].append(np.hstack([cv2.resize(m, (256, 256)) for m in ims]))
        if i % 50 == 0 or i == len(pairs):
            print(f"  복원 이미지 저장 {i}/{len(pairs)}")

    names = read_class_names()
    for w in WEATHERS:
        folder = out_root / w
        if not folder.exists():
            continue
        lines = [f"path: {folder.as_posix()}", f"train: {split}/images", f"val: {split}/images", f"test: {split}/images",
                 f"nc: {len(names)}", "names:"] + [f"  {k}: {n}" for k, n in enumerate(names)]
        (folder / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
        if compare.get(w):
            save_image(np.vstack(compare[w]), out_root / "compare" / f"{w}_{split}.jpg")

    with open(out_root / f"metrics_{split}.csv", "w", encoding="utf-8") as f:
        f.write("weather,n," + ",".join(KEYS) + "\n")
        for w in WEATHERS + ["all"]:
            if w in result:
                r = result[w]
                f.write(f"{w},{r['n']}," + ",".join(f"{r[k]:.4f}" for k in KEYS) + "\n")
    if gen_rows:
        with open(out_root / f"gen_{split}.csv", "w", encoding="utf-8") as f:
            f.write("weather,image,gen_ratio,conf_mean\n")
            for row in gen_rows:
                f.write(f"{row[0]},{row[1]},{row[2]:.4f},{row[3]:.4f}\n")
    print(f"복원 이미지 R (YOLO 탐지용, 라벨·data.yaml 포함): {out_root / '[환경]' / split / 'images'}")
    print(f"표시용 D (생성 영역 빗금): {out_root / '[환경]' / split / 'display'}")
    print(f"비교 이미지 (입력 | 복원 R | 표시용 D | 원본): {out_root / 'compare'}")
    print(f"점수 기록: {out_root / f'metrics_{split}.csv'}")


def infer(args):
    """정답 없는 실제 사진 복원. restored/[모델]_[버전]/infer/[환경] 에 저장"""
    if not args.input or not args.weather:
        print("[오류] --input [사진 폴더 또는 파일] 과 --weather [dark/dust/fog/rain] 을 지정하세요.")
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args, device)
    if model is None:
        return
    model = model.to(device)
    use_prior = prior_at_inference(args.model)

    src = Path(args.input)
    if not src.is_absolute() and not src.exists():
        src = BASE / src
    files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXTS)
    out_root = restored_dir(args) / "infer" / args.weather
    for path in files:
        img = read_image(path)
        o = process_one(model, img, args.weather, device, args, use_prior)
        save_image(o["R"], out_root / path.name)
        if o["C"] is not None:
            save_image(conf_heatmap(o["C"]), out_root / "conf" / f"{path.stem}.jpg")
        if o["display"] is not None:
            save_image(o["display"], out_root / "display" / f"{path.stem}.jpg")
        h = 360
        ims = [img, o["R"]] + ([o["display"]] if o["display"] is not None else [])
        row = [cv2.resize(m, (int(img.shape[1] * h / img.shape[0]), h)) for m in ims]
        save_image(np.hstack(row), out_root / "compare" / f"{path.stem}_compare.jpg")
        print(f"  {path.name} 완료 (생성 영역 {o['ratio'] * 100:.0f}%)")
    print(f"복원 이미지 R: {out_root}")
    print(f"비교 이미지 (입력 | 복원 R | 표시용 D): {out_root / 'compare'}")


# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Team Dfence 악천후 이미지 복원")
    parser.add_argument("mode", choices=["train", "test", "infer"])
    parser.add_argument("--model", choices=["deep", "hybrid", "prior", "phys", "unet"], default="deep",
                        help="deep: 순수 딥러닝(v4), hybrid: 고전 기법+딥러닝 보정(v3), prior: 고전 기법만, phys/unet: 이전 버전")
    parser.add_argument("--tag", default="v4", help="버전 이름. 결과 폴더가 [모델]_[버전] 으로 만들어짐 (예: hybrid_v3)")
    parser.add_argument("--split", choices=["val", "test"], default="test", help="test 모드에서 평가하고 복원할 split")
    parser.add_argument("--epochs", type=int, default=30, help="전체 데이터를 몇 번 반복 학습할지")
    parser.add_argument("--batch", type=int, default=8, help="한 번에 학습할 패치 수")
    parser.add_argument("--lr", type=float, default=5e-4, help="학습률")
    parser.add_argument("--crop", type=int, default=128, help="학습 패치 크기")
    parser.add_argument("--repeat", type=int, default=0, help="에폭마다 이미지 1장에서 뽑을 패치 수 (0이면 자동: 전체 1, --limit 사용 시 40)")
    parser.add_argument("--base", type=int, default=16, help="기본 채널 수 (클수록 큰 모델)")
    parser.add_argument("--eval-size", type=int, default=256, help="평가할 때 줄일 크기")
    parser.add_argument("--eval-every", type=int, default=1, help="몇 에폭마다 검증할지")
    parser.add_argument("--max-side", type=int, default=CACHE_SIDE, help="test/infer 복원 시 최대 변 길이")
    parser.add_argument("--limit", type=int, default=0, help="환경별 사용할 이미지 수 (0이면 전체)")
    parser.add_argument("--input", type=str, default="", help="infer: 복원할 사진 폴더 또는 파일")
    parser.add_argument("--weather", choices=WEATHERS, help="infer: 사진의 환경 종류")
    parser.add_argument("--identity", type=float, default=0.15, help="학습 때 깨끗한 원본을 입력으로 쓰는 비율")
    parser.add_argument("--gen-thr", type=float, default=0.5, help="신뢰도가 이 값보다 낮은 곳을 생성 영역으로 봄")
    parser.add_argument("--no-gen", action="store_true", help="생성 단계(표시용 D) 끄기")
    parser.add_argument("--data", choices=["synth", "gan", "both"], default="synth",
                        help="학습·평가 데이터: synth(공식 합성), gan(CycleGAN 생성), both(둘 다, train 만)")
    parser.add_argument("--prior-weight", type=float, default=0.2, help="deep: 고전 기법(선생님)을 따르는 정도")
    parser.add_argument("--conf-weight", type=float, default=0.5, help="deep: 신뢰도 학습 비중")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "train":
        train(args)
    elif args.mode == "test":
        test(args)
    else:
        infer(args)


if __name__ == "__main__":
    main()
