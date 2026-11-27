"""데이터 증강: 실제 사진 1,396장 + 반전·AutoEncoder 변형 2,604장 = 총 4,000장.

증강 이미지는 '학습' 분할 사진에서만 만든다 (검증·테스트 사진이 학습에 새지 않도록).
  - 좌우 반전          : 학습 사진 전부
  - AutoEncoder 변형   : 학습 사진을 AE로 인코딩 → 잠재공간에 노이즈 → 디코딩
  - 반전 + AE 변형     : 남은 수만큼 무작위로 채워 정확히 4,000장을 맞춘다

사용법: python augment.py <이미지폴더> <증강출력폴더> <site폴더>
출력: <증강출력폴더>/manifest.json ([경로, 식용0/독1, 종] 목록), <site>/aug_example.jpg
"""
import json, random, sys
from pathlib import Path

import torch, torch.nn as nn
from PIL import Image, ImageOps
from torchvision.transforms.functional import to_pil_image, to_tensor

import train

TOTAL, RES, NOISE = 4000, 256, 0.3


class AE(nn.Module):
    def __init__(self):
        super().__init__()
        def down(i, o): return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.LeakyReLU(.2))
        def up(i, o): return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU())
        self.enc = nn.Sequential(down(3, 32), down(32, 64), down(64, 128))  # 256 -> 32x32x128
        self.dec = nn.Sequential(up(128, 64), up(64, 32), nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())
    def forward(self, x): return self.dec(self.enc(x))


def train_ae(imgs, epochs=40):
    torch.manual_seed(train.SEED)
    ae, x = AE().to(train.DEV), torch.stack([to_tensor(i) for i in imgs])
    opt = torch.optim.Adam(ae.parameters(), 1e-3)
    for ep in range(epochs):
        perm, tot = torch.randperm(len(x)), 0.
        for i in range(0, len(x), 32):
            b = x[perm[i:i + 32]].to(train.DEV)
            loss = nn.functional.mse_loss(ae(b), b); opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        if (ep + 1) % 10 == 0: print(f"[AE] ep{ep+1} mse {tot / len(x):.4f}", flush=True)
    return ae.eval()


@torch.no_grad()
def ae_variant(ae, img):
    z = ae.enc(to_tensor(img)[None].to(train.DEV))
    z = z + NOISE * z.std() * torch.randn_like(z)  # 잠재공간을 살짝 흔들어 '비슷하지만 다른' 이미지
    return to_pil_image(ae.dec(z)[0].cpu())


if __name__ == "__main__":
    root, out, site = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    data = train.split(root)
    n_real = sum(len(v) for v in data.values())
    items = data["train"]
    imgs = [Image.open(p).convert("RGB").resize((RES, RES)) for p, _, _ in items]
    need = TOTAL - n_real
    assert need <= 3 * len(items), "증강 배수가 부족합니다"
    print(f"실제 {n_real}장, 학습 {len(items)}장으로 {need}장 생성", flush=True)

    ae = train_ae(imgs)
    rng = random.Random(train.SEED)
    jobs = [("flip", i) for i in range(len(items))] + [("ae", i) for i in range(len(items))]
    jobs += [("flip_ae", i) for i in rng.sample(range(len(items)), need - len(jobs))]
    manifest = []
    for kind, i in jobs:
        img = ImageOps.mirror(imgs[i]) if kind.startswith("flip") else imgs[i]
        if kind.endswith("ae"): img = ae_variant(ae, img)
        _, y, name = items[i]
        p = out / name / f"{kind}_{i}.jpg"; p.parent.mkdir(parents=True, exist_ok=True)
        img.save(p, quality=92); manifest.append([str(p), y, name])
    json.dump(manifest, open(out / "manifest.json", "w"))
    assert n_real + len(manifest) == TOTAL
    print(f"총 {n_real + len(manifest)}장 (실제 {n_real} + 증강 {len(manifest)})")

    # 웹사이트용 예시: 원본 · 반전 · AE 변형 (종 4개)
    strip = Image.new("RGB", (3 * 160, 4 * 160), "white")
    for r, i in enumerate(rng.sample(range(len(items)), 4)):
        for c, im in enumerate([imgs[i], ImageOps.mirror(imgs[i]), ae_variant(ae, imgs[i])]):
            strip.paste(im.resize((156, 156)), (c * 160 + 2, r * 160 + 2))
    strip.save(site / "aug_example.jpg", quality=85)
