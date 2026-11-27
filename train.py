"""독버섯/식용버섯 이미지 분류 — 학습 + ONNX 내보내기.

실험 4개를 비교한다 (원래 프로젝트 흐름 재현):
  1) cnn_noaug : 직접 만든 CNN, 증강 없음  -> 과적합 확인
  2) cnn_aug   : 같은 CNN + 데이터 증강 (뒤집기·크롭·색상)
  3) mobilenet : ImageNet 사전학습 MobileNetV3 전이학습 + 증강 (식용/독 직접 분류)
  4) mobilenet_species : 같은 모델로 28종을 분류한 뒤 종 확률을 식용/독으로 합산
  3·4 중 검증 정확도가 높은 쪽을 웹에 배포

사용법: python train.py <이미지폴더> <출력폴더(site)> <증강폴더/manifest.json>
(cnn_noaug 만 실제 사진, 나머지는 augment.py 로 만든 4,000장 구성으로 학습)
이미지폴더 구조: <폴더>/<학명_종명>/*.jpg
"""
import copy, json, random, sys
from pathlib import Path

import torch, torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T

# 종별 라벨 (zkdeng/mushroom_50_edible 의 edibility_class 기준: 0=식용, 2=독)
EDIBLE = {"Agaricus_arvensis", "Agaricus_augustus", "Albatrellus_ovinus", "Armillaria_mellea",
          "Boletus_edulis", "Boletus_pinophilus", "Bondarzewia_berkeleyi", "Bovista_plumbea",
          "Cantharellula_umbonata", "Cantharellus_cibarius", "Clitopilus_prunulus", "Coprinus_comatus",
          "Craterellus_tubaeformis", "Imleria_badia", "Xerocomus_subtomentosus"}
POISON = {"Amanita_muscaria", "Amanita_phalloides", "Amanita_porphyria", "Amanita_regalis",
          "Amanita_rubescens", "Amanita_virosa", "Coprinopsis_atramentaria", "Cortinarius_rubellus",
          "Cortinarius_semisanguineus", "Galerina_marginata", "Gyromitra_esculenta",
          "Hebeloma_crustuliniforme", "Rubroboletus_satanas"}
CLASSES = ["edible", "poisonous"]
SPECIES = sorted(EDIBLE | POISON)
SIZE, SEED = 224, 42
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
DEV = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def split(root):
    """종마다 70/15/15 로 나눠서 train/val/test 모두에 모든 종이 들어가게 한다."""
    rng = random.Random(SEED)
    out = {"train": [], "val": [], "test": []}
    for d in sorted(Path(root).iterdir()):
        if d.name not in EDIBLE | POISON:
            continue
        y = int(d.name in POISON)
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        rng.shuffle(files)
        n = len(files); a, b = int(n * .7), int(n * .85)
        for k, part in (("train", files[:a]), ("val", files[a:b]), ("test", files[b:])):
            out[k] += [(p, y, d.name) for p in part]
    return out


class DS(Dataset):
    def __init__(self, items, tf):
        # 1,400장 정도라 미리 256px 로 줄여 메모리에 올려둔다
        self.imgs = [Image.open(p).convert("RGB").resize((256, 256)) for p, _, _ in items]
        self.ys = [y for _, y, _ in items]
        self.sp = [SPECIES.index(n) for _, _, n in items]
        self.tf, self.species = tf, False  # species=True 면 종 번호를 라벨로 준다
    def __len__(self): return len(self.ys)
    def __getitem__(self, i): return self.tf(self.imgs[i]), (self.sp if self.species else self.ys)[i]


plain = T.Compose([T.Resize(SIZE), T.ToTensor(), T.Normalize(MEAN, STD)])
aug = T.Compose([T.RandomResizedCrop(SIZE, scale=(0.6, 1)), T.RandomHorizontalFlip(),
                 T.RandomVerticalFlip(), T.ColorJitter(.3, .3, .3), T.ToTensor(), T.Normalize(MEAN, STD)])


def simple_cnn():
    def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(blk(3, 32), blk(32, 64), blk(64, 128), blk(128, 256),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(.3), nn.Linear(256, 2))


def mobilenet(n_out=2):
    m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_out)
    return m


class SpeciesToEdibility(nn.Module):
    """종(28개) 분류기 위에 얹어서, 독버섯 종들의 확률을 더해 [log P(식용), log P(독)] 을 낸다."""
    def __init__(self, m):
        super().__init__(); self.m = m
        self.register_buffer("mask", torch.tensor([float(s in POISON) for s in SPECIES]))
    def both(self, x):
        p = self.m(x).softmax(1); pp = p @ self.mask
        return torch.stack([1 - pp, pp], 1).clamp_min(1e-7).log(), p
    def forward(self, x): return self.both(x)[0]


class Export(nn.Module):  # 웹용: 식용/독 + 종별 확률 두 출력
    def __init__(self, net): super().__init__(); self.net = net
    def forward(self, x): return self.net.both(x)


@torch.no_grad()
def evaluate(model, loader):
    model.eval(); preds, ys = [], []
    for x, y in loader:
        preds += model(x.to(DEV)).argmax(1).cpu().tolist(); ys += y.tolist()
    cm = [[sum(1 for p, t in zip(preds, ys) if t == i and p == j) for j in (0, 1)] for i in (0, 1)]
    return {"acc": sum(p == t for p, t in zip(preds, ys)) / len(ys),
            "poison_recall": cm[1][1] / max(1, sum(cm[1])),  # 독버섯을 독버섯으로 맞힌 비율 (가장 중요)
            "confusion": cm}  # 행=정답(식용,독), 열=예측


def run(name, model, data, train_tf, epochs, lr, species=False):
    """species=True: 종 라벨로 학습하고, 평가는 종 확률을 식용/독으로 합쳐서 한다."""
    torch.manual_seed(SEED)
    tr_ds = DS(data["train"], train_tf); tr_ds.species = species
    tr = DataLoader(tr_ds, batch_size=32, shuffle=True)
    tr_eval = copy.copy(tr_ds); tr_eval.species = False
    va = DataLoader(DS(data["val"], plain), batch_size=64)
    te = DataLoader(DS(data["test"], plain), batch_size=64)
    net = (SpeciesToEdibility(model) if species else model).to(DEV)  # 평가·내보내기용
    model = model.to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state, hist = -1, None, []
    for ep in range(epochs):
        model.train()
        for x, y in tr:
            opt.zero_grad(); loss = nn.functional.cross_entropy(model(x.to(DEV)), y.to(DEV)); loss.backward(); opt.step()
        sched.step()
        v = evaluate(net, va)
        t_acc = evaluate(net, DataLoader(tr_eval, batch_size=64))["acc"]  # 증강 포함 train 정확도
        hist.append({"epoch": ep + 1, "train_acc": round(t_acc, 4), "val_acc": round(v["acc"], 4)})
        print(f"[{name}] ep{ep+1:02d} train {t_acc:.3f}  val {v['acc']:.3f}  poison_recall {v['poison_recall']:.3f}", flush=True)
        if v["acc"] > best:
            best, best_state = v["acc"], {k: t.detach().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    res = evaluate(net, te) | {"history": hist, "best_val_acc": round(best, 4)}
    print(f"[{name}] TEST acc {res['acc']:.3f} poison_recall {res['poison_recall']:.3f} cm {res['confusion']}")
    return net, res


if __name__ == "__main__":
    root, out, manifest = sys.argv[1], Path(sys.argv[2]), sys.argv[3]; out.mkdir(exist_ok=True)
    data = split(root)
    extra = [(Path(p), y, n) for p, y, n in json.load(open(manifest))]  # augment.py 가 만든 증강 이미지
    data4k = data | {"train": data["train"] + extra}
    n_total = sum(len(v) for v in data4k.values())
    print({k: len(v) for k, v in data4k.items()}, "total", n_total, "device:", DEV)
    results = {}
    _, results["cnn_noaug"] = run("cnn_noaug", simple_cnn(), data, plain, 25, 1e-3)  # 실제 사진만
    _, results["cnn_aug"] = run("cnn_aug", simple_cnn(), data4k, aug, 25, 1e-3)
    bin_net, results["mobilenet"] = run("mobilenet", mobilenet(), data4k, aug, 15, 5e-4)
    sp_net, results["mobilenet_species"] = run("mobilenet_species", mobilenet(len(SPECIES)), data4k, aug, 15, 5e-4, species=True)

    # 배포 모델은 테스트가 아니라 검증 정확도로 고른다
    use_sp = results["mobilenet_species"]["best_val_acc"] >= results["mobilenet"]["best_val_acc"]
    deployed = "mobilenet_species" if use_sp else "mobilenet"
    net = (Export(sp_net) if use_sp else bin_net).eval().cpu()
    torch.onnx.export(net, torch.randn(1, 3, SIZE, SIZE), out / "model.onnx", input_names=["input"],
                      output_names=["logits", "species"] if use_sp else ["logits"], dynamo=False, opset_version=17)
    json.dump({"classes": CLASSES, "size": SIZE, "mean": MEAN, "std": STD,
               "deployed": deployed, "species_order": SPECIES,
               "n_images": {k: len(v) for k, v in data.items()}, "n_augmented": len(extra), "n_total": n_total,
               "species": {"edible": sorted(EDIBLE), "poisonous": sorted(POISON)},
               "results": results}, open(out / "metrics.json", "w"), indent=1, ensure_ascii=False)
    print("saved", out / "model.onnx")
