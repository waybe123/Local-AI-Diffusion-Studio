from data import *
import torch as t, torch.nn as nn, torch.nn.functional as F, json, csv, math
from safetensors.torch import save_file, load_file

t.set_num_threads(3)


class Block(nn.Module):
    def __init__(self, a, b, d, drop):
        super().__init__()
        self.skip = nn.Conv2d(a, b, 1) if a != b else nn.Identity()
        self.first = nn.Conv2d(a, b, 3, padding=1)
        self.emb = nn.Linear(d, b)
        self.last = nn.Sequential(
            nn.GroupNorm(4, b),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Conv2d(b, b, 3, padding=1),
        )

    def forward(self, x, e):
        return self.skip(x) + self.last(self.first(x) + self.emb(e)[:, :, None, None])


class UNet(nn.Module):
    def __init__(self, c, b, n, d=64, drop=0.05):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(32, d), nn.SiLU(), nn.Linear(d, d))
        self.label = nn.Embedding(n, d) if n else None
        self.register_buffer("freq", t.exp(t.linspace(0, -7, 16)))
        self.a = Block(c, b, d, drop)
        self.b = Block(b, b * 2, d, drop)
        self.mid = Block(b * 2, b * 2, d, drop)
        self.up = Block(b * 4, b, d, drop)
        self.end = Block(b * 2, b, d, drop)
        self.out = nn.Conv2d(b, c, 3, padding=1)

    def forward(self, x, k, y):
        z = k[:, None] * self.freq
        e = self.time(t.cat([z.sin(), z.cos()], 1))
        if self.label is not None:
            e = e + self.label(y)
        a = self.a(x, e)
        b = self.b(F.avg_pool2d(a, 2), e)
        m = self.mid(F.avg_pool2d(b, 2), e)
        u = self.up(t.cat([F.interpolate(m, scale_factor=2), b], 1), e)
        return self.out(self.end(t.cat([F.interpolate(u, scale_factor=2), a], 1), e))


def schedule(N, kind, lo=0.0001, hi=0.02):
    if not 10 <= N <= 1000 or not 0 < lo < hi < 1:
        raise ValueError("Invalid schedule")
    if kind == "Cosine":
        a = t.cos((t.linspace(0, 1, N + 1) + 0.008) / 1.008 * math.pi / 2) ** 2
        beta = (1 - a[1:] / a[:-1]).clamp(1e-7, 0.999)
    elif kind == "Linear":
        beta = t.linspace(lo, hi, N)
    else:
        beta = t.linspace(lo**0.5, hi**0.5, N) ** 2
    return beta, (1 - beta).cumprod(0)


def forward(x, a, eps):
    return a.sqrt() * x + (1 - a).sqrt() * eps


def grid(x, path):
    x = x.detach().float().cpu().clamp(-1, 1)
    a = ((x.permute(2, 0, 3, 1).flatten(1, 2) + 1) * 127.5).byte().numpy()
    Image.fromarray(a.squeeze(-1) if a.shape[-1] == 1 else a).save(path)


@t.no_grad()
def sample(net, A, shape, y, steps, seed, method, p, stop):
    net.eval()
    rng = t.Generator(device=A.device).manual_seed(seed)
    noise = lambda: t.randn(shape, device=A.device, generator=rng)
    x = noise()
    frames = [x[:1].cpu()]
    pred = []
    ks = np.linspace(len(A) - 1, 0, steps).round().astype(int).tolist()
    for i, j in zip(ks, ks[1:] + [-1]):
        if stop():
            raise InterruptedError()
        a = A[i]
        b = A[j] if j >= 0 else A.new_tensor(1.0)
        e = net(x, t.full((len(y),), i, device=A.device), y)
        clean = ((x - (1 - a).sqrt() * e) / a.sqrt()).clamp(-1, 1)
        var = (1 - b) / (1 - a) * (1 - a / b) if method == "DDPM" else 0
        x = (
            b.sqrt() * clean
            + (1 - b - var).clamp_min(0).sqrt() * e
            + var**0.5 * noise()
        )
        frames.append(x[:1].cpu())
        pred.append(e[:1].cpu())
    grid(x, p.with_suffix(".png"))
    for arr, key in [(frames, "path"), (pred, "noise")]:
        grid(
            t.cat([arr[i] for i in np.linspace(0, len(arr) - 1, 9).astype(int)]),
            p.parent / (p.name + key + ".png"),
        )
    return x.cpu()


def run(cfg, p, emit=print, stop=lambda: False):
    get = cfg.get
    seed = int(get("seed", 42))
    t.manual_seed(seed)
    device = get("device", "cpu")
    gpu = device == "cuda"
    if gpu:
        t.cuda.reset_peak_memory_stats()
    old = get("resume", "")
    if old:
        if not old.isdigit():
            raise ValueError("Use a run number")
        prev = cache / old
        cfg = {
            **json.loads((prev / "config.json").read_text()),
            **{
                k: v
                for k, v in cfg.items()
                if k
                in [
                    "resume",
                    "steps",
                    "device",
                    "label",
                    "inference",
                    "count",
                    "seed",
                    "method",
                ]
            },
        }
        get = cfg.get
    size = int(get("size", 28))
    b = int(get("width", 16))
    batch = int(get("batch", 32))
    N = int(get("N", 100))
    steps = int(get("steps", 100))
    acc = int(get("acc", 1))
    limit = float(get("minutes", 10)) * 60
    if (
        size not in (28, 32, 64)
        or b not in (8, 16, 32)
        or not 1 <= batch <= 128
        or batch * b * size**2 > 4500000
        or not 0 <= steps <= 50000
        or not 1 <= acc <= 16
        or not 1 <= limit <= 7200
    ):
        raise ValueError("Resource limit")
    beta, A = schedule(
        N,
        get("schedule", "Cosine"),
        float(get("low", 0.0001)),
        float(get("high", 0.02)),
    )
    np.savetxt(
        p / "schedule.csv",
        t.stack([beta, 1 - beta, A, A / (1 - A), (1 - A).sqrt()], 1).numpy(),
        delimiter=",",
        header="beta,alpha,cumulative,SNR,noise",
    )
    A = A.to(device)
    mode = get("mode", "L")
    c = 3 if mode == "RGB" else 1
    bad = 0
    if get("folder"):
        x, y, names, bad = custom(get("folder"), size, mode)
        digest = hashlib.sha256(
            x.tobytes() + y.tobytes() + str(names).encode()
        ).hexdigest()
    else:
        x, y, _, _ = digits()
        names = list(map(str, range(10)))
        digest = sha
    if old and digest != json.loads((prev / "info.json").read_text())["hash"]:
        raise ValueError("Dataset changed")
    ids = np.random.default_rng(0).permutation(len(x))
    cut = len(x) // 10

    def data(idx):
        v = t.from_numpy(x[idx]).float().to(device)
        v = v[:, None] if v.ndim == 3 else v.permute(0, 3, 1, 2)
        return F.interpolate(v, size=size).expand(
            -1, c, -1, -1
        ) / 127.5 - 1, t.as_tensor(y[idx], device=device, dtype=t.long)

    net = UNet(
        c,
        b,
        len(names) if get("conditional", "Yes") == "Yes" else 0,
        drop=float(get("drop", 0.05)),
    ).to(device)
    opt = {"AdamW": t.optim.AdamW, "Adam": t.optim.Adam}[get("optimizer", "AdamW")](
        net.parameters(), lr=float(get("lr", 0.001))
    )
    first = 0
    if old:
        net.load_state_dict(load_file(prev / "model.safetensors"))
        first = json.loads((prev / "info.json").read_text())["step"]
        state = load_file(prev / "optimizer.safetensors")
        for j, param in enumerate(net.parameters()):
            for key in ("step", "exp_avg", "exp_avg_sq"):
                if f"{j}.{key}" in state:
                    opt.state[param][key] = state[f"{j}.{key}"].to(
                        "cpu" if key == "step" else device
                    )
    elif not steps:
        raise ValueError("Generate requires a saved run")
    info = dict(
        hash=digest,
        classes=names,
        invalid=bad,
        images=len(x),
        parameters=sum(q.numel() for q in net.parameters()),
        hardware=hardware(),
        torch=t.__version__,
        step=first,
    )
    (p / "config.json").write_text(json.dumps(cfg))

    def save():
        save_file(net.state_dict(), p / "model.safetensors")
        save_file(
            {
                f"{j}.{k}": v
                for j, q in enumerate(net.parameters())
                for k, v in opt.state[q].items()
            },
            p / "optimizer.safetensors",
        )
        (p / "info.json").write_text(json.dumps(info))

    orig, _ = data(ids[:10])
    grid(orig, p / "data.png")
    eps = t.randn_like(orig[:1])
    grid(t.cat([orig[:1]] + [forward(orig[:1], a, eps) for a in A]), p / "forward.png")
    count = int(get("count", 10))
    label = int(get("label", -1))
    infer = int(get("inference", 25))
    if not 2 <= infer <= N or not 1 <= count <= 32 or not -1 <= label < len(names):
        raise ValueError("Check inference steps, count or class index")
    labels = (
        t.arange(count, device=device) % len(names)
        if label == -1
        else t.full((count,), label, device=device)
    )

    def generate(key, method="DDIM"):
        start = clock()
        out = sample(
            net, A, (count, c, size, size), labels, infer, seed, method, p / key, stop
        )
        elapsed = clock() - start
        return dict(
            seconds=elapsed,
            images_s=count / elapsed,
            pixel_std=out.std(0, unbiased=False).mean().item(),
            peak_MB=t.cuda.max_memory_allocated() / 1e6 if gpu else None,
        )

    if steps:
        generate("before")
    rng = np.random.default_rng(seed)
    start = clock()
    amp = gpu and get("precision") == "FP16"
    scaler = t.amp.GradScaler("cuda", enabled=amp)

    def loss(idx):
        v, l = data(idx)
        k = t.randint(N, (len(v),), device=device)
        e = t.randn_like(v)
        with t.autocast(device_type=device, enabled=amp):
            return F.mse_loss(net(forward(v, A[k, None, None, None], e), k, l), e), k

    epochs = int(get("epochs", 0))
    if epochs > 0:
        steps = min(steps, math.ceil(epochs * (len(x) - cut) / (batch * acc)))
    initial = net.out.weight.detach().clone()
    with open(p / "history.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["step", "loss", "validation", "seconds", "images_s", "epoch", "timestep"]
        )
        for i in range(1, steps + 1):
            if stop() or clock() - start > limit:
                break
            net.train()
            opt.zero_grad()
            total = 0
            for _ in range(acc):
                L, k = loss(rng.choice(ids[cut:], batch))
                scaler.scale(L / acc).backward()
                total += L.detach() / acc
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            scaler.step(opt)
            scaler.update()
            info["step"] = first + i
            if i == 1 or i % 20 == 0 or i == steps:
                net.eval()
                with t.no_grad():
                    val = loss(ids[: min(batch, cut)])[0].item()
                sec = clock() - start
                row = [
                    first + i,
                    total.item(),
                    val,
                    sec,
                    i * batch * acc / sec,
                    i * batch * acc / (len(x) - cut),
                    k[0].item(),
                ]
                w.writerow(row)
                f.flush()
                emit(
                    dict(
                        step=first + i,
                        loss=row[1],
                        validation=val,
                        seconds=sec,
                        images_s=row[4],
                        epoch=row[5],
                        timestep=row[6],
                    )
                )
            if i % max(1, int(get("checkpoint", 500))) == 0:
                save()
            if i % max(10, int(get("preview", 500))) == 0:
                generate("preview" + str(i))
                emit(dict(preview=i))
    info["weight_delta"] = float((net.out.weight.detach() - initial).abs().max())
    save()
    if stop():
        raise InterruptedError()
    for method in ["DDPM", "DDIM"]:
        if get("method", "Both") in ("Both", method):
            info[method] = generate(method, method)
    save()
    emit(info)
