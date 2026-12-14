from engine import *
import tempfile


def test():
    for kind in ("Cosine", "Linear", "Scaled"):
        beta, a = schedule(100, kind)
        assert (a.diff() < 0).all() and t.allclose(a, (1 - beta).cumprod(0))
    assert forward(t.tensor(2.0), t.tensor(0.36), t.tensor(3.0)).allclose(t.tensor(3.6))
    with tempfile.TemporaryDirectory(dir=cache, prefix="test") as root:
        p = cache / str(int(clock() * 1e6))
        p.mkdir()
        try:
            run(dict(steps=2, width=8, batch=4, inference=5), p)
            assert json.loads((p / "info.json").read_text())["weight_delta"] > 0
            run(dict(resume=p.name, steps=0), Path(root))
            for m in ("DDIM", "DDPM"):
                assert (p / (m + ".png")).read_bytes() == (
                    Path(root) / (m + ".png")
                ).read_bytes()
            try:
                run(dict(steps=1), Path(root), stop=lambda: True)
            except InterruptedError:
                pass
            else:
                raise AssertionError()
        finally:
            shutil.rmtree(p)
    print("PASS")


if __name__ == "__main__":
    test()
