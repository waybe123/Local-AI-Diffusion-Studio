from engine import *

if __name__ == "__main__":
    assert t.cuda.is_available()
    p = cache / str(int(__import__("time").time() * 1000))
    p.mkdir()
    events = []

    def log(v):
        print(v, flush=True)
        events.append(v)

    run(
        dict(
            device="cuda",
            steps=3000,
            minutes=6,
            batch=64,
            width=16,
            inference=50,
            seed=42,
        ),
        p,
        log,
    )
    (p / "results.json").write_text(
        json.dumps(dict(events=events, status="Complete", id=p.name))
    )
