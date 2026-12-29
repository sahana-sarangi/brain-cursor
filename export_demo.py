import argparse
import json

import numpy as np

import decode_cursor as dc
import kalman as kf
import pairs
import signaldrift as sd

SECONDS = 60
DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"


def decode_velocity(decoder, counts):
    z = counts[:, decoder["keep"]] - decoder["c_mean"]
    n = len(decoder["s_mean"])
    return (kf.decode(z, decoder["model"], np.zeros(n)) + decoder["s_mean"])[:, 2:4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+", help="training session first, then later ones")
    names = [s.removesuffix(".mat") for s in ap.parse_args().sessions]

    days = [pairs.load(n) for n in names]
    shared = [e for e in days[0][0] if all(e in d[0] for d in days)]
    days = [(c[:, [e.index(s) for s in shared]], st) for e, c, st in days]
    dates = [pairs.date.fromisoformat(f"{n[5:9]}-{n[9:11]}-{n[11:13]}") for n in names]

    h = len(days[0][0]) // 2
    frozen = sd.train(days[0][0][:h], days[0][1][:h])
    n = int(SECONDS / dc.BIN)

    out = []
    for name, day, (counts, states) in zip(names, dates, days):
        h = len(counts) // 2
        updated = sd.update_averages(frozen, counts[:h])
        test, real = counts[h:], states[h:]
        entry = {
            "session": name,
            "date": day.isoformat(),
            "gap": (day - dates[0]).days,
            "real": real[:n, :2].round(1).tolist(),
            "spikes": ["".join(DIGITS[int(min(c, 35))] for c in row) for row in test[:n]],
        }
        for label, decoder in (("frozen", frozen), ("averages", updated)):
            entry[label] = {
                "score": round(float(sd.score(decoder, test, real).mean()), 3),
                "velocity": decode_velocity(decoder, test)[:n].round(1).tolist(),
            }
        out.append(entry)
        print(f"{name}  frozen {entry['frozen']['score']:.3f}  "
              f"averages {entry['averages']['score']:.3f}")

    with open("demo-data.js", "w") as f:
        f.write("window.DEMO = " + json.dumps({"bin": dc.BIN, "days": out},
                                              separators=(",", ":")) + ";\n")
    print("Saved demo-data.js")


if __name__ == "__main__":
    main()