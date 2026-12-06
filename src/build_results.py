"""Collect generation checks and detector outputs into the deliverable tables.

Inputs : results/video_check.csv, results/raw/{altfreezing,genconvit}/*.json, data/*.csv
Outputs: results/results.csv            - results_template.csv filled in (one row per video)
         results/summary_by_pair.csv    - 4 rows: generator x detector (coverage, detection rate)
         results/agreement.csv          - per generator: agreement between the detectors
         results/extra_*.csv            - per actor / per portrait source / per branch / thresholds
         results/summary.md             - all of the above as markdown tables

    .venvs/tpsmm/bin/python src/build_results.py
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from common import ROOT, load_config, p

GEN_NAMES = {"G1": "TPSMM", "G2": "SadTalker"}
DETS = ("AltFreezing", "GenConViT")
RAW = {"AltFreezing": "altfreezing", "GenConViT": "genconvit"}


def read_csv(path: Path, delimiter=",") -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def write_csv(path: Path, rows: list[dict], delimiter=",", bom=False) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", encoding="utf-8-sig" if bom else "utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, delimiter=delimiter)
        w.writeheader()
        w.writerows(rows)


def fmt(x, nd=4):
    return "" if x is None else f"{x:.{nd}f}"


def frac(num: int, den: int) -> str:
    return f"{num}/{den} = {num / den:.1%}" if den else f"{num}/0 = не определена"


def md_table(rows: list[dict]) -> str:
    keys = list(rows[0].keys())
    out = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    out += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    return "\n".join(out)


def short_status(s: str | None) -> str:
    if s is None:
        return "нет результата"
    if s == "ok":
        return "ok"
    s = s.removeprefix("error: ")
    if s.startswith("face not found"):
        return "ошибка: лицо не найдено"
    return "ошибка: " + s.split("\n")[0][:120]


def main():
    cfg = load_config()
    res_dir = p(cfg["output"]["results_dir"])
    template = read_csv(ROOT / "data" / "results_template.csv", delimiter=";")
    actors = {r["Фото"].removesuffix(".png"): r for r in read_csv(ROOT / "data" / "portraits.csv", delimiter=";")}
    checks = {r["video"]: r for r in read_csv(res_dir / "video_check.csv")} if (res_dir / "video_check.csv").exists() else {}
    det = {d: {} for d in DETS}
    for d in DETS:
        for f in (res_dir / "raw" / RAW[d]).glob("G*.json"):
            det[d][f.stem + ".mp4"] = json.loads(f.read_text())
    t0, t1 = cfg["data"]["interval"]
    ref = {"G1": f"reference.mp4 [{t0:g}–{t1:g} с]", "G2": f"reference.wav [{t0:g}–{t1:g} с]"}

    # ---------- 1. per-video table in the template format ----------
    rows, per_video = [], []
    for r in template:
        v, g, ph = r["Видео"], r["Генератор"], r["Фото"]
        chk = checks.get(v)
        gen_ok = chk is not None and chk.get("status") == "ok"
        row = dict(r)
        row["Генератор"] = f"{g} ({GEN_NAMES[g]})"
        row["Референс"] = ref[g]
        row["Длительность_с"] = chk.get("duration_s", "") if chk else ""
        row["Статус_генерации"] = "ok" if gen_ok else ("ошибка: файл не создан" if chk is None else short_status(chk["status"]))
        notes = []
        rec = {"video": v, "generator": g, "photo": ph, "actor": actors[ph]["Актёр"],
               "source": actors[ph]["Коллекция"], "gen_ok": gen_ok}
        for d in DETS:
            j = det[d].get(v) if gen_ok else None
            ok = j is not None and j.get("status") == "ok"
            row[f"{d}_оценка"] = fmt(j["score"]) if ok else ""
            row[f"{d}_решение"] = j["label"] if ok else ""
            row[f"{d}_статус"] = ("не запускался: нет видео" if not gen_ok else short_status(j.get("status") if j else None))
            rec[d] = j["label"] if ok else None
            rec[f"{d}_score"] = j["score"] if ok else None
            if ok and d == "AltFreezing":
                rec["AF_label_0.5"] = j["label_at_0.5"]
                notes.append(f"AF: {j['n_clips']} клипов, P(fake) клипов {min(j['clip_scores']):.2f}–{max(j['clip_scores']):.2f}")
            if ok and d == "GenConViT":
                rec["ed_label"], rec["vae_label"] = j.get("ed_label"), j.get("vae_label")
                notes.append(f"GCV: лиц {j['n_faces']}/{j['n_frames_sampled']}, ED={j.get('ed_label')}, VAE={j.get('vae_label')}")
        row["Примечание"] = "; ".join(notes)
        rows.append(row)
        per_video.append(rec)
    write_csv(res_dir / "results.csv", rows, delimiter=";", bom=True)

    # ---------- 2. four rows: generator x detector ----------
    pairs = []
    for g in ("G1", "G2"):
        vids = [x for x in per_video if x["generator"] == g]
        gen_fail = sum(not x["gen_ok"] for x in vids)
        for d in DETS:
            decided = [x for x in vids if x[d] is not None]
            n_fake = sum(x[d] == "fake" for x in decided)
            det_fail = sum(x["gen_ok"] and x[d] is None for x in vids)
            pairs.append({
                "Генератор": f"{g} {GEN_NAMES[g]}", "Детектор": d, "Запланировано": len(vids),
                "Сбои генерации": gen_fail, "Сбои детекции": det_fail, "Решений": len(decided),
                "Охват обработки": frac(len(decided), len(vids)),
                "fake": n_fake, "real": len(decided) - n_fake,
                "Доля обнаруженных дипфейков": frac(n_fake, len(decided)),
            })
    write_csv(res_dir / "summary_by_pair.csv", pairs)

    # ---------- 3. agreement between detectors ----------
    agree_rows = []
    for g in ("G1", "G2"):
        both = [x for x in per_video if x["generator"] == g and x["AltFreezing"] and x["GenConViT"]]
        ff = sum(x["AltFreezing"] == "fake" and x["GenConViT"] == "fake" for x in both)
        rr = sum(x["AltFreezing"] == "real" and x["GenConViT"] == "real" for x in both)
        only_af = [x["video"] for x in both if x["AltFreezing"] == "fake" and x["GenConViT"] == "real"]
        only_gcv = [x["video"] for x in both if x["AltFreezing"] == "real" and x["GenConViT"] == "fake"]
        agree_rows.append({
            "Генератор": f"{g} {GEN_NAMES[g]}", "Обработано обоими": len(both),
            "Совпали": f"{ff + rr} (оба fake: {ff}, оба real: {rr})",
            "Только AltFreezing": len(only_af), "Только GenConViT": len(only_gcv),
            "Согласие": frac(ff + rr, len(both)),
            "Файлы: только AltFreezing": " ".join(only_af), "Файлы: только GenConViT": " ".join(only_gcv),
        })
    write_csv(res_dir / "agreement.csv", agree_rows)

    # ---------- 4. extra breakdowns ----------
    by_actor = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    by_source = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for x in per_video:
        for d in DETS:
            if x[d] is None:
                continue
            key = f"{x['generator']} {GEN_NAMES[x['generator']]} / {d}"
            src = "AVAPrintDB (P001–P011)" if x["source"].startswith("AVAPrintDB") else "RAVDESS (P012–P050)"
            for table, k in ((by_actor, x["actor"]), (by_source, src)):
                table[k][key][0] += x[d] == "fake"
                table[k][key][1] += 1
    cols = [f"{g} {GEN_NAMES[g]} / {d}" for g in ("G1", "G2") for d in DETS]
    actor_rows = [{"Актёр": a, **{c: frac(*by_actor[a][c]) if c in by_actor[a] else "" for c in cols}}
                  for a in sorted(by_actor)]
    source_rows = [{"Источник портрета": s, **{c: frac(*by_source[s][c]) for c in cols}} for s in sorted(by_source)]
    write_csv(res_dir / "extra_by_actor.csv", actor_rows)
    write_csv(res_dir / "extra_by_source.csv", source_rows)

    alt_rows = []
    for g in ("G1", "G2"):
        vids = [x for x in per_video if x["generator"] == g]
        af = [x for x in vids if x["AltFreezing"]]
        gc = [x for x in vids if x["GenConViT"]]
        alt_rows += [
            {"Генератор": f"{g} {GEN_NAMES[g]}", "Вариант правила": "AltFreezing, порог 0.04 (штатный, demo.py)",
             "Доля fake": frac(sum(x["AltFreezing"] == "fake" for x in af), len(af))},
            {"Генератор": f"{g} {GEN_NAMES[g]}", "Вариант правила": "AltFreezing, порог 0.5",
             "Доля fake": frac(sum(x.get("AF_label_0.5") == "fake" for x in af), len(af))},
            {"Генератор": f"{g} {GEN_NAMES[g]}", "Вариант правила": "GenConViT, ED+VAE (штатный)",
             "Доля fake": frac(sum(x["GenConViT"] == "fake" for x in gc), len(gc))},
            {"Генератор": f"{g} {GEN_NAMES[g]}", "Вариант правила": "GenConViT, только ветвь ED",
             "Доля fake": frac(sum(x.get("ed_label") == "fake" for x in gc), len(gc))},
            {"Генератор": f"{g} {GEN_NAMES[g]}", "Вариант правила": "GenConViT, только ветвь VAE",
             "Доля fake": frac(sum(x.get("vae_label") == "fake" for x in gc), len(gc))},
        ]
    write_csv(res_dir / "extra_rules.csv", alt_rows)
    write_csv(res_dir / "per_video_long.csv", per_video)

    md = ["# Сводка результатов", "",
          "G1 = TPSMM (движение из reference.mp4), G2 = SadTalker (речь из reference.wav).", "",
          "## Генератор × детектор", "", md_table(pairs), "",
          "## Согласованность детекторов", "", md_table(agree_rows), "",
          "## Варианты правила принятия решения", "", md_table(alt_rows), "",
          "## По источнику портрета", "", md_table(source_rows), "",
          "## По актёрам", "", md_table(actor_rows), ""]
    (res_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
