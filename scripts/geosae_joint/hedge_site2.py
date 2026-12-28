"""A third version of the photo website: also shows a guess that may land anywhere, and sorts photos by how little the model knows.

    JOB=<id> CPUS=4 bash run.sh hedge_site2 hedge_site2.py

Reads index_hedged.html, writes index_hedged2.html beside it. Same photos and numbers. Street photos: keep it on scratch.
"""

import json

import numpy as np
import torch

from build_site import RUN, SEED, SITE, load_countries  # after common, which it imports first
from common import Data
from hedge import held_points, photo_groups
from hedge_anywhere import EvidenceWithGates, Rules, Searcher, error_km, information
from hedge_anywhere_test import MEDIAN, PLANNED, in_sea

CHANGES = [
    ("--hedged: #6a4ce2;", "--hedged: #6a4ce2; --average: #d1477f;"),
    ("GeoSAE maps, Bayes and hedged guesses", "GeoSAE maps, hedged and averaged guesses"),
    ('if (options.truth) this.mark(context, this.toScreen(options.truth, shift), "true");', 'if (options.average) this.mark(context, this.toScreen(options.average, shift), "average");\n      if (options.truth) this.mark(context, this.toScreen(options.truth, shift), "true");'),
    ('else if (kind === "hedged") {', 'else if (kind === "average") context.rect(x - size, y - size, 2 * size, 2 * size); else if (kind === "hedged") {'),
    ('if (kind === "hedged") { context.textAlign', 'if (kind === "average") { context.textAlign = "center"; context.strokeText(kind, x, y + 27); context.fillText(kind, x, y + 27); return; }\n    if (kind === "hedged") { context.textAlign'),
    ("""kind === "hedged" ? '<svg""", """kind === "average" ? '<svg width="16" height="16"><rect x="2.5" y="2.5" width="11" height="11" fill="none" stroke="var(--average)" stroke-width="2.4"/></svg>' : kind === "hedged" ? '<svg"""),
    # The list: a filter, two more orders, and the third error on every card.
    ('const photoFilter = {group: "new",', 'const photoFilter = {info: "all", group: "new",'),
    ('(f.group === "all" || p.new === (f.group === "new"))', '(f.info === "all" || p.known <= Number(f.info)) && (f.group === "all" || p.new === (f.group === "new"))'),
    ('if (f.sort === "helped" || f.sort === "hurt")', 'if (f.sort === "informed") list.sort((a, b) => D.photos[a].known - D.photos[b].known);\n  else if (f.sort === "averaged") list.sort((a, b) => (D.photos[a].averageKm - D.photos[a].hedgedKm) - (D.photos[b].averageKm - D.photos[b].hedgedKm));\n  else if (f.sort === "helped" || f.sort === "hurt")'),
    ('["hurt", "hedging hurt most first"]]', '["hurt", "hedging hurt most first"], ["informed", "least information first"], ["averaged", "averaging saved most km first"]]'),
    ('picker("Error", RANGES,', 'picker("Information", [["all", "any"], ["10", "least informed 10%"], ["25", "least informed 25%"]], photoFilter.info, set("info")), picker("Error", RANGES,'),
    ("`hedged: ${km(p.hedgedKm)} off`),", '`hedged: ${km(p.hedgedKm)} off`), h("div.small", null, `averaged: ${km(p.averageKm)} off${p.averageSea ? ", in the sea" : ""}`),'),
    # One photo.
    ("off, hedged ${km(p.hedgedKm)} off`", "off, hedged ${km(p.hedgedKm)} off, averaged ${km(p.averageKm)} off`"),
    ("hedged: placeAt(p.hedged), truth: p.at}, [", 'hedged: placeAt(p.hedged), average: p.averageAt, truth: p.at}, [["Averaged", m => m.around(p.averageAt, 25)], '),
    ('symbol("hedged"), "hedged guess"),', 'symbol("hedged"), "hedged guess"), h("span", null, symbol("average"), "averaged guess"),'),
    ('h("p.small.muted", null, "Higher T is a more extreme hedge."));', """h("p.small.muted", null, "Higher T is a more extreme hedge."),
    h("h2", null, "Averages, which may land anywhere"),
    h("p.small", null, `The model expects a GeoScore of ${count(p.claimed)} here. That is less than for ${(100 - p.known).toFixed(100 - p.known > 99 ? 1 : 0)}% of new people's photos. Averages save distance on photos with little information, but they lose GeoScore, which only rewards being close.`),
    h("div.scroll", null, h("table", null, h("tr", null, ["", "Where", "Error", "GeoScore"].map(t => h("th", null, t))),
      p.averages.map(([name, at, off, sea]) => h("tr", null, h("td", null, name), h("td", null, `${Math.abs(at[1]).toFixed(1)}°${at[1] < 0 ? "S" : "N"}, ${Math.abs(at[0]).toFixed(1)}°${at[0] < 0 ? "W" : "E"}${sea ? ", in the sea" : ""}`), h("td", null, km(off)), h("td", null, count(5000 * Math.exp(-off / 1492.7))))))));"""),
]
SHOWN = {"Averaged guess: least total distance": MEDIAN, "Least distance^1.5": PLANNED["power 1.5 anywhere"], "Plain weighted mean of everything": PLANNED["plain mean, T=2"], "Center of the best 2,500 km circle": PLANNED["within 2,500 km anywhere"]}


@torch.no_grad()
def main():
    source, output = SITE.with_name("index_hedged.html"), SITE.with_name("index_hedged2.html")
    page = source.read_text()
    start = page.index('id="data">') + len('id="data">')
    site, length = json.JSONDecoder().raw_decode(page[start:])
    data = Data(people_seed=SEED)
    evidence, searcher = EvidenceWithGates(RUN, data), Searcher(data.places)
    row_of = {str(photo): row for row, photo in enumerate(data.held_metadata["id"])}
    rows = torch.tensor([row_of[photo["id"]] for photo in site["photos"]]).cuda()
    everyone = torch.from_numpy((photo_groups(data, SEED) == "new").nonzero()[0]).cuda()
    claimed, usual = (information(evidence, r, searcher)["expected GeoScore"] for r in [rows, everyone])
    rules, truth, (shapes, _) = Rules(evidence, rows, data.places, searcher), held_points(data)[rows], load_countries()
    for photo, value in zip(site["photos"], claimed):
        photo["claimed"], photo["known"], photo["averages"] = round(float(value)), round(100 * float((usual < value).mean()), 1), []
    for name, rule in SHOWN.items():
        points = rules(rule)
        at = np.degrees(np.stack([np.arctan2(points[:, 1].cpu(), points[:, 0].cpu()), np.arcsin(points[:, 2].cpu().clamp(-1, 1))], 1)).round(3).tolist()
        for photo, where, off, sea in zip(site["photos"], at, error_km(points, truth), in_sea(points, shapes)):
            photo["averages"].append([name, where, float(f"{off:.4g}"), bool(sea)])
    for photo in site["photos"]:
        _, photo["averageAt"], photo["averageKm"], photo["averageSea"] = photo["averages"][0]

    before, after = page[:start], page[start + length:]
    assert before.count("--hedged: #9887ef;") == 2
    before = before.replace("--hedged: #9887ef;", "--hedged: #9887ef; --average: #e24d8b;")
    for old, new in CHANGES:
        assert (before + after).count(old) == 1, ((before + after).count(old), old)
        before, after = before.replace(old, new), after.replace(old, new)
    output.write_text(before + json.dumps(site, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c") + after)
    print(f"saved {output}, {output.stat().st_size / 1e6:.1f} MB; photos in the least informed 10%, 25%:", [sum(p["known"] <= limit for p in site["photos"]) for limit in [10, 25]])
    for i in sorted(range(300), key=lambda i: site["photos"][i]["known"])[:40]:
        p = site["photos"][i]
        print(f"#photo/{i} new={p['new']} known {p['known']} {p['where']}: argmax {p['km']:.0f}, T=2.4 {p['hedgedKm']:.0f}, T=2 {p['strengths'][2][2]:.0f} km ({site['places'][p['strengths'][2][1]][2]}), averaged {p['averageKm']:.0f} km at {p['averageAt']} sea={p['averageSea']}, plain mean {p['averages'][2][2]:.0f} sea={p['averages'][2][3]}")


if __name__ == "__main__":
    main()
