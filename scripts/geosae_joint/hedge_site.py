"""Copy the photo website and add the hedged guess to every photo. Same photos, same order, same numbers in the address.

    JOB=<id> bash run.sh hedge_site hedge_site.py --temperature 2.4

Reads index.html, writes index_hedged.html beside it. Both hold street photos: never into the repo, never uploaded.
"""

import argparse
import json

import torch

from build_site import RUN, SEED, SITE  # after common, which it imports first
from common import Data
from hedge import GEOSCORE_KM, Evidence, hedged, held_points, kernel, kilometers_between

STRENGTHS = [1.0, 1.4, 2.0, 2.4, 4.0, 8.0]  # shown for every photo, as "more and less extreme hedges"

# (text in the page, what replaces it). Each must occur exactly once.
CHANGES = [
    ("--guess: #f47230;", "--guess: #f47230; --hedged: #6a4ce2;"),
    ('<title>GeoSAE maps and Bayes guesses</title>', '<title>GeoSAE maps, Bayes guesses and hedged guesses</title>'),
    ('<strong>GeoSAE maps and Bayes guesses</strong>', '<strong>GeoSAE maps, Bayes and hedged guesses</strong>'),
    # The mark: a diamond, with its name above it.
    ('if (options.truth) this.mark(context, this.toScreen(options.truth, shift), "true");', 'if (options.hedged) this.mark(context, this.toScreen(options.hedged, shift), "hedged");\n      if (options.truth) this.mark(context, this.toScreen(options.truth, shift), "true");'),
    ('if (kind === "guess") context.arc(x, y, size, 0, 7); else {', 'if (kind === "guess") context.arc(x, y, size, 0, 7); else if (kind === "hedged") { const s = size * 1.5; context.moveTo(x, y - s); context.lineTo(x + s, y); context.lineTo(x, y + s); context.lineTo(x - s, y); context.closePath(); } else {'),
    ('[kind === "guess" ? "--guess" : "--true", 2.6]', '["--" + kind, 2.6]'),
    ("// Each name goes on the side away from the other mark.", 'if (kind === "hedged") { context.textAlign = "center"; context.strokeText(kind, x, y - 20); context.fillText(kind, x, y - 20); return; }\n    // Each name goes on the side away from the other mark.'),
    ("""stroke-width="2.4"/></svg>' : kind === "true" ?""", """stroke-width="2.4"/></svg>' : kind === "hedged" ? '<svg width="16" height="16"><path d="M8 1.5L14.5 8L8 14.5L1.5 8Z" fill="none" stroke="var(--hedged)" stroke-width="2.4"/></svg>' : kind === "true" ?"""),
    # The list of photos.
    ('h("strong", null, km(p.km) + " off")), h("div.small.muted", null, p.where)', 'h("strong", null, km(p.km) + " off")), h("div.small", null, p.hedged === p.guess ? "hedged: same guess" : `hedged: ${km(p.hedgedKm)} off`), h("div.small.muted", null, p.where)'),
    ('["worst", "largest error first"]]', '["worst", "largest error first"], ["helped", "hedging helped most first"], ["hurt", "hedging hurt most first"]]'),
    ('if (f.sort !== "random") list.sort(', 'const gain = i => Math.exp(-D.photos[i].hedgedKm / 1492.7) - Math.exp(-D.photos[i].km / 1492.7);\n  if (f.sort === "helped" || f.sort === "hurt") list.sort((a, b) => (gain(b) - gain(a)) * (f.sort === "helped" ? 1 : -1));\n  else if (f.sort !== "random") list.sort('),
    # One photo.
    ('`${p.where}: ${km(p.km)} off`),', '`Photo ${index}, ${p.where}: ${km(p.km)} off, hedged ${km(p.hedgedKm)} off`),'),
    ("The model guessed ${D.places[p.guess][2]}.", "The model guessed ${D.places[p.guess][2]}. The hedged guess is ${D.places[p.hedged][2]}."),
    ("zoomMap({dots, guess, truth: p.at}, [", 'zoomMap({dots, guess, hedged: placeAt(p.hedged), truth: p.at}, [["Hedged", m => m.around(placeAt(p.hedged), 12)], '),
    ('h("span", null, symbol("guess"), "guess"), h("span", null, symbol("true"), "true location")', 'h("span", null, symbol("guess"), "original guess"), h("span", null, symbol("hedged"), "hedged guess"), h("span", null, symbol("true"), "true location")'),
    ('h("div", null, h("h2", null, "The most likely places"),', 'h("div", null, hedgeTable(p), h("h2", null, "The most likely places"),'),
    ("function photoPage(index) {", """function hedgeTable(p) {
  const row = (name, place, off, strong) => h("tr", null, h("td", null, strong ? h("strong", null, name) : name), h("td", null, D.places[place][2]), h("td", null, km(off)), h("td", null, count(5000 * Math.exp(-off / 1492.7))));
  return h("div", null, h("h2", null, "Original and hedged guess"),
    h("p.small", null, `The original guess is the most likely cell. The hedged guess first flattens the chances (each is raised to the power 1/T, because the model is overconfident), then takes the cell with the best expected GeoScore over all of them. T = ${D.hedge} was chosen on other people's photos.`),
    h("div.scroll", null, h("table", null, h("tr", null, ["", "Place", "Error", "GeoScore"].map(t => h("th", null, t))), row("Original guess", p.guess, p.km),
      p.strengths.map(([t, place, off]) => row(t === D.hedge ? `Hedged, T = ${t}` : `T = ${t}`, place, off, t === D.hedge)))),
    h("p.small.muted", null, "Higher T is a more extreme hedge."));
}
function photoPage(index) {"""),
]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temperature", type=float, required=True, choices=STRENGTHS)
    chosen, output = parser.parse_args().temperature, SITE.with_name("index_hedged.html")
    assert "scratch" in str(output.resolve())
    page = SITE.read_text()
    start = page.index('id="data">') + len('id="data">')
    site, length = json.JSONDecoder().raw_decode(page[start:])
    assert site["run"] == RUN

    data = Data(people_seed=SEED)
    evidence, places = Evidence(RUN, data), data.places
    row_of = {str(photo): row for row, photo in enumerate(data.held_metadata["id"])}
    rows = torch.tensor([row_of[photo["id"]] for photo in site["photos"]]).cuda()
    original = evidence.log_posterior(rows).argmax(1).tolist()
    assert original == [photo["guess"] for photo in site["photos"]]
    nearness, truth = kernel(kilometers_between(places.points, places.points), GEOSCORE_KM), held_points(data)[rows]
    for t in STRENGTHS:
        guess = hedged(evidence.log_posterior(rows, 1 / t).exp(), nearness)
        off = 6371 * (torch.nn.functional.normalize(places.points[guess].double(), dim=1) * truth).sum(1).clamp(-1, 1).arccos()
        for photo, g, d in zip(site["photos"], guess.tolist(), off.tolist()):
            photo.setdefault("strengths", []).append([t, g, float(f"{d:.4g}")])
            if t == chosen:
                photo["hedged"], photo["hedgedKm"] = g, float(f"{d:.4g}")
    site["hedge"] = chosen

    before, after = page[:start], page[start + length:]
    # The colors for dark mode are defined twice, with the same text.
    assert before.count("--guess: #e76624;") == 2
    before = before.replace("--guess: #e76624;", "--guess: #e76624; --hedged: #9887ef;")
    for old, new in CHANGES:
        assert (before + after).count(old) == 1, old
        before, after = before.replace(old, new), after.replace(old, new)
    output.write_text(before + json.dumps(site, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c") + after)
    print(f"saved {output}, {output.stat().st_size / 1e6:.1f} MB")

    # Photo 14 is the example that started this. By country, before and after flattening.
    print("\nphoto 14:", json.dumps({key: site["photos"][14][key] for key in ["where", "km", "hedgedKm", "strengths"]}))
    country = [place[2].split(", ")[-1] for place in site["places"]]
    for t in STRENGTHS:
        probability, by_country = evidence.log_posterior(rows[14:15], 1 / t).exp()[0], {}
        for name, p in zip(country, probability.tolist()):
            by_country[name] = by_country.get(name, 0) + p
        guess = site["photos"][14]["strengths"][STRENGTHS.index(t)]
        print(f"T={t}: guess {site['places'][guess[1]][2]}, {guess[2]:.0f} km off;", ", ".join(f"{name} {p:.1%}" for name, p in sorted(by_country.items(), key=lambda item: -item[1])[:6]))


if __name__ == "__main__":
    main()
