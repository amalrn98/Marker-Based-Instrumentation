"""Stage 2E Neuronpedia live baseline audit for GPT-2 Small (124M) Pathway 3 markers.

Queries Neuronpedia's public read-only API for gpt2-small res-jb SAE features firing on
our Pathway 3 anchor words, English synonym pairs, and reserved synthetic token markers.
No API key or checkpoint upload is required.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

OUT_JSON = Path("outputs/summaries/stage2e_neuronpedia_gpt2.json")
SEARCH_URL = "https://www.neuronpedia.org/api/search-all"
FEATURE_URL = "https://www.neuronpedia.org/api/feature/gpt2-small/{layer}/{idx}"


def _post_json(url: str, payload: dict[str, Any], timeout: float = 15.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "User-Agent": "spm-research/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return dict(json.loads(resp.read().decode("utf-8")))


def _get_json(url: str, timeout: float = 15.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "spm-research/1.0"}, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return dict(json.loads(resp.read().decode("utf-8")))


def _extract_top_for_token(
    search_resp: dict[str, Any], target_substr: str, layer_filter: str | None = None
) -> list[dict[str, Any]]:
    tokens: list[str] = [str(t) for t in search_resp.get("tokens", [])]
    tgt_idxs = [i for i, t in enumerate(tokens) if target_substr.strip() in t.strip()]
    hits: list[dict[str, Any]] = []
    for row in search_resp.get("result", []):
        layer = str(row.get("layer", ""))
        if layer_filter is not None and layer != layer_filter:
            continue
        vals = row.get("values", [])
        if not tgt_idxs or not vals:
            continue
        tok_val = max(float(vals[i]) for i in tgt_idxs if i < len(vals))
        if tok_val <= 0.0:
            continue
        # Count how many non-target tokens also fire > 10% of peak (rough polysemanticity proxy).
        peak = max(float(v) for v in vals)
        n_other_active = sum(
            1
            for i, v in enumerate(vals)
            if i not in tgt_idxs and i > 0 and float(v) >= 0.10 * max(peak, 1e-6)
        )
        neuron = row.get("neuron", {})
        exps = neuron.get("explanations", []) if isinstance(neuron, dict) else []
        desc = str(exps[0].get("description", "")) if exps else ""
        hits.append(
            {
                "layer": layer,
                "index": int(row.get("index", -1)),
                "token_activation": tok_val,
                "max_activation": peak,
                "max_token": tokens[int(row.get("maxValueIndex", 0))]
                if int(row.get("maxValueIndex", 0)) < len(tokens)
                else "",
                "other_tokens_ge10pct": n_other_active,
                "max_act_approx": float(neuron.get("maxActApprox", 0.0))
                if isinstance(neuron, dict)
                else 0.0,
                "explanation": desc,
            }
        )
    hits.sort(key=lambda x: x["token_activation"], reverse=True)
    return hits[:5]


def main() -> None:
    t0 = time.perf_counter()
    probes = (
        ("struct_anchor_river", "The river near the bridge carried clean water.", "river"),
        ("struct_anchor_triangle", "The triangle drawn on paper had three sides.", "triangle"),
        ("struct_anchor_cell", "The cell divided inside the living tissue.", "cell"),
        ("synonym_big", "It was a big house on the quiet street.", "big"),
        ("synonym_large", "It was a large house on the quiet street.", "large"),
        ("synonym_small", "She found a small stone by the door.", "small"),
        ("synonym_tiny", "She found a tiny stone by the door.", "tiny"),
        ("token_marker_hashes", "The report noted ## @@ in the middle line.", "##"),
        ("token_marker_ats", "The report noted ## @@ in the middle line.", "@@"),
    )

    out: dict[str, Any] = {
        "model_id": "gpt2-small",
        "source_set": "res-jb",
        "api_url": SEARCH_URL,
        "probes": {},
    }
    for name, text, target_tok in probes:
        print(f"[neuronpedia] Querying {name}...", flush=True)
        try:
            resp = _post_json(
                SEARCH_URL,
                {"modelId": "gpt2-small", "sourceSet": "res-jb", "text": text},
            )
            top_any = _extract_top_for_token(resp, target_tok, layer_filter=None)
            top_l6 = _extract_top_for_token(resp, target_tok, layer_filter="6-res-jb")
            # Enrich top hit with explanation text via feature endpoint if absent.
            for hit in top_any[:2]:
                if not hit["explanation"]:
                    try:
                        finfo = _get_json(FEATURE_URL.format(layer=hit["layer"], idx=hit["index"]))
                        exps = finfo.get("explanations", [])
                        if exps:
                            hit["explanation"] = str(exps[0].get("description", ""))
                    except (urllib.error.URLError, TimeoutError, ValueError):
                        pass
            out["probes"][name] = {
                "text": text,
                "target_token": target_tok,
                "tokens": resp.get("tokens", []),
                "n_features_returned": len(resp.get("result", [])),
                "top_features_any_layer": top_any,
                "top_features_layer6": top_l6,
            }
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            out["probes"][name] = {"error": str(exc), "target_token": target_tok}
        time.sleep(0.3)

    # Compute synonym pair overlap (shared feature IDs between big/large and small/tiny).
    def _feat_set(probe_key: str) -> set[tuple[str, int]]:
        rows = out["probes"].get(probe_key, {}).get("top_features_any_layer", [])
        return {(str(r["layer"]), int(r["index"])) for r in rows}

    out["synonym_pair_top5_overlap"] = {
        "big_vs_large": len(_feat_set("synonym_big") & _feat_set("synonym_large")),
        "small_vs_tiny": len(_feat_set("synonym_small") & _feat_set("synonym_tiny")),
        "river_vs_triangle": len(
            _feat_set("struct_anchor_river") & _feat_set("struct_anchor_triangle")
        ),
        "hashes_vs_ats": len(_feat_set("token_marker_hashes") & _feat_set("token_marker_ats")),
    }
    out["wall_seconds"] = time.perf_counter() - t0
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUT_JSON} in {out['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
