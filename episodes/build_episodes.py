#!/usr/bin/env python3
"""Write the episode lists of the released evaluation (JSON Lines, one episode per line) next to this script.

  libero2000.jsonl     LIBERO: 4 suites x 10 tasks x init states 0-49                                  2000
  heldout240.jsonl     the libero2000 rows with init states 11-16 (never used in training)              240
  liberopro1590.jsonl  LIBERO-PRO: 4 suites x 4 perturbations x 10 tasks x init states 0-9, without
                       libero_10_object_t4 (LIBERO-PRO ships no init states for it)                     1590
  liberoplus280.jsonl  LIBERO-Plus: 7 perturbation kinds x 4 suites x 10 tasks, init state 0             280

Every row: ep_id, split, group, category, base_suite, perturbation, suite, task, task_id, init_state, replicate.
LIBERO-PRO rows also carry is_bad_task: the episodes PEAR's LIBERO-PRO bad-task list marks (13 tasks, 96 episodes;
for information only, every score counts all 1590).  LIBERO-Plus rows also carry difficulty_level (LIBERO-Plus's
own 1-5 label, null where it has none) and in_lplus70 (the 70-task subset the 280 extend).

    python episodes/build_episodes.py            # rewrite the four files
    python episodes/build_episodes.py --check    # only check that the files match
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
PRO_PERTURBATIONS = ("lan", "object", "swap", "task")
PRO_MISSING = {"libero_10_object_t4"}
HELDOUT_INITS = range(11, 17)

#: PEAR's LIBERO-PRO bad-task list: task -> init states (informational flag only)
PRO_BAD: dict[str, tuple[int, ...]] = {
    "libero_spatial_lan_t0": (4, 7, 9),
    "libero_spatial_lan_t8": (7,),
    "libero_spatial_swap_t0": tuple(range(10)),
    "libero_spatial_swap_t8": tuple(range(10)),
    "libero_goal_object_t8": (8,),
    "libero_goal_task_t2": tuple(range(10)),
    "libero_goal_task_t7": tuple(range(10)),
    "libero_10_object_t5": tuple(range(10)),
    "libero_10_object_t6": tuple(range(10)),
    "libero_10_object_t9": tuple(range(10)),
    "libero_10_swap_t1": (6,),
    "libero_10_task_t3": tuple(range(10)),
    "libero_10_task_t8": tuple(range(10)),
}

#: LIBERO-Plus selection: (category, slug) -> suite -> "task_id:difficulty" ("*" = in the 70-task subset, "-" = no label)
PLUS_CATEGORIES = (
    ("Background Textures", "background"),
    ("Camera Viewpoints", "camera"),
    ("Language Instructions", "language"),
    ("Light Conditions", "light"),
    ("Objects Layout", "layout"),
    ("Robot Initial States", "robot_init"),
    ("Sensor Noise", "sensor_noise"),
)
PLUS_SELECTION: dict[str, dict[str, str]] = {
    "background": {
        "libero_spatial": "4:1* 32:2* 17:2 50:1 82:3 114:1 146:1 178:3 210:2 242:1",
        "libero_object": "5:1* 34:2* 16:3 48:3 78:4 109:1 140:1 171:3 201:3 232:1",
        "libero_goal": "1:1* 34:2* 75:3* 20:5 61:4 102:1 142:4 181:5 221:4 261:3",
        "libero_10": "11:1* 52:2* 139:3* 21:4 63:4 104:5 146:2 186:1 227:2 268:4",
    },
    "camera": {
        "libero_spatial": "608:1* 614:2* 633:4 680:2 726:2 773:3 820:3 867:2 913:2 960:4",
        "libero_object": "646:1* 668:2* 672:3 721:2 771:5 820:5 869:4 918:4 968:5 1017:5",
        "libero_goal": "696:1* 718:2* 753:3* 720:2 779:3 837:2 895:5 953:3 1011:2 1069:3",
        "libero_10": "688:1* 703:2* 735:3* 713:2 774:5 833:3 893:4 952:5 1011:5 1071:2",
    },
    "language": {
        "libero_spatial": "988:1* 1032:2* 1009:3 1058:1 1107:1 1155:4 1204:1 1252:4 1301:3 1349:3",
        "libero_object": "1043:1* 1089:2* 1065:5 1110:2 1154:2 1198:3 1242:1 1286:4 1330:4 1374:5",
        "libero_goal": "1147:1* 1110:2* 1167:3* 1128:5 1188:1 1246:4 1304:5 1362:5 1420:4 1478:5",
        "libero_10": "1104:1* 1155:2* 1169:3* 1129:3 1185:4 1239:5 1294:1 1348:3 1402:2 1456:4",
    },
    "light": {
        "libero_spatial": "2123:1* 2157:2* 2129:4 2166:3 2202:4 2238:3 2275:1 2311:1 2347:3 2383:3",
        "libero_object": "2274:1* 2407:2* 2239:5 2277:4 2314:5 2351:5 2387:5 2425:4 2462:4 2499:5",
        "libero_goal": "2313:1* 2361:2* 2419:3* 2332:2 2373:- 2412:- 2453:- 2492:1 2531:- 2571:2",
        "libero_10": "2415:1* 2260:2* 2288:3* 2265:2 2305:5 2343:5 2382:5 2422:2 2460:3 2499:2",
    },
    "layout": {
        "libero_spatial": "1895:1* 1767:2* 1748:4 1797:3 1845:3 1893:2 1942:3 1990:3 2038:4 2086:4",
        "libero_object": "1818:1* 1859:2* 1844:4 1895:5 1945:5 1995:5 2045:3 2095:3 2145:1 2195:2",
        "libero_goal": "1887:1* 1914:2* 1933:3* 1919:4 1980:1 2040:2 2101:1 2161:5 2221:3 2281:2",
        "libero_10": "1933:1* 1961:2* 1988:3* 1956:5 2002:1 2046:1 2090:2 2134:2 2178:1 2222:1",
    },
    "robot_init": {
        "libero_spatial": "258:1* 304:2* 280:2 325:5 368:1 412:1 455:5 499:4 542:2 586:1",
        "libero_object": "248:1* 290:2* 273:4 324:5 373:2 423:4 472:3 522:5 571:4 621:3",
        "libero_goal": "282:1* 328:2* 363:3* 311:5 371:3 429:5 487:5 545:2 603:2 661:3",
        "libero_10": "291:1* 330:2* 374:3* 317:4 375:2 431:4 487:5 542:4 598:4 654:1",
    },
    "sensor_noise": {
        "libero_spatial": "1374:1* 1415:2* 1396:2 1441:2 1485:2 1528:2 1572:4 1615:3 1659:2 1703:1",
        "libero_object": "1524:1* 1405:2* 1423:2 1475:3 1529:2 1581:4 1634:1 1686:5 1739:4 1791:4",
        "libero_goal": "1550:1* 1518:2* 1635:3* 1535:1 1590:2 1645:4 1699:4 1752:5 1806:1 1860:5",
        "libero_10": "1484:1* 1538:2* 1590:3* 1516:3 1581:5 1646:3 1710:2 1773:3 1837:3 1901:5",
    },
}


def libero2000() -> list[dict]:
    rows = []
    for suite in SUITES:
        for t in range(10):
            for i in range(50):
                task = f"{suite}_t{t}"
                rows.append({
                    "ep_id": f"std__{task}__i{i:02d}__r0", "split": "libero_orig", "group": "libero_orig",
                    "category": "libero_official_2000", "base_suite": suite, "perturbation": "none", "suite": suite,
                    "task": task, "task_id": t, "init_state": i, "replicate": 0,
                })
    return rows


def heldout240(l2k: list[dict]) -> list[dict]:
    return [r for r in l2k if r["init_state"] in HELDOUT_INITS]


def liberopro1590() -> list[dict]:
    rows = []
    for base in SUITES:
        for pert in PRO_PERTURBATIONS:
            suite = f"{base}_{pert}"
            for t in range(10):
                task = f"{suite}_t{t}"
                if task in PRO_MISSING:
                    continue
                for i in range(10):
                    rows.append({
                        "ep_id": f"pro__{task}__i{i:02d}__r0", "split": "libero_pro", "group": f"pro_{pert}",
                        "category": f"pro_{pert}", "base_suite": base, "perturbation": pert, "suite": suite,
                        "task": task, "task_id": t, "init_state": i, "replicate": 0,
                        "is_bad_task": i in PRO_BAD.get(task, ()),
                    })
    return rows


def liberoplus280() -> list[dict]:
    rows = []
    for category, slug in PLUS_CATEGORIES:
        for base in SUITES:
            for item in PLUS_SELECTION[slug][base].split():
                tid, diff = item.split(":")
                in70 = diff.endswith("*")
                diff = diff.rstrip("*")
                suite = f"{base}_plus"
                task = f"{suite}_t{int(tid)}"
                rows.append({
                    "ep_id": f"lplus__{task}__i0__r0", "split": "libero_plus", "group": f"lplus_{slug}",
                    "category": category, "base_suite": base, "perturbation": slug, "suite": suite,
                    "task": task, "task_id": int(tid), "init_state": 0, "replicate": 0,
                    "difficulty_level": None if diff == "-" else int(diff), "in_lplus70": in70,
                })
    return rows


def build() -> dict[str, list[dict]]:
    l2k = libero2000()
    return {
        "libero2000.jsonl": l2k,
        "heldout240.jsonl": heldout240(l2k),
        "liberopro1590.jsonl": liberopro1590(),
        "liberoplus280.jsonl": liberoplus280(),
    }


def dumps(rows: list[dict]) -> str:
    return "".join(json.dumps(r, separators=(", ", ": ")) + "\n" for r in rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="only check that the files on disk match")
    a = ap.parse_args()
    bad = 0
    for name, rows in build().items():
        path = HERE / name
        text = dumps(rows)
        if a.check:
            same = path.is_file() and path.read_text(encoding="utf-8") == text
            bad += int(not same)
            print(f"{'ok  ' if same else 'DIFF'} {name} ({len(rows)} episodes)")
        else:
            path.write_text(text, encoding="utf-8")
            print(f"wrote {name} ({len(rows)} episodes)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
