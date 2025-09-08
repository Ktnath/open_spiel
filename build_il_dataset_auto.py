# build_il_dataset_auto.py (v2: robust reader + active handshake)
# -*- coding: utf-8 -*-
import argparse, subprocess, threading, time, re, os, sys, hashlib
from typing import List, Dict, Optional, Tuple
import numpy as np

# ==================== Helpers: encodage & normalisation ====================

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
NBSP = "\u00A0"

SUITS = "♠♥♦♣"
# cartes visibles (10, 2-9, A, J, Q, K) suivies d'une enseigne
CARD_RE = re.compile(r"(?:^|\s)(?:10|[2-9AJQK]|A)\s*[♠♥♦♣]", re.U)
# dos de cartes
FD_RE = re.compile(r"\*\*")
# lignes d'options indexées
OPT_LINE_RE = re.compile(r"^\s*(\d+)\.(DS|DP|PS|R|TT)\s*((?:10|[2-9AJQK]|A))?\s*([♠♥♦♣])?", re.U)
# en-tête colonnes 1..11
COLNUMS_RE = re.compile(r"(?:\b(?:1|2|3|4|5|6|7|8|9|10|11)\b.*){5,}")
# marqueurs legacy
MOVE_LINE_RE = re.compile(r"^Move:.*$", re.M)
HASH_LINE_RE = re.compile(r"^Hash:\s*([0-9]+).*$", re.M)

INVALID_RE = re.compile(r"^\s*(Invalid move|Already existed state)\b", re.I)

def fix_mojibake(s: str) -> str:
    s = s.replace("â™¥", "♥").replace("â™¦", "♦").replace("â™£", "♣")
    s = s.replace("â™", "♠")
    s = s.replace("Â", "")
    s = s.replace(NBSP, " ")
    return s

def normalize_text(t: str) -> str:
    if not isinstance(t, str):
        t = str(t or "")
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = fix_mojibake(t)
    t = ANSI_RE.sub("", t)
    lines = [ln.rstrip() for ln in t.split("\n")]
    return "\n".join(lines).strip("\n")

def strip_noise_lines(block: str) -> str:
    out = []
    for ln in normalize_text(block).splitlines():
        if not ln.strip():
            out.append(ln)
            continue
        if ln.lstrip().startswith("Move:") or ln.lstrip().startswith("Hash:"):
            continue
        if OPT_LINE_RE.match(ln):
            continue
        if INVALID_RE.match(ln):
            continue
        if CARD_RE.search(ln) or FD_RE.search(ln) or COLNUMS_RE.search(ln):
            out.append(ln)
    while out and not out[0].strip():
        out.pop(0)
    while out and not out[-1].strip():
        out.pop()
    return "\n".join(out)

def count_facedown(block: str) -> int:
    return len(FD_RE.findall(block or ""))

def synth_hash64(board_text: str) -> int:
    h = hashlib.sha1(board_text.encode("utf-8")).digest()[:8]
    return int.from_bytes(h, byteorder="big", signed=False)

# ==================== Proc utils ====================

def run_capture(args: List[str], timeout: float = 120.0, dump_path: Optional[str]=None) -> str:
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="ignore")
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        out, _ = p.communicate()
    out = out or ""
    if dump_path:
        try:
            with open(dump_path, "w", encoding="utf-8", errors="ignore") as f:
                f.write(out)
        except Exception:
            pass
    return out

def popen_play(lonecli: str, seed_type: str, seed: int, draw: int):
    args = [lonecli, "play",
            "--seed_type", seed_type,
            "--seed", str(seed),
            "--draw", str(draw),
            "--show"]
    # astuce: sur Windows, on peut laisser simple; certains builds n'impriment rien si non-TTY,
    # on compensera via handshake actif (envois '\n', '9999', 'show', '?', 'print')
    return subprocess.Popen(
        args,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="ignore",
        bufsize=0
    )

# ==================== Async reader (char-by-char) ====================

class StreamReader:
    def __init__(self, pipe, debug_path: Optional[str] = None, keep_last_lines: int = 4000):
        self.pipe = pipe
        self._text = ""
        self._lock = threading.Lock()
        self._stop = False
        self._debug_path = debug_path
        self._debug_fp = open(debug_path, "a", encoding="utf-8", errors="ignore") if debug_path else None
        self._thr = threading.Thread(target=self._pump, daemon=True)
        self._thr.start()
        self._keep_last_lines = keep_last_lines

    def _pump(self):
        read = self.pipe.read
        while not self._stop:
            ch = read(1)
            if not ch:
                break
            with self._lock:
                self._text += ch
                # limiter la taille en lignes pour éviter la RAM qui gonfle
                if self._text.count("\n") > self._keep_last_lines + 200:
                    lines = self._text.splitlines()
                    self._text = "\n".join(lines[-self._keep_last_lines:])
            if self._debug_fp:
                try: self._debug_fp.write(ch)
                except Exception: pass

    def text(self) -> str:
        with self._lock:
            return self._text

    def tell(self) -> int:
        return len(self.text())

    def stop(self):
        self._stop = True
        try: self._thr.join(timeout=0.7)
        except Exception: pass
        if self._debug_fp:
            try: self._debug_fp.flush()
            except Exception: pass
            try: self._debug_fp.close()
            except Exception: pass

def wait_quiet(reader: "StreamReader", quiet_ms: int = 350, hard_timeout: float = 8.0) -> str:
    t0 = time.time()
    last = reader.tell()
    last_change = time.time()
    while True:
        time.sleep(0.01)
        now = reader.tell()
        if now != last:
            last = now; last_change = time.time()
        if (time.time() - last_change) * 1000 >= quiet_ms:
            return reader.text()
        if time.time() - t0 >= hard_timeout:
            return reader.text()

# ==================== SOLVE parsing ====================

SOLVE_BRACKET = re.compile(r"^\[\s*\d+\s*/\s*\d+\s*\]\s*(.+?)(?:\s+\(index\s*\d+\))?\s*$")
SOLVE_SIMPLE  = re.compile(r"^\s*(DS|DP|PS|R|TT)\s*(?:((?:10|[2-9AJQK]|A))\s*([♠♥♦♣])?)?\s*$")
TOKEN_IN_LINE = re.compile(r"\b(DS|DP|PS|R|TT)\s*(?:((?:10|[2-9AJQK]|A))\s*([♠♥♦♣]))?", re.U)

def _normalize_label(kind: str, val: Optional[str], suit: Optional[str]) -> str:
    kind = (kind or "").strip()
    if kind in ("R","TT"):
        if val and suit:
            return f"{kind} {val}{suit}"
        return kind
    v = (val or "").strip()
    s = (suit or "").strip()
    return f"{kind} {v}{s}".strip()

def parse_solve_moves(text: str) -> List[str]:
    text = normalize_text(text)
    lines = text.splitlines()

    moves = []
    for ln in lines:
        m = SOLVE_BRACKET.match(ln.strip())
        if m:
            lab = m.group(1).strip().split("  ", 1)[0].strip()
            moves.append(lab)
    if moves:
        return moves

    solv_idx = None
    for i, ln in enumerate(lines):
        if "Solvable in" in ln and "moves" in ln:
            solv_idx = i; break
    if solv_idx is not None:
        buf = []
        for j in range(solv_idx + 1, len(lines)):
            t = lines[j].strip()
            if not t:
                if buf: break
                else: continue
            if re.search(r"\b(DS|DP|PS|R|TT)\b", t):
                buf.append(t)
            else:
                if buf: break
        if buf:
            blob = " ".join(buf)
            parts = re.split(r"[,\uFF0C;]+", blob)
            for part in parts:
                m = TOKEN_IN_LINE.search(part)
                if m:
                    moves.append(_normalize_label(m.group(1), m.group(2), m.group(3)))
            moves = [mv.strip() for mv in moves if mv and mv.strip()]
            if moves:
                return moves

    simple = []
    for ln in lines:
        m = SOLVE_SIMPLE.match(ln.strip())
        if m:
            simple.append(_normalize_label(m.group(1), m.group(2), m.group(3)))
    return simple

def run_solve_try_variants(lonecli: str, seed_type: str, seed: int, draw: int, dump_prefix: Optional[str]) -> List[str]:
    variants = [
        [lonecli, "solve", "--seed_type", seed_type, "--seed", str(seed), "--draw", str(draw)],
        [lonecli, "solve", seed_type, str(seed), str(draw)],
        [lonecli, "solve", seed_type, str(seed), str(draw), "--show"],
        [lonecli, "solve", seed_type, str(seed), str(draw), "--show", "--no-reveal"],
        [lonecli, "solve", "--seed_type", seed_type, "--seed", str(seed), "--draw", str(draw), "--show"],
    ]
    for i, cmd in enumerate(variants):
        dump = f"{dump_prefix}_solve_seed{seed}_v{i}.txt" if dump_prefix else None
        out = run_capture(cmd, timeout=120.0, dump_path=dump)
        moves = parse_solve_moves(out)
        if moves:
            return moves
    if dump_prefix:
        run_capture(variants[0], timeout=120.0, dump_path=f"{dump_prefix}_solve_seed{seed}_last.txt")
    return []

# ==================== PLAY parsing — moteur robuste ====================

def extract_hash_block(text: str) -> Optional[Tuple[str, int]]:
    text = normalize_text(text)
    moves_pos = [m.start() for m in MOVE_LINE_RE.finditer(text)]
    hashes = list(HASH_LINE_RE.finditer(text))
    if not hashes or not moves_pos:
        return None
    import bisect
    h = hashes[-1]
    h_start = h.start()
    i = bisect.bisect_right(moves_pos, h_start) - 1
    if i < 0:
        return None
    m_start = moves_pos[i]
    block = text[m_start:h.end()]
    try:
        hv = int(h.group(1))
    except Exception:
        hv = None
    if hv is None:
        return None
    return block, hv

def parse_options(block_text: str) -> Dict[int, str]:
    opts: Dict[int, str] = {}
    for m in OPT_LINE_RE.finditer(block_text):
        idx = int(m.group(1))
        kind = m.group(2)
        val  = m.group(3)
        suit = m.group(4)
        opts[idx] = _normalize_label(kind, val, suit)
    return opts

def detect_board_block(raw_text: str) -> Optional[str]:
    text = normalize_text(raw_text)
    lines = text.splitlines()
    cand = []
    for i, ln in enumerate(lines):
        if (CARD_RE.search(ln) or FD_RE.search(ln) or OPT_LINE_RE.match(ln)
            or ln.strip().startswith("Move:") or ln.strip().startswith("Hash:")
            or COLNUMS_RE.search(ln) or INVALID_RE.match(ln)):
            cand.append(i)
    if not cand:
        return None
    i = cand[-1]
    start = max(0, i - 60)
    end   = min(len(lines), i + 20)
    block = "\n".join(lines[start:end])
    pure = strip_noise_lines(block)
    return pure if pure.strip() else None

class Snapshot:
    def __init__(self,
                 state_full: str,
                 board_only: str,
                 options: Dict[int,str],
                 hash_val: Optional[int],
                 synth_hash: int):
        self.state_full   = state_full
        self.board_only   = board_only
        self.options      = options or {}
        self.hash_val     = hash_val
        self.synth_hash   = synth_hash

def snapshot_from_text(raw_text: str, parser_mode: str) -> Optional[Snapshot]:
    raw_text = normalize_text(raw_text)
    if parser_mode != "board_only":
        hb = extract_hash_block(raw_text)
        if hb:
            block, hv = hb
            board = strip_noise_lines(block)
            if board:
                return Snapshot(
                    state_full = block,
                    board_only = board,
                    options    = parse_options(block),
                    hash_val   = hv,
                    synth_hash = synth_hash64(board),
                )
            if parser_mode == "hash_only":
                return None
    board = detect_board_block(raw_text)
    if not board:
        return None
    return Snapshot(
        state_full = board,
        board_only = board,
        options    = parse_options(raw_text),
        hash_val   = None,
        synth_hash = synth_hash64(board),
    )

def states_differ(a: Snapshot, b: Snapshot) -> bool:
    if a is None or b is None:
        return False
    if a.hash_val is not None and b.hash_val is not None:
        return a.hash_val != b.hash_val
    return a.synth_hash != b.synth_hash

# ==================== Handshake initial (clé pour ton cas) ====================

def handshake_for_first_board(p: subprocess.Popen, reader: "StreamReader",
                              parser_mode: str, attempts: int, seed: int) -> Optional["Snapshot"]:
    """
    Essaye successivement:
      1) attendre un peu;
      2) envoyer '\n';
      3) envoyer un index très grand '9999' pour forcer 'Invalid move' (sans changer l'état);
      4) tenter 'show', '?', 'print' (si acceptés).
    À chaque étape, on scrute un plateau.
    """
    # petite attente initiale
    _ = wait_quiet(reader, quiet_ms=600, hard_timeout=4.0)
    snap = snapshot_from_text(reader.text(), parser_mode)
    if snap:
        return snap

    def send(s: str):
        try:
            p.stdin.write(s); p.stdin.flush()
        except Exception:
            pass

    seq = [
        ("\n",                    "enter"),
        ("9999\n",                "invalid-index"),
        ("show\n",                "show"),
        ("?\n",                   "question"),
        ("print\n",               "print"),
        ("\n",                    "enter2"),
        ("9999\n",                "invalid-index2"),
    ]

    for k in range(max(1, attempts)):
        for payload, tag in seq:
            send(payload)
            _ = wait_quiet(reader, quiet_ms=500, hard_timeout=2.0)
            snap = snapshot_from_text(reader.text(), parser_mode)
            if snap:
                return snap
        # petit souffle et boucle
        time.sleep(0.1)

    # rien trouvé
    return None

# ==================== Rejeu & collecte ====================

def send_index(p: subprocess.Popen, idx: int):
    try:
        p.stdin.write(f"{idx}\n"); p.stdin.flush()
    except Exception:
        pass

def play_and_collect(lonecli: str, seed_type: str, seed: int, draw: int,
                     plan_moves: List[str], debug_io: Optional[str]=None,
                     parser_mode: str="auto", max_wait_step: float=15.0,
                     stop_after_all_open: bool=False,
                     kickstart_max: int=6) -> List[Dict]:
    p = popen_play(lonecli, seed_type, seed, draw)
    reader = StreamReader(p.stdout, debug_path=debug_io)

    # Handshake pour obtenir un 1er plateau
    snap0 = handshake_for_first_board(p, reader, parser_mode, attempts=kickstart_max, seed=seed)
    if not snap0:
        print(f"  [seed {seed}] impossible d’obtenir un 1er plateau (ni Hash ni board). Arrêt.")
        try: reader.stop()
        except: pass
        try: p.terminate()
        except: pass
        return []

    hist: List[Dict] = []
    prev = snap0

    for step_idx, planned in enumerate(plan_moves, start=1):
        # options disponibles ?
        opts = prev.options
        if not opts:
            # retry léger (certains builds impriment les options avec délai)
            _ = wait_quiet(reader, quiet_ms=400, hard_timeout=2.0)
            tmp = snapshot_from_text(reader.text(), parser_mode)
            if tmp and tmp.options:
                prev = tmp
                opts = tmp.options

        if not opts:
            print(f"  [seed {seed}] step {step_idx}: aucune option indexée détectée (arrêt).")
            break

        planned_norm = " ".join(planned.split())
        idx = None
        for k, v in opts.items():
            if " ".join(v.split()) == planned_norm:
                idx = k; break
        if idx is None:
            for k, v in opts.items():
                if v.startswith(planned_norm):
                    idx = k; break
        if idx is None:
            some = ", ".join([f"{k}:{v}" for k,v in list(opts.items())[:8]])
            print(f"  [seed {seed}] step {step_idx}: plan='{planned_norm}' non trouvé. Exemples opts: {some} (arrêt).")
            break

        # envoi de l'index et attente d'un état différent
        send_index(p, idx)
        t0 = time.time()
        new_snap = None
        while time.time() - t0 < max_wait_step:
            _ = wait_quiet(reader, quiet_ms=250, hard_timeout=1.2)
            cur = snapshot_from_text(reader.text(), parser_mode)
            if cur and states_differ(prev, cur):
                if strip_noise_lines(prev.board_only) != strip_noise_lines(cur.board_only):
                    new_snap = cur
                    break
            tail = normalize_text(reader.text().splitlines()[-6:]) if reader.text() else ""
            if "Invalid move" in tail or "Already existed state" in tail:
                pass
            time.sleep(0.01)

        if new_snap is None:
            cur = snapshot_from_text(reader.text(), parser_mode)
            if cur and states_differ(prev, cur) and (strip_noise_lines(prev.board_only) != strip_noise_lines(cur.board_only)):
                new_snap = cur

        if new_snap is None:
            print(f"  [seed {seed}] step {step_idx}: pas de nouvel état après idx={idx} (timeout). Arrêt.")
            break

        board_before = prev.state_full if prev.state_full else prev.board_only
        board_after  = new_snap.state_full if new_snap.state_full else new_snap.board_only
        hb = prev.hash_val if prev.hash_val is not None else prev.synth_hash
        ha = new_snap.hash_val if new_snap.hash_val is not None else new_snap.synth_hash

        hist.append(dict(
            seed=seed, step_idx=step_idx, move=planned_norm,
            state_before=board_before, hash_before=hb,
            state_after=board_after,   hash_after=ha,
        ))
        prev = new_snap

        if stop_after_all_open and count_facedown(board_after) == 0:
            break

    # épilogue
    try: reader.stop()
    except Exception: pass
    try: p.terminate()
    except Exception: pass
    return hist

# ==================== Écriture ====================

def write_dataset(rows: List[Dict], out_fmt: str, out_path: str):
    import pandas as pd
    cols = ["seed","step_idx","move","state_before","hash_before","state_after","hash_after"]
    if not rows:
        if out_fmt == "parquet":
            pd.DataFrame(columns=cols).to_parquet(out_path, index=False)
        elif out_fmt == "npz":
            np.savez_compressed(out_path,
                seed=np.array([],dtype=np.int64),
                step_idx=np.array([],dtype=np.int32),
                move=np.array([],dtype=object),
                state_before=np.array([],dtype=object),
                hash_before=np.array([],dtype=np.int64),
                state_after=np.array([],dtype=object),
                hash_after=np.array([],dtype=np.int64),
            )
        elif out_fmt == "npy":
            np.save(out_path, np.empty((0,len(cols)), dtype=object))
        print(f"\nAvertissement: 0 transitions. Fichier {out_fmt} vide écrit -> {out_path}")
        return

    if out_fmt == "parquet":
        import pandas as pd
        df = pd.DataFrame(rows)[cols]
        df.to_parquet(out_path, index=False)
    elif out_fmt == "npz":
        obs  = np.array([r["state_before"] for r in rows], dtype=object)
        nxt  = np.array([r["state_after"] for r in rows], dtype=object)
        mv   = np.array([r["move"] for r in rows], dtype=object)
        sd   = np.array([r["seed"] for r in rows], dtype=np.int64)
        st   = np.array([r["step_idx"] for r in rows], dtype=np.int32)
        hb   = np.array([r["hash_before"] for r in rows], dtype=np.int64)
        ha   = np.array([r["hash_after"] for r in rows], dtype=np.int64)
        np.savez_compressed(out_path, state_before=obs, state_after=nxt, move=mv,
                            seed=sd, step_idx=st, hash_before=hb, hash_after=ha)
    elif out_fmt == "npy":
        mat = np.array([[r["seed"], r["step_idx"], r["move"], r["state_before"], r["state_after"],
                         r["hash_before"], r["hash_after"]] for r in rows], dtype=object)
        np.save(out_path, mat)
    else:
        raise ValueError("--out_fmt doit être npz, npy ou parquet")

# ==================== Audit minimal intégré ====================

def simple_audit(df, out_report: Optional[str]=None, out_anoms: Optional[str]=None):
    import pandas as pd, json
    df = df.sort_values(["seed","step_idx"]).reset_index(drop=True)
    g = df.groupby("seed", sort=True)
    hb_next = g["hash_before"].shift(-1)
    is_last = g["step_idx"].transform(lambda s: s==s.max())
    links_ok = (df["hash_after"] == hb_next) | is_last
    link_ok_pct = float(round(links_ok.mean()*100.0, 4)) if len(df) else float("nan")
    invalid = df["state_before"].astype(str).str.contains("Invalid move|Already existed state", case=False, regex=True) \
              | df["state_after"].astype(str).str.contains("Invalid move|Already existed state", case=False, regex=True)
    same = (df["state_before"] == df["state_after"])
    anoms = df[invalid | same | (~links_ok & ~is_last)]
    report = {
        "rows": int(len(df)),
        "seeds": int(df["seed"].nunique()),
        "hash_link_ok_pct": link_ok_pct,
        "invalid_or_dup_lines": int(invalid.sum()),
        "same_state": int(same.sum()),
        "anomalies": int(len(anoms)),
        "top_moves": df["move"].value_counts().head(30).to_dict() if len(df) else {}
    }
    if out_anoms and len(anoms):
        anoms.to_parquet(out_anoms, index=False)
    if out_report:
        with open(out_report, "w", encoding="utf-8") as f:
            import json as _json
            f.write(_json.dumps(report, ensure_ascii=False, indent=2))
    return report

# ==================== Main ====================

def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--lonecli", required=True)
    ap.add_argument("--seed_type", default="default")
    ap.add_argument("--seed_start", type=int, required=True)
    ap.add_argument("--num_seeds", type=int, required=True)
    ap.add_argument("--draw", type=int, default=1)
    ap.add_argument("--out_fmt", choices=["npz","npy","parquet"], required=True)
    ap.add_argument("--out_path", required=True)
    ap.add_argument("--debug_io", default=None, help="Dump brut complet (stdout play).")
    ap.add_argument("--solve_dump_prefix", default="_solve_dump")
    ap.add_argument("--parser_mode", choices=["auto","hash_only","board_only"], default="auto")
    ap.add_argument("--max_wait_step", type=float, default=15.0)
    ap.add_argument("--mini_dump_tail", type=int, default=400, help="Nb de lignes à dumper si 0 transition.")
    ap.add_argument("--stop_after_all_open", action="store_true", help="Arrêt quand plus de cartes face cachée (**).")
    # handshake
    ap.add_argument("--kickstart_max", type=int, default=6, help="Cycles handshake pour déclencher le 1er plateau.")
    # acceptance (audit intégré)
    ap.add_argument("--acceptance_report", default=None, help="Écrit audit_report.json")
    ap.add_argument("--acceptance_anomalies", default=None, help="Écrit anomalies.parquet")
    args = ap.parse_args()

    all_rows: List[Dict] = []
    total = 0
    seeds_done = 0

    for s in range(args.seed_start, args.seed_start + args.num_seeds):
        plan = run_solve_try_variants(args.lonecli, args.seed_type, s, args.draw, args.solve_dump_prefix)
        if not plan:
            print(f"\n=== Seed {s} (draw={args.draw}) ===\n -> Aucun coup standardisé trouvé (solve).", flush=True)
            continue
        print(f"\n=== Seed {s} (draw={args.draw}) ===\n -> {len(plan)} coups standardisés trouvés.", flush=True)

        try:
            hist = play_and_collect(
                args.lonecli, args.seed_type, s, args.draw, plan,
                debug_io=args.debug_io, parser_mode=args.parser_mode,
                max_wait_step=args.max_wait_step,
                stop_after_all_open=args.stop_after_all_open,
                kickstart_max=args.kickstart_max
            )
        except Exception as e:
            print(f"  ! Erreur play/collect seed={s}: {e}", flush=True)
            hist = []

        if not hist:
            print(f"  (seed {s}) 0 transitions collectées.")
            if args.debug_io:
                try:
                    txt = open(args.debug_io, "r", encoding="utf-8", errors="ignore").read()
                    tail = "\n".join(txt.splitlines()[-args.mini_dump_tail:])
                    md = os.path.splitext(args.debug_io)[0] + f"_seed{s}_mini_dump.txt"
                    with open(md, "w", encoding="utf-8", errors="ignore") as f:
                        f.write(tail)
                    print(f"    -> mini-dump écrit: {md}")
                except Exception:
                    pass
        else:
            all_rows.extend(hist)
            total += len(hist)
            seeds_done += 1

    write_dataset(all_rows, args.out_fmt, args.out_path)
    print(f"\nTerminé: {seeds_done} parties, {total} transitions écrites -> {args.out_fmt} @ {args.out_path}")

    if args.acceptance_report or args.acceptance_anomalies:
        if args.out_fmt != "parquet":
            print("[ACCEPTANCE] Audit intégré lit le parquet. Ignoré (out_fmt != parquet).")
        else:
            try:
                df = pd.read_parquet(args.out_path)
                rep = simple_audit(df, out_report=args.acceptance_report, out_anoms=args.acceptance_anomalies)
                print("[ACCEPTANCE] Rapport:", rep)
            except Exception as e:
                print(f"[ACCEPTANCE] Erreur audit: {e}")

if __name__ == "__main__":
    main()
