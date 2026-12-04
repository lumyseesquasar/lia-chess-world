// International chess (国际象棋) engine — a TypeScript port of the make.fun
// tiny-chess v9 engine (local score Elo 1451). The core is unchanged in
// design: a 10x12 mailbox board, negamax + alpha-beta with null-move
// pruning, a transposition table, killer/history move ordering, quiescence
// search, and an evaluation of material + piece-square tables + pawn
// structure (doubled / isolated / passed pawns, bishop pair, king table
// blended by game phase). Difficulty is expressed purely as a node budget:
// easy 5k, normal 25k, hard 120k — the same tiers as the Gomoku search.
//
// Public interface works in FEN / UCI strings so the game layer in
// actions.ts never touches engine internals.

export type Difficulty = "easy" | "normal" | "hard";

export const NODE_BUDGET: Record<Difficulty, number> = {
  easy: 5_000,
  normal: 25_000,
  hard: 120_000,
};

export const INITIAL_FEN =
  "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/* ------------------------- tables (from v9) ------------------------- */

const KN = [-21, -19, -12, -8, 8, 12, 19, 21];
const KI = [-11, -10, -9, -1, 1, 9, 10, 11];
const BD = [-11, -9, 9, 11];
const RD = [-10, -1, 1, 10];
const VAL = [0, 100, 320, 330, 500, 900, 20000];
const PP = [0,0,0,0,0,0,0,0, 5,10,10,-20,-20,10,10,5, 5,-5,-10,0,0,-10,-5,5, 0,0,0,20,20,0,0,0, 5,5,10,25,25,10,5,5, 10,10,20,30,30,20,10,10, 50,50,50,50,50,50,50,50, 0,0,0,0,0,0,0,0];
const PN = [-50,-40,-30,-30,-30,-30,-40,-50, -40,-20,0,5,5,0,-20,-40, -30,5,10,15,15,10,5,-30, -30,0,15,20,20,15,0,-30, -30,5,15,20,20,15,5,-30, -30,0,10,15,15,10,0,-30, -40,-20,0,0,0,0,-20,-40, -50,-40,-30,-30,-30,-30,-40,-50];
const PB = [-20,-10,-10,-10,-10,-10,-10,-20, -10,5,0,0,0,0,5,-10, -10,10,10,10,10,10,10,-10, -10,0,10,10,10,10,0,-10, -10,5,5,10,10,5,5,-10, -10,0,5,10,10,5,0,-10, -10,0,0,0,0,0,0,-10, -20,-10,-10,-10,-10,-10,-10,-20];
const PR = [0,0,0,5,5,0,0,0, -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5, 5,10,10,10,10,10,10,5, 0,0,0,0,0,0,0,0];
const PQ = [-20,-10,-10,-5,-5,-10,-10,-20, -10,0,5,0,0,0,0,-10, -10,5,5,5,5,5,0,-10, 0,0,5,5,5,5,0,-5, -5,0,5,5,5,5,0,-5, -10,0,5,5,5,5,0,-10, -10,0,0,0,0,0,0,-10, -20,-10,-10,-5,-5,-10,-10,-20];
const PK = [20,30,10,0,0,10,30,20, 20,20,0,0,0,0,20,20, -10,-20,-20,-20,-20,-20,-20,-10, -20,-30,-30,-40,-40,-30,-30,-20, -30,-40,-40,-50,-50,-40,-40,-30, -30,-40,-40,-50,-50,-40,-40,-30, -30,-40,-40,-50,-50,-40,-40,-30, -30,-40,-40,-50,-50,-40,-40,-30];
const PE = [-50,-30,-30,-30,-30,-30,-30,-50, -30,-30,0,0,0,0,-30,-30, -30,-10,20,30,30,20,-10,-30, -30,-10,30,40,40,30,-10,-30, -30,-10,30,40,40,30,-10,-30, -30,-10,20,30,30,20,-10,-30, -30,-20,-10,0,0,-10,-20,-30, -50,-40,-30,-20,-20,-30,-40,-50];
const PAS = [0, 5, 10, 20, 30, 40, 60, 0];

function mkpst(t: number[]): number[] {
  const p = new Array<number>(120).fill(0);
  for (let r = 0; r < 8; r += 1) {
    for (let f = 0; f < 8; f += 1) {
      p[21 + f + r * 10] = t[r * 8 + f] ?? 0;
    }
  }
  return p;
}
const PST: number[][] = [
  new Array<number>(120).fill(0),
  mkpst(PP),
  mkpst(PN),
  mkpst(PB),
  mkpst(PR),
  mkpst(PQ),
  mkpst(PK),
];
const PKE = mkpst(PE);

const FLIP = new Array<number>(120).fill(0);
for (let s = 0; s < 120; s += 1) {
  const file = s % 10;
  const rank = Math.floor(s / 10);
  if (file >= 1 && file <= 8 && s >= 21 && s <= 98) {
    FLIP[s] = 21 + (file - 1) + 10 * (7 - (rank - 2));
  }
}

const CC = new Array<number>(120).fill(15);
for (const [sq, mask] of [
  [21, 13],
  [25, 12],
  [28, 14],
  [91, 7],
  [95, 3],
  [98, 11],
] as const) {
  CC[sq] = mask;
}

/* Zobrist keys: deterministic PRNG (the values need only be consistent
   within this engine, not identical to the Python originals). */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rand = mulberry32(42);
function rand64(): bigint {
  const hi = BigInt(Math.floor(rand() * 0x1_0000_0000));
  const lo = BigInt(Math.floor(rand() * 0x1_0000_0000));
  return (hi << 32n) | lo;
}
const ZP: bigint[][] = Array.from({ length: 12 }, () =>
  Array.from({ length: 120 }, () => rand64()),
);
const ZT = rand64();
const ZC: bigint[] = Array.from({ length: 16 }, () => rand64());
const ZE: bigint[] = Array.from({ length: 8 }, () => rand64());

function pi(p: number): number {
  return Math.abs(p) - 1 + (p > 0 ? 0 : 6);
}

const INF = 100_000;
const MATE = 90_000;

class BudgetOut extends Error {}

/* ------------------------------ engine ------------------------------ */

interface UndoEntry {
  m: number;
  cap: number;
  cs: number;
  c: number;
  e: number;
  h: bigint;
}

type TTEntry = [depth: number, flag: number, score: number, move: number];

export class Engine {
  B: number[] = new Array<number>(120).fill(9);
  T = 1; // side to move: 1 white, -1 black
  C = 0; // castling rights bitmask
  E = 0; // en-passant square (10x12 index) or 0
  H = 0n; // zobrist hash
  U: UndoEntry[] = [];
  TT = new Map<bigint, TTEntry>();
  KIL: number[][] = Array.from({ length: 64 }, () => [0, 0]);
  HIS: number[][] = Array.from({ length: 12 }, () =>
    new Array<number>(120).fill(0),
  );
  N = 0;
  BUD = 120_000;

  constructor() {
    for (let s = 21; s < 99; s += 1) {
      const f = s % 10;
      if (f >= 1 && f <= 8) this.B[s] = 0;
    }
  }

  setup(fen: string): void {
    this.B = new Array<number>(120).fill(9);
    for (let s = 21; s < 99; s += 1) {
      const f = s % 10;
      if (f >= 1 && f <= 8) this.B[s] = 0;
    }
    const parts = fen.split(/\s+/);
    const placement = parts[0] ?? "";
    let r = 7;
    let fl = 0;
    for (const ch of placement) {
      if (ch === "/") {
        r -= 1;
        fl = 0;
      } else if (ch >= "0" && ch <= "9") {
        fl += Number(ch);
      } else {
        let p = "PNBRQK".indexOf(ch.toUpperCase()) + 1;
        if (ch === ch.toLowerCase()) p = -p;
        this.B[21 + fl + r * 10] = p;
        fl += 1;
      }
    }
    this.T = parts[1] === "b" ? -1 : 1;
    this.C = 0;
    const castling = parts[2] ?? "-";
    if (castling.includes("K")) this.C |= 1;
    if (castling.includes("Q")) this.C |= 2;
    if (castling.includes("k")) this.C |= 4;
    if (castling.includes("q")) this.C |= 8;
    this.E = 0;
    const ep = parts[3] ?? "-";
    if (ep !== "-" && ep.length >= 2) {
      this.E = 21 + (ep.charCodeAt(0) - 97) + (Number(ep[1]) - 1) * 10;
    }
    let h = 0n;
    for (let s = 0; s < 120; s += 1) {
      const p = this.B[s]!;
      if (p !== 0 && p !== 9) h ^= ZP[pi(p)]![s]!;
    }
    if (this.T < 0) h ^= ZT;
    h ^= ZC[this.C]!;
    if (this.E) h ^= ZE[this.E % 10 - 1]!;
    this.H = h;
    this.U = [];
  }

  atk(sq: number, by: number): number {
    const B = this.B;
    if (by > 0) {
      if (B[sq - 9] === 1 || B[sq - 11] === 1) return 1;
    } else if (B[sq + 9] === -1 || B[sq + 11] === -1) return 1;
    for (const d of KN) if (B[sq + d] === 2 * by) return 1;
    for (const d of KI) if (B[sq + d] === 6 * by) return 1;
    for (const d of BD) {
      let s = sq + d;
      while (B[s] === 0) s += d;
      if (B[s] === 3 * by || B[s] === 5 * by) return 1;
    }
    for (const d of RD) {
      let s = sq + d;
      while (B[s] === 0) s += d;
      if (B[s] === 4 * by || B[s] === 5 * by) return 1;
    }
    return 0;
  }

  /** Is `by`'s king under attack? */
  chk(by: number): number {
    const k = 6 * by;
    for (let sq = 0; sq < 120; sq += 1) {
      if (this.B[sq] === k) return this.atk(sq, -by);
    }
    return 0;
  }

  /** Pseudo-legal moves for the side to move; captures only when `caps`. */
  gen(caps: boolean): number[] {
    const B = this.B;
    const T = this.T;
    const ms: number[] = [];
    for (let sq = 0; sq < 120; sq += 1) {
      const p = B[sq]!;
      if (p === 0 || p === 9 || (p > 0) !== (T > 0)) continue;
      const t = Math.abs(p);
      if (t === 1) {
        const d = 10 * T;
        const o = sq + d;
        if (B[o] === 0) {
          const rankIdx = Math.floor(o / 10) - 2;
          if (rankIdx === 7 || rankIdx === 0) {
            for (const pr of [5, 4, 3, 2]) ms.push(sq | (o << 7) | (pr << 14));
          } else if (!caps) {
            ms.push(sq | (o << 7));
            const startRank = Math.floor(sq / 10) - 2;
            if ((T > 0 && startRank === 1) || (T < 0 && startRank === 6)) {
              if (B[sq + 2 * d] === 0) ms.push(sq | ((sq + 2 * d) << 7));
            }
          }
        }
        for (const dd of [d - 1, d + 1]) {
          const oo = sq + dd;
          if (B[oo] === 9) continue;
          if (B[oo] !== 0 && (B[oo]! > 0) !== (T > 0)) {
            const rankIdx = Math.floor(oo / 10) - 2;
            if (rankIdx === 7 || rankIdx === 0) {
              for (const pr of [5, 4, 3, 2]) ms.push(sq | (oo << 7) | (pr << 14));
            } else {
              ms.push(sq | (oo << 7));
            }
          } else if (oo === this.E) {
            ms.push(sq | (oo << 7));
          }
        }
      } else if (t === 2) {
        for (const dd of KN) {
          const o = sq + dd;
          if (B[o] === 9) continue;
          if (B[o] === 0) {
            if (!caps) ms.push(sq | (o << 7));
          } else if ((B[o]! > 0) !== (T > 0)) {
            ms.push(sq | (o << 7));
          }
        }
      } else if (t === 3 || t === 4 || t === 5) {
        const ds = t === 3 ? BD : t === 4 ? RD : KI;
        for (const dd of ds) {
          let o = sq + dd;
          while (B[o] === 0) {
            if (!caps) ms.push(sq | (o << 7));
            o += dd;
          }
          if (B[o] !== 9 && (B[o]! > 0) !== (T > 0)) ms.push(sq | (o << 7));
        }
      } else {
        for (const dd of KI) {
          const o = sq + dd;
          if (B[o] === 9) continue;
          if (B[o] === 0) {
            if (!caps) ms.push(sq | (o << 7));
          } else if ((B[o]! > 0) !== (T > 0)) {
            ms.push(sq | (o << 7));
          }
        }
        if (!caps) {
          if (T > 0 && sq === 25) {
            if (
              this.C & 1 &&
              B[26] === 0 &&
              B[27] === 0 &&
              !this.atk(25, -1) &&
              !this.atk(26, -1) &&
              !this.atk(27, -1)
            )
              ms.push(25 | (27 << 7));
            if (
              this.C & 2 &&
              B[24] === 0 &&
              B[23] === 0 &&
              B[22] === 0 &&
              !this.atk(25, -1) &&
              !this.atk(24, -1) &&
              !this.atk(23, -1)
            )
              ms.push(25 | (23 << 7));
          }
          if (T < 0 && sq === 95) {
            if (
              this.C & 4 &&
              B[96] === 0 &&
              B[97] === 0 &&
              !this.atk(95, 1) &&
              !this.atk(96, 1) &&
              !this.atk(97, 1)
            )
              ms.push(95 | (97 << 7));
            if (
              this.C & 8 &&
              B[94] === 0 &&
              B[93] === 0 &&
              B[92] === 0 &&
              !this.atk(95, 1) &&
              !this.atk(94, 1) &&
              !this.atk(93, 1)
            )
              ms.push(95 | (93 << 7));
          }
        }
      }
    }
    return ms;
  }

  mk(m: number): void {
    const B = this.B;
    const f = m & 127;
    const o = (m >> 7) & 127;
    const pr = (m >> 14) & 7;
    const p = B[f]!;
    let cap = B[o]!;
    let cs = o;
    if (cap === 0 && Math.abs(p) === 1 && (Math.abs(o - f) === 9 || Math.abs(o - f) === 11)) {
      cs = o - 10 * this.T;
      cap = B[cs]!;
    }
    this.U.push({ m, cap, cs, c: this.C, e: this.E, h: this.H });
    let h = this.H ^ ZP[pi(p)]![f]!;
    const np = pr ? pr * this.T : p;
    h ^= ZP[pi(np)]![o]!;
    if (cap) h ^= ZP[pi(cap)]![cs]!;
    if (Math.abs(p) === 6 && Math.abs(o - f) === 2) {
      let rf = o > f ? 28 : 21;
      let rt = o > f ? 26 : 24;
      if (this.T < 0) {
        rf += 70;
        rt += 70;
      }
      h ^= ZP[pi(B[rf]!)]![rf]!;
      h ^= ZP[pi(B[rf]!)]![rt]!;
      B[rt] = B[rf]!;
      B[rf] = 0;
    }
    if (this.E) h ^= ZE[this.E % 10 - 1]!;
    this.E = 0;
    if (Math.abs(p) === 1 && Math.abs(o - f) === 20) this.E = f + 10 * this.T;
    if (this.E) h ^= ZE[this.E % 10 - 1]!;
    h ^= ZC[this.C]!;
    this.C &= CC[f]!;
    this.C &= CC[o]!;
    h ^= ZC[this.C]!;
    h ^= ZT;
    this.H = h;
    B[f] = 0;
    B[o] = np;
    if (cs !== o) B[cs] = 0;
    this.T = -this.T;
  }

  un(): void {
    const u = this.U.pop();
    if (!u) return;
    this.C = u.c;
    this.E = u.e;
    this.H = u.h;
    const m = u.m;
    const f = m & 127;
    const o = (m >> 7) & 127;
    const pr = (m >> 14) & 7;
    this.T = -this.T;
    const p = pr ? this.T : this.B[o]!;
    this.B[f] = p;
    this.B[o] = 0;
    if (u.cap) this.B[u.cs] = u.cap;
    if (Math.abs(p) === 6 && Math.abs(o - f) === 2) {
      let rf = o > f ? 28 : 21;
      let rt = o > f ? 26 : 24;
      if (this.T < 0) {
        rf += 70;
        rt += 70;
      }
      this.B[rf] = this.B[rt]!;
      this.B[rt] = 0;
    }
  }

  /** Static evaluation, relative to the side to move. */
  ev(): number {
    const B = this.B;
    let s = 0;
    let ph = 0;
    let wb = 0;
    let bb = 0;
    let wk = 0;
    let bk = 0;
    const wpf = new Array<number>(8).fill(0);
    const bpf = new Array<number>(8).fill(0);
    const wp: number[] = [];
    const bp: number[] = [];
    for (let sq = 0; sq < 120; sq += 1) {
      const p = B[sq]!;
      if (p === 0 || p === 9) continue;
      const t = Math.abs(p);
      if (p > 0) {
        s += VAL[t]!;
        if (t === 6) {
          wk = sq;
        } else {
          s += PST[t]![sq]!;
          if (t === 3) wb += 1;
          if (t === 1) {
            wpf[sq % 10 - 1] = (wpf[sq % 10 - 1] ?? 0) + 1;
            wp.push(sq);
          }
        }
      } else {
        s -= VAL[t]!;
        if (t === 6) {
          bk = sq;
        } else {
          s -= PST[t]![FLIP[sq]!]!;
          if (t === 3) bb += 1;
          if (t === 1) {
            bpf[sq % 10 - 1] = (bpf[sq % 10 - 1] ?? 0) + 1;
            bp.push(sq);
          }
        }
      }
      if (t === 2 || t === 3) ph += 1;
      else if (t === 4) ph += 2;
      else if (t === 5) ph += 4;
    }
    const mg = ph < 24 ? ph : 24;
    s += Math.floor((PST[6]![wk]! * mg + PKE[wk]! * (24 - mg)) / 24);
    s -= Math.floor((PST[6]![FLIP[bk]!]! * mg + PKE[FLIP[bk]!]! * (24 - mg)) / 24);
    if (wb >= 2) s += 50;
    if (bb >= 2) s -= 50;
    for (let f = 0; f < 8; f += 1) {
      const w = wpf[f] ?? 0;
      const b = bpf[f] ?? 0;
      if (w > 1) s -= 8 * (w - 1);
      if (b > 1) s += 8 * (b - 1);
      if (w && (f === 0 || !wpf[f - 1]) && (f === 7 || !wpf[f + 1])) s -= 8 * w;
      if (b && (f === 0 || !bpf[f - 1]) && (f === 7 || !bpf[f + 1])) s += 8 * b;
    }
    for (const sq of wp) {
      const f = sq % 10 - 1;
      const r = Math.floor(sq / 10) - 2;
      let passed = 1;
      for (const bs of bp) {
        if (Math.abs((bs % 10) - 1 - f) <= 1 && Math.floor(bs / 10) - 2 > r) {
          passed = 0;
          break;
        }
      }
      if (passed) s += PAS[r]!;
    }
    for (const sq of bp) {
      const f = sq % 10 - 1;
      const r = Math.floor(sq / 10) - 2;
      let passed = 1;
      for (const ws of wp) {
        if (Math.abs((ws % 10) - 1 - f) <= 1 && Math.floor(ws / 10) - 2 < r) {
          passed = 0;
          break;
        }
      }
      if (passed) s -= PAS[7 - r]!;
    }
    return s * this.T;
  }

  order(ms: number[], ttm: number, ply: number): void {
    const B = this.B;
    const score = (m: number): number => {
      if (m === ttm) return 1_000_000;
      const f = m & 127;
      const o = (m >> 7) & 127;
      let cap = B[o]!;
      if (cap === 0 && Math.abs(B[f]!) === 1 && (Math.abs(o - f) === 9 || Math.abs(o - f) === 11)) {
        cap = -this.T;
      }
      if (cap) return 10_000 + 10 * VAL[Math.abs(cap)]! - VAL[Math.abs(B[f]!)]!;
      if (ply < 64) {
        if (m === this.KIL[ply]![0]) return 9_000;
        if (m === this.KIL[ply]![1]) return 8_000;
      }
      return this.HIS[pi(B[f]!)]![o]!;
    };
    ms.sort((a, b) => score(b) - score(a));
  }

  qs(a: number, b: number): number {
    this.N += 1;
    if (this.N >= this.BUD) throw new BudgetOut();
    const inchk = this.chk(this.T);
    if (!inchk) {
      const st = this.ev();
      if (st >= b) return b;
      if (st > a) a = st;
    }
    const ms = inchk ? this.gen(false) : this.gen(true);
    this.order(ms, 0, 0);
    let legal = 0;
    for (const m of ms) {
      this.mk(m);
      if (this.chk(-this.T)) {
        this.un();
        continue;
      }
      legal += 1;
      const s = -this.qs(-b, -a);
      this.un();
      if (s >= b) return b;
      if (s > a) a = s;
    }
    if (inchk && !legal) return -MATE;
    return a;
  }

  nonpawn(): number {
    for (let sq = 0; sq < 120; sq += 1) {
      const p = this.B[sq]!;
      if (p !== 0 && p !== 9 && (p > 0) === (this.T > 0)) {
        const t = Math.abs(p);
        if (t !== 1 && t !== 6) return 1;
      }
    }
    return 0;
  }

  mkn(): void {
    this.U.push({ m: 0, cap: 0, cs: 0, c: this.C, e: this.E, h: this.H });
    let h = this.H;
    if (this.E) h ^= ZE[this.E % 10 - 1]!;
    this.E = 0;
    h ^= ZT;
    this.H = h;
    this.T = -this.T;
  }

  unn(): void {
    const u = this.U.pop();
    if (!u) return;
    this.C = u.c;
    this.E = u.e;
    this.H = u.h;
    this.T = -this.T;
  }

  ab(d: number, a: number, b: number, ply: number): number {
    this.N += 1;
    if (this.N >= this.BUD) throw new BudgetOut();
    if (d <= 0) return this.qs(a, b);
    const e = this.TT.get(this.H);
    if (e && e[0] >= d) {
      if (e[1] === 0) return e[2];
      if (e[1] === 1 && e[2] >= b) return e[2];
      if (e[1] === 2 && e[2] <= a) return e[2];
    }
    const inchk = this.chk(this.T);
    if (d >= 3 && !inchk && this.nonpawn()) {
      this.mkn();
      const s = -this.ab(d - 4, -b, -b + 1, ply + 1);
      this.unn();
      if (s >= b) return b;
    }
    const ms = this.gen(false);
    this.order(ms, e ? e[3] : 0, ply);
    let best = -INF;
    let bestm = 0;
    const ao = a;
    for (const m of ms) {
      this.mk(m);
      if (this.chk(-this.T)) {
        this.un();
        continue;
      }
      const s = -this.ab(d - 1, -b, -a, ply + 1);
      this.un();
      if (s >= b) {
        if (this.B[(m >> 7) & 127] === 0 && ply < 64) {
          const kil = this.KIL[ply]!;
          if (kil[0] !== m) {
            kil[1] = kil[0]!;
            kil[0] = m;
          }
          const hisRow = this.HIS[pi(this.B[m & 127]!)]!;
          const hisTo = (m >> 7) & 127;
          hisRow[hisTo] = (hisRow[hisTo] ?? 0) + d * d;
        }
        this.TT.set(this.H, [d, 1, s, m]);
        return b;
      }
      if (s > best) {
        best = s;
        bestm = m;
        if (s > a) a = s;
      }
    }
    if (best === -INF) return inchk ? -MATE + ply : 0;
    this.TT.set(this.H, [d, best > ao ? 0 : 2, best, bestm]);
    return best;
  }

  root(d: number): { score: number; move: number } {
    const ms = this.gen(false);
    const e = this.TT.get(this.H);
    this.order(ms, e ? e[3] : 0, 0);
    let best = -INF;
    let bestm = 0;
    let a = -INF;
    for (const m of ms) {
      this.mk(m);
      if (this.chk(-this.T)) {
        this.un();
        continue;
      }
      const s = -this.ab(d - 1, -INF, -a, 1);
      this.un();
      if (s > best) {
        best = s;
        bestm = m;
      }
      if (s > a) a = s;
    }
    return { score: best, move: bestm };
  }

  /** Iterative-deepening search under a node budget; returns a move int. */
  search(budget: number): number {
    this.U = [];
    this.BUD = budget;
    this.N = 0;
    let best = 0;
    try {
      for (let d = 1; d < 64; d += 1) {
        const { move } = this.root(d);
        if (move) best = move;
        if (this.N >= this.BUD) break;
      }
    } catch (err) {
      if (!(err instanceof BudgetOut)) throw err;
    }
    if (!best) {
      for (const m of this.gen(false)) {
        this.mk(m);
        if (!this.chk(-this.T)) {
          best = m;
          this.un();
          break;
        }
        this.un();
      }
    }
    return best;
  }
}

/* --------------------------- FEN / UCI glue --------------------------- */

export function sqToAlg(sq: number): string {
  return `${"abcdefgh"[sq % 10 - 1] ?? "?"}${Math.floor(sq / 10) - 1}`;
}

export function moveToUci(m: number): string {
  const f = m & 127;
  const o = (m >> 7) & 127;
  const pr = (m >> 14) & 7;
  let s = sqToAlg(f) + sqToAlg(o);
  if (pr) s += "nbrq"[pr - 2];
  return s;
}

export interface LegalMove {
  from: string;
  to: string;
  promotion: "q" | "r" | "b" | "n" | null;
  uci: string;
}

function toLegal(m: number): LegalMove {
  const pr = (m >> 14) & 7;
  return {
    from: sqToAlg(m & 127),
    to: sqToAlg((m >> 7) & 127),
    promotion: pr ? (("nbrq"[pr - 2] as LegalMove["promotion"]) ?? null) : null,
    uci: moveToUci(m),
  };
}

/** All fully legal moves for the side to move in `fen`. */
export function legalMoves(fen: string): LegalMove[] {
  const eng = new Engine();
  eng.setup(fen);
  const out: LegalMove[] = [];
  for (const m of eng.gen(false)) {
    eng.mk(m);
    if (!eng.chk(-eng.T)) out.push(toLegal(m));
    eng.un();
  }
  return out;
}

/** Is the given colour's king attacked in `fen`? color: 1 white, -1 black. */
export function kingAttacked(fen: string, color: 1 | -1): boolean {
  const eng = new Engine();
  eng.setup(fen);
  return eng.chk(color) === 1;
}

export function sideToMove(fen: string): "w" | "b" {
  return fen.split(/\s+/)[1] === "b" ? "b" : "w";
}

/** Repetition key: placement + side + castling + en passant. */
export function positionKey(fen: string): string {
  return fen.split(/\s+/).slice(0, 4).join(" ");
}

function serialize(eng: Engine, halfmove: number, fullmove: number): string {
  const rows: string[] = [];
  for (let r = 7; r >= 0; r -= 1) {
    let row = "";
    let empty = 0;
    for (let f = 0; f < 8; f += 1) {
      const p = eng.B[21 + f + r * 10]!;
      if (p === 0) {
        empty += 1;
      } else {
        if (empty) {
          row += String(empty);
          empty = 0;
        }
        const ch = "PNBRQK"[Math.abs(p) - 1] ?? "?";
        row += p > 0 ? ch : ch.toLowerCase();
      }
    }
    if (empty) row += String(empty);
    rows.push(row);
  }
  let castling = "";
  if (eng.C & 1) castling += "K";
  if (eng.C & 2) castling += "Q";
  if (eng.C & 4) castling += "k";
  if (eng.C & 8) castling += "q";
  const ep = eng.E ? sqToAlg(eng.E) : "-";
  return `${rows.join("/")} ${eng.T > 0 ? "w" : "b"} ${castling || "-"} ${ep} ${halfmove} ${fullmove}`;
}

/**
 * Apply a UCI move to a FEN, returning the new FEN, or null when the move
 * is not legal in the position.
 */
export function applyMove(fen: string, uci: string): string | null {
  const eng = new Engine();
  eng.setup(fen);
  const parts = fen.split(/\s+/);
  const prevHalf = Number(parts[4] ?? 0) || 0;
  const prevFull = Number(parts[5] ?? 1) || 1;
  let chosen = 0;
  for (const m of eng.gen(false)) {
    if (moveToUci(m) !== uci) continue;
    eng.mk(m);
    const legal = !eng.chk(-eng.T);
    eng.un();
    if (legal) {
      chosen = m;
      break;
    }
  }
  if (!chosen) return null;
  const f = chosen & 127;
  const o = (chosen >> 7) & 127;
  const piece = eng.B[f]!;
  const isCapture =
    eng.B[o] !== 0 ||
    (Math.abs(piece) === 1 && (Math.abs(o - f) === 9 || Math.abs(o - f) === 11));
  const wasBlack = eng.T < 0;
  eng.mk(chosen);
  const half = Math.abs(piece) === 1 || isCapture ? 0 : prevHalf + 1;
  const full = wasBlack ? prevFull + 1 : prevFull;
  return serialize(eng, half, full);
}

/** Lia picks a move for the side to move in `fen` under a node budget. */
export function chooseChessMove(
  fen: string,
  difficulty: Difficulty,
): { uci: string; nodes: number } | null {
  const eng = new Engine();
  eng.setup(fen);
  const m = eng.search(NODE_BUDGET[difficulty]);
  if (!m) return null;
  return { uci: moveToUci(m), nodes: eng.N };
}

/* --------------------------- game-end rules --------------------------- */

/** Only kings, or king + one minor against a bare king, or same-colour bishops. */
export function insufficientMaterial(fen: string): boolean {
  const placement = fen.split(/\s+/)[0] ?? "";
  const minors: Array<{ type: string; color: string; sqColor: number }> = [];
  let r = 7;
  let fl = 0;
  for (const ch of placement) {
    if (ch === "/") {
      r -= 1;
      fl = 0;
    } else if (ch >= "0" && ch <= "9") {
      fl += Number(ch);
    } else {
      const t = ch.toUpperCase();
      if (t === "P" || t === "R" || t === "Q") return false;
      if (t === "B" || t === "N") {
        minors.push({
          type: t,
          color: ch === t ? "w" : "b",
          sqColor: (fl + r) % 2,
        });
      }
      fl += 1;
    }
  }
  if (minors.length <= 1) return true;
  if (
    minors.every((m) => m.type === "B") &&
    minors.every((m) => m.sqColor === minors[0]!.sqColor)
  ) {
    return true;
  }
  return false;
}

export type ChessEnd =
  | { kind: "checkmate"; winnerColor: "w" | "b" }
  | { kind: "stalemate" }
  | { kind: "draw"; reason: "fifty" | "threefold" | "material" };

/**
 * Decide whether the game is over in `fen`. `repetitions` is how many times
 * the current position (by positionKey) has occurred in the game, including
 * this one.
 */
export function gameEnd(fen: string, repetitions: number): ChessEnd | null {
  const moves = legalMoves(fen);
  const turn = sideToMove(fen);
  if (moves.length === 0) {
    if (kingAttacked(fen, turn === "w" ? 1 : -1)) {
      return { kind: "checkmate", winnerColor: turn === "w" ? "b" : "w" };
    }
    return { kind: "stalemate" };
  }
  const half = Number(fen.split(/\s+/)[4] ?? 0) || 0;
  if (half >= 100) return { kind: "draw", reason: "fifty" };
  if (repetitions >= 3) return { kind: "draw", reason: "threefold" };
  if (insufficientMaterial(fen)) return { kind: "draw", reason: "material" };
  return null;
}
