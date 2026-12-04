// Hex （六角棋） rules + Lia's move-choosing logic.
//
// Board: 11x11 rhombus of hexagonal cells, stored as number[121],
// row-major (index = y * 11 + x). Values are player identity, exactly
// like the Gomoku module: 0 = empty, 1 = user, 2 = Lia. Who holds which
// colour is tracked on the game row (`blackPlayer`): the dark colour
// moves first and connects the TOP and BOTTOM edges; the light colour
// connects the LEFT and RIGHT edges. There are no draws in Hex — a full
// board always has exactly one connection.
//
// Neighbour offsets for rows that slant down-right (each row is shifted
// half a cell right of the one above): (±1, 0), (0, ±1), (+1, -1),
// (-1, +1).
//
// The swap rule (换手规则）: after the first stone is placed, the second
// player may swap — the stone changes owner and the colours exchange
// hands. Lia decides with the same connection heuristic she plays with:
// an opening stone is worth stealing when her shortest-connection cost
// with it (counting the reply she would get) beats playing second.
//
// Lia's play is built on the connection-cost heuristic: the cost of a
// colour is the minimum number of additional stones it needs to connect
// its two edges (Dijkstra over cells: own stone 0, empty 1, opponent
// blocked). Easy plays greedily on that cost; normal adds the opponent's
// cost into the balance. Hard plays without restraint: it scores the
// board with a virtual-connection cost (bridges — two stones with both
// shared neighbours empty — count as nearly connected, so she builds
// them and breaks the user's), then searches three plies deep
// (her move, the user's strongest reply, her strongest counter) over
// the best candidates, under a hard time guard.

export const HEX_SIZE = 11;
export const HEX_USER = 1;
export const HEX_LIA = 2;

export type HexDifficulty = "easy" | "normal" | "hard";
export type HexPoint = { x: number; y: number };

const N = HEX_SIZE;
const CELLS = N * N;

export function hexEmptyBoard(): number[] {
  return new Array<number>(CELLS).fill(0);
}

export function hexIdx(x: number, y: number): number {
  return y * N + x;
}

function inBounds(x: number, y: number): boolean {
  return x >= 0 && x < N && y >= 0 && y < N;
}

const NEIGHBORS: ReadonlyArray<readonly [number, number]> = [
  [1, 0],
  [-1, 0],
  [0, 1],
  [0, -1],
  [1, -1],
  [-1, 1],
];

/** The colour (1 = dark, 2 = light) a player identity holds this game. */
export function hexColorOf(
  player: 1 | 2,
  blackPlayer: "user" | "lia",
): 1 | 2 {
  const darkIdentity = blackPlayer === "user" ? HEX_USER : HEX_LIA;
  return player === darkIdentity ? 1 : 2;
}

function other(player: 1 | 2): 1 | 2 {
  return player === HEX_USER ? HEX_LIA : HEX_USER;
}

/**
 * Dijkstra connection cost for `player`: the fewest extra stones needed
 * to join their two edges. Own stones cost 0 to enter, empty cells 1,
 * opponent stones are impassable. 0 means already connected; Infinity
 * means it can never happen (the opponent got there first).
 */
export function hexConnectionCost(
  board: number[],
  player: 1 | 2,
  blackPlayer: "user" | "lia",
): number {
  const color = hexColorOf(player, blackPlayer);
  const dark = color === 1; // dark connects top (y=0) to bottom (y=N-1)
  const dist = new Array<number>(CELLS).fill(Infinity);
  // Simple Dijkstra with a linear-scan frontier — 121 cells, plenty fast.
  const done = new Array<boolean>(CELLS).fill(false);
  const enterCost = (i: number): number => {
    const v = board[i] ?? 0;
    if (v === player) return 0;
    if (v === 0) return 1;
    return Infinity;
  };
  for (let i = 0; i < N; i += 1) {
    const start = dark ? hexIdx(i, 0) : hexIdx(0, i);
    const c = enterCost(start);
    if (c < dist[start]!) dist[start] = c;
  }
  for (;;) {
    let u = -1;
    let best = Infinity;
    for (let i = 0; i < CELLS; i += 1) {
      if (!done[i] && dist[i]! < best) {
        best = dist[i]!;
        u = i;
      }
    }
    if (u < 0) break;
    done[u] = true;
    const ux = u % N;
    const uy = Math.floor(u / N);
    const isGoal = dark ? uy === N - 1 : ux === N - 1;
    if (isGoal) return best;
    for (const [dx, dy] of NEIGHBORS) {
      const vx = ux + dx;
      const vy = uy + dy;
      if (!inBounds(vx, vy)) continue;
      const v = hexIdx(vx, vy);
      if (done[v]) continue;
      const c = enterCost(v);
      if (c === Infinity) continue;
      const nd = best + c;
      if (nd < dist[v]!) dist[v] = nd;
    }
  }
  return Infinity;
}

/* ---------------- hard: virtual-connection cost ---------------- */

// Bridge patterns: a partner stone at (dx, dy) whose two shared
// neighbours (ax, ay) and (bx, by) are both empty forms a bridge with
// the stone at the origin — a virtual connection the opponent cannot
// sever with a single stone.
const BRIDGES: ReadonlyArray<
  readonly [number, number, number, number, number, number]
> = [
  [1, 1, 1, 0, 0, 1],
  [2, -1, 1, 0, 1, -1],
  [1, -2, 0, -1, 1, -1],
  [-1, -1, -1, 0, 0, -1],
  [-2, 1, -1, 0, -1, 1],
  [-1, 2, 0, 1, -1, 1],
];

/**
 * Virtual-connection cost for `player`, in doubled units: entering an
 * own stone costs 0, an empty cell 2, and crossing a bridge (or the
 * matching bridge-to-edge pattern) costs 1 — half a stone, because the
 * connection survives one enemy stone and completes with one of ours.
 * 0 still means connected; Infinity means impossible. This is the
 * "two-distance" style metric strong Hex programs are built on: it
 * rewards robust connections, not just short ones.
 */
export function hexVirtualCost(
  board: number[],
  player: 1 | 2,
  blackPlayer: "user" | "lia",
): number {
  const color = hexColorOf(player, blackPlayer);
  const dark = color === 1; // dark connects top (y=0) to bottom (y=N-1)
  const SRC = CELLS;
  const DST = CELLS + 1;
  const dist = new Array<number>(CELLS + 2).fill(Infinity);
  const done = new Array<boolean>(CELLS + 2).fill(false);
  const enter2 = (i: number): number => {
    const v = board[i] ?? 0;
    if (v === player) return 0;
    if (v === 0) return 2;
    return Infinity;
  };
  // Bridge partners of each own stone (both shared neighbours empty).
  const partners = new Map<number, number[]>();
  for (let i = 0; i < CELLS; i += 1) {
    if (board[i] !== player) continue;
    const x = i % N;
    const y = Math.floor(i / N);
    for (const [dx, dy, ax, ay, bx, by] of BRIDGES) {
      const px = x + dx;
      const py = y + dy;
      if (!inBounds(px, py)) continue;
      const p = hexIdx(px, py);
      if (board[p] !== player) continue;
      const axx = x + ax;
      const ayy = y + ay;
      const bxx = x + bx;
      const byy = y + by;
      if (!inBounds(axx, ayy) || !inBounds(bxx, byy)) continue;
      if (board[hexIdx(axx, ayy)] === 0 && board[hexIdx(bxx, byy)] === 0) {
        const arr = partners.get(i) ?? [];
        arr.push(p);
        partners.set(i, arr);
      }
    }
  }
  dist[SRC] = 0;
  for (;;) {
    let u = -1;
    let best = Infinity;
    for (let i = 0; i < CELLS + 2; i += 1) {
      if (!done[i] && dist[i]! < best) {
        best = dist[i]!;
        u = i;
      }
    }
    if (u < 0) break;
    if (u === DST) return best;
    done[u] = true;
    const relax = (v: number, w: number) => {
      if (done[v] || w === Infinity) return;
      const nd = best + w;
      if (nd < dist[v]!) dist[v] = nd;
    };
    if (u === SRC) {
      for (let i = 0; i < N; i += 1) {
        const c = dark ? hexIdx(i, 0) : hexIdx(0, i);
        relax(c, enter2(c));
      }
      // Bridge-to-start-edge: an own stone one step off the edge whose
      // two edge-side neighbours are both empty is virtually home.
      for (let i = 0; i < CELLS; i += 1) {
        if (board[i] !== player) continue;
        const x = i % N;
        const y = Math.floor(i / N);
        if (
          dark &&
          y === 1 &&
          x + 1 < N &&
          board[hexIdx(x, 0)] === 0 &&
          board[hexIdx(x + 1, 0)] === 0
        ) {
          relax(i, 1);
        }
        if (
          !dark &&
          x === 1 &&
          y + 1 < N &&
          board[hexIdx(0, y)] === 0 &&
          board[hexIdx(0, y + 1)] === 0
        ) {
          relax(i, 1);
        }
      }
      continue;
    }
    if (u === DST) continue;
    const ux = u % N;
    const uy = Math.floor(u / N);
    if (dark ? uy === N - 1 : ux === N - 1) relax(DST, 0);
    // Bridge-to-far-edge, mirroring the start-edge pattern (own stones
    // only — an empty cell still has to pay full price for the last step).
    if (
      board[u] === player &&
      dark &&
      uy === N - 2 &&
      ux - 1 >= 0 &&
      board[hexIdx(ux, N - 1)] === 0 &&
      board[hexIdx(ux - 1, N - 1)] === 0
    ) {
      relax(DST, 1);
    }
    if (
      board[u] === player &&
      !dark &&
      ux === N - 2 &&
      uy - 1 >= 0 &&
      board[hexIdx(N - 1, uy)] === 0 &&
      board[hexIdx(N - 1, uy - 1)] === 0
    ) {
      relax(DST, 1);
    }
    for (const [dx, dy] of NEIGHBORS) {
      const vx = ux + dx;
      const vy = uy + dy;
      if (!inBounds(vx, vy)) continue;
      const v = hexIdx(vx, vy);
      relax(v, enter2(v));
    }
    const ps = partners.get(u);
    if (ps) {
      for (const p of ps) relax(p, 1);
    }
  }
  return Infinity;
}

/**
 * If `player` has connected their edges, return the cells of one winning
 * path (their own stones, edge to edge); otherwise null.
 */
export function hexWinPath(
  board: number[],
  player: 1 | 2,
  blackPlayer: "user" | "lia",
): HexPoint[] | null {
  const color = hexColorOf(player, blackPlayer);
  const dark = color === 1;
  const parent = new Map<number, number>();
  const seen = new Set<number>();
  const queue: number[] = [];
  for (let i = 0; i < N; i += 1) {
    const start = dark ? hexIdx(i, 0) : hexIdx(0, i);
    if (board[start] === player && !seen.has(start)) {
      seen.add(start);
      queue.push(start);
    }
  }
  let goal = -1;
  while (queue.length > 0) {
    const u = queue.shift()!;
    const ux = u % N;
    const uy = Math.floor(u / N);
    if (dark ? uy === N - 1 : ux === N - 1) {
      goal = u;
      break;
    }
    for (const [dx, dy] of NEIGHBORS) {
      const vx = ux + dx;
      const vy = uy + dy;
      if (!inBounds(vx, vy)) continue;
      const v = hexIdx(vx, vy);
      if (seen.has(v) || board[v] !== player) continue;
      seen.add(v);
      parent.set(v, u);
      queue.push(v);
    }
  }
  if (goal < 0) return null;
  const path: HexPoint[] = [];
  let cur: number | undefined = goal;
  while (cur !== undefined) {
    path.push({ x: cur % N, y: Math.floor(cur / N) });
    cur = parent.get(cur);
  }
  return path;
}

/** Winner identity if either side has connected, else null. */
export function hexWinner(
  board: number[],
  blackPlayer: "user" | "lia",
): { winner: 1 | 2; path: HexPoint[] } | null {
  for (const p of [HEX_USER, HEX_LIA] as const) {
    const path = hexWinPath(board, p, blackPlayer);
    if (path) return { winner: p, path };
  }
  return null;
}

/** Position value from Lia's perspective: her cost vs the user's cost. */
function evaluateFor(
  board: number[],
  player: 1 | 2,
  blackPlayer: "user" | "lia",
): number {
  const mine = hexConnectionCost(board, player, blackPlayer);
  const theirs = hexConnectionCost(board, other(player), blackPlayer);
  if (mine === 0) return 1_000_000;
  if (theirs === 0) return -1_000_000;
  if (mine === Infinity && theirs === Infinity) return 0;
  if (mine === Infinity) return -500_000;
  if (theirs === Infinity) return 500_000;
  // Lower own cost is good; higher opponent cost is good. Distance to the
  // edges matters too: a stone also defends by sitting on short routes,
  // which the cost difference already reflects.
  return theirs * 2 - mine * 3;
}

/** Empty cells worth considering: near existing stones, plus Lia's bridgeheads. */
function candidateCells(board: number[]): number[] {
  const set = new Set<number>();
  let anyStone = false;
  for (let i = 0; i < CELLS; i += 1) {
    if ((board[i] ?? 0) === 0) continue;
    anyStone = true;
    const x = i % N;
    const y = Math.floor(i / N);
    for (let dy = -2; dy <= 2; dy += 1) {
      for (let dx = -2; dx <= 2; dx += 1) {
        const cx = x + dx;
        const cy = y + dy;
        if (inBounds(cx, cy) && board[hexIdx(cx, cy)] === 0) {
          set.add(hexIdx(cx, cy));
        }
      }
    }
  }
  if (!anyStone) return [hexIdx(5, 5)];
  return [...set];
}

/* ------------------------- hard-mode search ------------------------- */

const HEX_MATE = 1_000_000;
const HEX_ABORT = Symbol("hex-budget-abort");

/** Hard evaluation from Lia's perspective: virtual cost leads, plain cost breaks structure. */
function evaluateHard(board: number[], blackPlayer: "user" | "lia"): number {
  const pMine = hexConnectionCost(board, HEX_LIA, blackPlayer);
  if (pMine === 0) return HEX_MATE;
  const pTheirs = hexConnectionCost(board, HEX_USER, blackPlayer);
  if (pTheirs === 0) return -HEX_MATE;
  const vMine = hexVirtualCost(board, HEX_LIA, blackPlayer);
  const vTheirs = hexVirtualCost(board, HEX_USER, blackPlayer);
  if (vMine === Infinity && vTheirs === Infinity) return 0;
  if (vMine === Infinity) return -HEX_MATE / 2;
  if (vTheirs === Infinity) return HEX_MATE / 2;
  return (vTheirs - vMine) * 10 + (pTheirs - pMine) * 6;
}

/** Cheap ordering score (virtual costs only) for ranking replies/counters. */
function evaluateHardCheap(
  board: number[],
  blackPlayer: "user" | "lia",
): number {
  const vMine = hexVirtualCost(board, HEX_LIA, blackPlayer);
  if (vMine === 0) return HEX_MATE;
  const vTheirs = hexVirtualCost(board, HEX_USER, blackPlayer);
  if (vTheirs === 0) return -HEX_MATE;
  if (vMine === Infinity && vTheirs === Infinity) return 0;
  if (vMine === Infinity) return -HEX_MATE / 2;
  if (vTheirs === Infinity) return HEX_MATE / 2;
  return (vTheirs - vMine) * 10;
}

/** Every empty cell where `player` would connect outright by playing there. */
function winningCells(
  board: number[],
  player: 1 | 2,
  blackPlayer: "user" | "lia",
): number[] {
  const out: number[] = [];
  const work = [...board];
  for (let i = 0; i < CELLS; i += 1) {
    if (work[i] !== 0) continue;
    work[i] = player;
    if (hexConnectionCost(work, player, blackPlayer) === 0) out.push(i);
    work[i] = 0;
  }
  return out;
}

/**
 * Hard Lia, no restraint: three-ply search (her move → the user's
 * strongest replies → her strongest counters) on the virtual-cost
 * evaluation, with a 1.6s guard that falls back to the best fully
 * searched root move.
 */
function chooseHexMoveHard(
  board: number[],
  blackPlayer: "user" | "lia",
): HexPoint | null {
  const work = [...board];
  const toPoint = (i: number): HexPoint => ({
    x: i % N,
    y: Math.floor(i / N),
  });
  const deadline = Date.now() + 1600;
  let evals = 0;
  const guard = () => {
    evals += 1;
    if ((evals & 63) === 0 && Date.now() > deadline) throw HEX_ABORT;
  };
  const evFull = (b: number[]): number => {
    guard();
    return evaluateHard(b, blackPlayer);
  };
  const evCheap = (b: number[]): number => {
    guard();
    return evaluateHardCheap(b, blackPlayer);
  };

  // Root candidates, enriched with every cell that would block the
  // user's immediate connection when they are one stone away.
  const candSet = new Set(candidateCells(work));
  if (hexConnectionCost(work, HEX_USER, blackPlayer) === 1) {
    for (const c of winningCells(work, HEX_USER, blackPlayer)) {
      candSet.add(c);
    }
  }
  let fallbackCell: number | null = null;
  try {
    const scored = [...candSet].map((c) => {
      work[c] = HEX_LIA;
      const v = evFull(work);
      work[c] = 0;
      return { c, v };
    });
    scored.sort((a, b) => b.v - a.v);
    const top = scored[0];
    if (!top) return null;
    fallbackCell = top.c;
    if (top.v >= HEX_MATE) return toPoint(top.c);

    let bestCell = top.c;
    let bestValue = -Infinity;
    for (const { c } of scored.slice(0, 9)) {
      work[c] = HEX_LIA;
      const replies = candidateCells(work)
        .map((r) => {
          work[r] = HEX_USER;
          const v = evCheap(work);
          work[r] = 0;
          return { r, v };
        })
        .sort((a, b) => a.v - b.v)
        .slice(0, 6);
      let worst = Infinity;
      for (const { r } of replies) {
        work[r] = HEX_USER;
        const counters = candidateCells(work)
          .map((k) => {
            work[k] = HEX_LIA;
            const v = evCheap(work);
            work[k] = 0;
            return { k, v };
          })
          .sort((a, b) => b.v - a.v)
          .slice(0, 5);
        let bestCounter = -Infinity;
        if (counters.length === 0) {
          bestCounter = evFull(work);
        }
        for (const { k } of counters) {
          work[k] = HEX_LIA;
          const v = evFull(work);
          work[k] = 0;
          if (v > bestCounter) bestCounter = v;
        }
        work[r] = 0;
        if (bestCounter < worst) worst = bestCounter;
        // The user only needs one reply this good to spoil the move.
        if (worst <= bestValue) break;
      }
      work[c] = 0;
      const value = worst === Infinity ? -Infinity : worst;
      if (value > bestValue) {
        bestValue = value;
        bestCell = c;
      }
    }
    return toPoint(bestCell);
  } catch (e) {
    if (e !== HEX_ABORT) throw e;
    // Out of time: keep the best root move fully searched so far (or
    // the one-ply best when the very first move ran out of road).
    if (fallbackCell !== null) return toPoint(fallbackCell);
    const first = candSet.values().next().value;
    return first === undefined ? null : toPoint(first);
  }
}

/**
 * Lia chooses her Hex move. Easy: greedy on her own connection cost with
 * a wander streak. Normal: best one-ply balance of both costs. Hard:
 * the unrestrained three-ply virtual-connection search above.
 */
export function chooseHexMove(
  board: number[],
  blackPlayer: "user" | "lia",
  difficulty: HexDifficulty = "normal",
): HexPoint | null {
  const cands = candidateCells(board);
  if (cands.length === 0) return null;
  const work = [...board];
  const toPoint = (i: number): HexPoint => ({ x: i % N, y: Math.floor(i / N) });

  if (difficulty === "easy") {
    let best: number | null = null;
    let bestScore = Infinity;
    for (const c of cands) {
      work[c] = HEX_LIA;
      const cost = hexConnectionCost(work, HEX_LIA, blackPlayer);
      work[c] = 0;
      const score = cost + Math.random() * 1.6;
      if (score < bestScore) {
        bestScore = score;
        best = c;
      }
    }
    return best === null ? null : toPoint(best);
  }

  if (difficulty === "hard") {
    return chooseHexMoveHard(board, blackPlayer);
  }

  // Normal: score every candidate once with the one-ply balance.
  const scored = cands.map((c) => {
    work[c] = HEX_LIA;
    const v = evaluateFor(work, HEX_LIA, blackPlayer);
    work[c] = 0;
    return { c, v };
  });
  scored.sort((a, b) => b.v - a.v);
  const top = scored[0];
  if (!top) return null;
  // Small jitter among near-equals keeps her openings varied.
  const near = scored.filter((s) => s.v >= top.v - 1);
  const pick = near[Math.floor(Math.random() * near.length)] ?? top;
  return toPoint(pick.c);
}

/**
 * Lia, holding the second colour after the user's opening stone, decides
 * whether to invoke the swap rule. She compares positions: keeping the
 * stone (and moving second with it) versus handing it back and playing
 * second against it. Central, well-connected openings are worth taking.
 */
export function liaWantsSwap(
  board: number[],
  blackPlayer: "user" | "lia",
  difficulty: HexDifficulty,
): boolean {
  // `board` holds exactly one stone: the user's opener, with the user
  // holding dark (blackPlayer === "user").
  if (difficulty === "easy") {
    // Easy Lia only covets the dead-centre opening.
    return board[hexIdx(5, 5)] === HEX_USER;
  }
  const stoneIdx = board.findIndex((v) => v === HEX_USER);
  if (stoneIdx < 0) return false;
  const sx = stoneIdx % N;
  const sy = Math.floor(stoneIdx / N);
  const centreDist = Math.abs(sx - 5) + Math.abs(sy - 5);
  if (centreDist > 4) return false; // edge/corner openings aren't worth it

  // Value of the position for the stone's owner, measured with the
  // connection heuristic after the second player's best reply either way.
  const asIs = [...board]; // user keeps the stone; Lia replies as light.
  const reply = chooseHexMove(asIs, blackPlayer, "normal");
  let valueIfKept = -Infinity; // from the user's perspective
  if (reply) {
    asIs[hexIdx(reply.x, reply.y)] = HEX_LIA;
    valueIfKept = -evaluateFor(asIs, HEX_LIA, blackPlayer);
  }
  // If Lia swaps, the stone becomes hers (dark) and the user replies as
  // light on the flipped colour assignment.
  const swapped = [...board];
  swapped[stoneIdx] = HEX_LIA;
  const userReply = (() => {
    // The user's best light reply, judged by Lia's own heuristic mirrored.
    const cands = candidateCells(swapped);
    let bestV = Infinity;
    let bestC: number | null = null;
    for (const c of cands) {
      swapped[c] = HEX_USER;
      const v = evaluateFor(swapped, HEX_LIA, "lia");
      swapped[c] = 0;
      if (v < bestV) {
        bestV = v;
        bestC = c;
      }
    }
    return bestC;
  })();
  let valueIfSwapped = Infinity; // from the user's perspective (lower = worse for user)
  if (userReply !== null) {
    swapped[userReply] = HEX_USER;
    valueIfSwapped = -evaluateFor(swapped, HEX_LIA, "lia");
  }
  // Swap when holding the stone leaves the user clearly better off than
  // facing it. Hard Lia takes even a small edge; normal wants a real one.
  const margin = difficulty === "hard" ? 0 : 2;
  return valueIfKept > valueIfSwapped + margin;
}
