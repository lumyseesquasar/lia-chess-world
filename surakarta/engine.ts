// Surakarta （苏拉卡塔棋） rules + Lia's move-choosing logic.
//
// Board: a 6x6 lattice of points joined by straight lines, with loop
// arcs at the corners connecting neighbouring lines. Stored as
// number[36], row-major (index = y * 6 + x), row 0 at the top. Values
// are COLOURS, not identities: 0 = empty, 1 = the first player's colour
// (starts on the two top rows), 2 = the second player's colour (starts
// on the two bottom rows). The game row's `blackPlayer` says which
// identity holds colour 1. Colour 1 moves first; turns alternate, so the
// side to move follows from the move count.
//
// Movement: a piece slides one step along a line to an empty adjacent
// point. Capture: a piece travels along the lines — any distance,
// turning corners as the lines do — and lands on an enemy piece, but
// only if the path goes around at least one loop arc and every point it
// passes through is empty. Captures are not compulsory. A side with no
// legal move at the start of its turn loses (there is no passing), as
// does a side whose pieces are all captured. Threefold repetition of a
// position is a draw, matching the other modules.
//
// The loop arcs join these point pairs (they are the ONLY way to change
// "lanes" between the outer/inner tracks at a corner):
//   outer: (1,0)-(0,1), (4,0)-(5,1), (5,4)-(4,5), (0,4)-(1,5)
//   inner: (2,1)-(1,2), (3,1)-(4,2), (4,3)-(3,4), (1,3)-(2,4)
//
// Lia plays minimax with alpha-beta pruning; difficulty is search depth
// plus a node budget, the same tiers as the chess module. Hard plays
// without restraint: iterative deepening up to seven plies under a hard
// 1.5s deadline (checked every 256 nodes, so a single move stays well
// inside ~2s even on a slow CPU — the opening full board is the worst
// case), a richer capture evaluation (pieces the enemy can take next
// move count double, loop-gate squares are worth holding), and a
// tightly capped capture-only quiescence search at the leaves so long
// loop captures are never judged half-seen without letting the
// quiescence eat the main search (an uncapped one once spent 97% of
// the opening budget and the main search never finished depth three).

export type SuraDifficulty = "easy" | "normal" | "hard";

export const SURA_SIZE = 6;
const CELLS = SURA_SIZE * SURA_SIZE;

export const SURA_DEPTH: Record<SuraDifficulty, number> = {
  easy: 2,
  normal: 3,
  hard: 7,
};
export const SURA_NODE_BUDGET: Record<SuraDifficulty, number> = {
  easy: 5_000,
  normal: 25_000,
  // Backstop only: the 1.5s wall-clock deadline binds long before this.
  hard: 3_000_000,
};

export interface SuraMove {
  from: string;
  to: string;
  uci: string;
  capture: boolean;
}

const FILES = "abcdef";

export function suraIdx(x: number, y: number): number {
  return y * SURA_SIZE + x;
}
function sqName(x: number, y: number): string {
  return `${FILES[x] ?? "?"}${SURA_SIZE - y}`;
}

/* --------------------------- track graph --------------------------- */

interface Edge {
  to: number;
  loop: boolean;
}

const ADJ: Edge[][] = (() => {
  const adj: Edge[][] = Array.from({ length: CELLS }, () => []);
  const add = (a: number, b: number, loop: boolean) => {
    adj[a]!.push({ to: b, loop });
    adj[b]!.push({ to: a, loop });
  };
  for (let y = 0; y < SURA_SIZE; y += 1) {
    for (let x = 0; x < SURA_SIZE; x += 1) {
      if (x + 1 < SURA_SIZE) add(suraIdx(x, y), suraIdx(x + 1, y), false);
      if (y + 1 < SURA_SIZE) add(suraIdx(x, y), suraIdx(x, y + 1), false);
    }
  }
  const LOOPS: Array<readonly [number, number, number, number]> = [
    [1, 0, 0, 1],
    [4, 0, 5, 1],
    [5, 4, 4, 5],
    [0, 4, 1, 5],
    [2, 1, 1, 2],
    [3, 1, 4, 2],
    [4, 3, 3, 4],
    [1, 3, 2, 4],
  ];
  for (const [x1, y1, x2, y2] of LOOPS) {
    add(suraIdx(x1, y1), suraIdx(x2, y2), true);
  }
  return adj;
})();

/* ----------------------------- position ----------------------------- */

export function suraInitialBoard(): number[] {
  const board = new Array<number>(CELLS).fill(0);
  for (let y = 0; y < SURA_SIZE; y += 1) {
    for (let x = 0; x < SURA_SIZE; x += 1) {
      if (y <= 1) board[suraIdx(x, y)] = 1;
      else if (y >= 4) board[suraIdx(x, y)] = 2;
    }
  }
  return board;
}

export function suraSideToMove(moveCount: number): 1 | 2 {
  return moveCount % 2 === 0 ? 1 : 2;
}

export function suraPositionKey(board: number[], moveCount: number): string {
  return `${board.join("")}|${suraSideToMove(moveCount)}`;
}

export function suraCountPieces(board: number[], color: 1 | 2): number {
  let n = 0;
  for (const v of board) if (v === color) n += 1;
  return n;
}

/* --------------------------- move generation --------------------------- */

interface IdxMove {
  from: number;
  to: number;
  capture: boolean;
}

/**
 * All legal moves for `color`, by cell index. Captures are found by
 * walking the track graph from each piece through empty points; an
 * enemy point reached after traversing at least one loop arc is a
 * capture. (A path never revisits a point — the walk state is
 * (point, wentAroundLoop).)
 *
 * The walk uses module-level scratch buffers (a stamp array instead of
 * a Set for dedupe, a reused visited array and stack): move generation
 * is the search's hot loop and per-call allocation was costing real
 * depth. Generation is never re-entrant — callers finish consuming the
 * scratch before any nested call — and the returned list is a fresh
 * array of fresh move objects, in exactly the order the pushes happen.
 */
const GEN_SEEN = new Int32Array(CELLS * CELLS);
let genSeenStamp = 0;
const GEN_VISITED = new Uint8Array(CELLS * 2);
const GEN_STACK: number[] = [];

function genMovesIdx(board: number[], color: 1 | 2): IdxMove[] {
  const enemy = color === 1 ? 2 : 1;
  const moves: IdxMove[] = [];
  genSeenStamp += 1;
  const stamp = genSeenStamp;
  const push = (from: number, to: number, capture: boolean) => {
    const key = from * CELLS + to;
    if (GEN_SEEN[key] === stamp) return;
    GEN_SEEN[key] = stamp;
    moves.push({ from, to, capture });
  };

  // Walk state is (point, wentAroundLoop) encoded as point * 2 + looped.
  const visited = GEN_VISITED;
  const stack = GEN_STACK;
  for (let from = 0; from < CELLS; from += 1) {
    if (board[from] !== color) continue;
    // Quiet steps: one edge to an empty point.
    for (const e of ADJ[from]!) {
      if ((board[e.to] ?? 0) === 0) push(from, e.to, false);
    }
    // Captures: walk through empty points, remembering loop traversal.
    visited.fill(0);
    stack.length = 0;
    visited[from * 2] = 1;
    stack.push(from * 2);
    while (stack.length > 0) {
      const state = stack.pop()!;
      const at = Math.floor(state / 2);
      const looped = state % 2 === 1;
      for (const e of ADJ[at]!) {
        const target = board[e.to] ?? 0;
        const nowLooped = looped || e.loop;
        if (target === enemy) {
          if (nowLooped) push(from, e.to, true);
          continue; // cannot pass through a piece
        }
        if (target !== 0) continue; // own piece blocks
        const key = e.to * 2 + (nowLooped ? 1 : 0);
        if (visited[key]) continue;
        visited[key] = 1;
        stack.push(key);
      }
    }
  }
  return moves;
}

function applyIdx(board: number[], m: IdxMove, color: 1 | 2): number[] {
  const next = [...board];
  next[m.to] = color;
  next[m.from] = 0;
  return next;
}

function toSuraMove(m: IdxMove): SuraMove {
  const fx = m.from % SURA_SIZE;
  const fy = Math.floor(m.from / SURA_SIZE);
  const tx = m.to % SURA_SIZE;
  const ty = Math.floor(m.to / SURA_SIZE);
  const from = sqName(fx, fy);
  const to = sqName(tx, ty);
  return { from, to, uci: `${from}${to}`, capture: m.capture };
}

/** All legal moves for `color`, in coordinate-string form. */
export function suraLegalMoves(board: number[], color: 1 | 2): SuraMove[] {
  return genMovesIdx(board, color).map(toSuraMove);
}

/** Apply a legal move by its coordinate string; null when illegal. */
export function suraApplyMove(
  board: number[],
  uci: string,
  color: 1 | 2,
): number[] | null {
  const legal = genMovesIdx(board, color);
  const move = legal.find(
    (m) => toSuraMove(m).uci === uci,
  );
  if (!move) return null;
  return applyIdx(board, move, color);
}

/* -------------------------------- AI -------------------------------- */

const MATE = 1_000_000;
const ABORT = Symbol("sura-budget-abort");

interface SearchCtx {
  nodes: number;
  budget: number;
  /** Wall-clock deadline (ms epoch); Infinity for the easy/normal tiers. */
  deadline: number;
  /** Quiescence nodes spent (hard tier); capped separately so capture
   * lines cannot starve the main search of its depth. */
  qnodes: number;
}

/**
 * Quiescence node cap for the whole hard search. This must stay small:
 * on the full opening board almost every leaf offers a fistful of loop
 * captures, and a generous cap (50k) once let quiescence spend ~97%
 * of all nodes — the main search never finished its third ply and the
 * "hard" opening move degenerated to the first capture in generation
 * order. Six thousand nodes still resolves the immediate capture
 * exchanges around the leaves that matter (the search visits the
 * sharpest lines first), and past the cap leaves fall back to plain
 * material instead of burning the depth budget.
 */
const QS_NODE_CAP = 6_000;

/** Material-only score, the quiescence fallback once its cap is spent. */
function materialEval(board: number[], color: 1 | 2): number {
  const enemy = color === 1 ? 2 : 1;
  const mine = suraCountPieces(board, color);
  const theirs = suraCountPieces(board, enemy);
  if (theirs === 0) return MATE;
  if (mine === 0) return -MATE;
  return (mine - theirs) * 100;
}

// The sixteen loop-gate squares (endpoints of the eight loop arcs).
// A piece parked on one is a step away from a long-range capture.
const LOOP_SQUARES: ReadonlySet<number> = new Set([
  suraIdx(1, 0),
  suraIdx(0, 1),
  suraIdx(4, 0),
  suraIdx(5, 1),
  suraIdx(5, 4),
  suraIdx(4, 5),
  suraIdx(0, 4),
  suraIdx(1, 5),
  suraIdx(2, 1),
  suraIdx(1, 2),
  suraIdx(3, 1),
  suraIdx(4, 2),
  suraIdx(4, 3),
  suraIdx(3, 4),
  suraIdx(1, 3),
  suraIdx(2, 4),
]);

/**
 * Static evaluation from `color`'s perspective. `myMoves`, when given,
 * is the already-generated move list for `color` (the search passes it
 * in to avoid generating it twice at leaf nodes). `rich` (hard tier
 * only) adds the sharper capture terms: distinct pieces under attack
 * count double, and loop-gate occupancy is worth holding.
 */
function evaluate(
  board: number[],
  color: 1 | 2,
  myMoves?: IdxMove[],
  rich = false,
): number {
  const enemy = color === 1 ? 2 : 1;
  const mine = suraCountPieces(board, color);
  const theirs = suraCountPieces(board, enemy);
  if (theirs === 0) return MATE;
  if (mine === 0) return -MATE;
  // Mobility and capture reach: pieces near loops threaten long-range
  // captures, which the capture count in the move list reflects.
  const mineMoves = myMoves ?? genMovesIdx(board, color);
  const theirMoves = genMovesIdx(board, enemy);
  let myCaps = 0;
  let theirCaps = 0;
  for (const m of mineMoves) if (m.capture) myCaps += 1;
  for (const m of theirMoves) if (m.capture) theirCaps += 1;
  let score = (mine - theirs) * 100;
  score += (myCaps - theirCaps) * 14;
  score += (mineMoves.length - theirMoves.length) * 2;
  if (rich) {
    // A piece the enemy can capture next move is nearly lost already;
    // count distinct targets, not capture routes (two routes to the
    // same piece still only take it once).
    const myTargets = new Set(
      mineMoves.filter((m) => m.capture).map((m) => m.to),
    ).size;
    const theirTargets = new Set(
      theirMoves.filter((m) => m.capture).map((m) => m.to),
    ).size;
    score += (myTargets - theirTargets) * 26;
    let loopDiff = 0;
    for (const sq of LOOP_SQUARES) {
      const v = board[sq] ?? 0;
      if (v === color) loopDiff += 1;
      else if (v === enemy) loopDiff -= 1;
    }
    score += loopDiff * 4;
  }
  return score;
}

/**
 * Capture-only quiescence (hard tier): keep following forced capture
 * lines past the horizon so a leaf is never judged in the middle of an
 * exchange. Stand-pat is the rich static score; captures not being
 * compulsory, a side may always "decline" by playing quietly, which
 * the stand-pat value approximates.
 */
function qsearch(
  board: number[],
  color: 1 | 2,
  alpha: number,
  beta: number,
  ply: number,
  ctx: SearchCtx,
  qdepth: number,
): number {
  ctx.nodes += 1;
  ctx.qnodes += 1;
  if (ctx.nodes > ctx.budget) throw ABORT;
  if ((ctx.nodes & 255) === 0 && Date.now() > ctx.deadline) throw ABORT;
  const enemy = color === 1 ? 2 : 1;
  if (suraCountPieces(board, enemy) === 0) return MATE - ply;
  if (suraCountPieces(board, color) === 0) return -MATE + ply;
  if (ctx.qnodes > QS_NODE_CAP) return materialEval(board, color);
  const moves = genMovesIdx(board, color);
  if (moves.length === 0) return -MATE + ply;
  const standPat = evaluate(board, color, moves, true);
  const caps = moves.filter((m) => m.capture);
  if (caps.length === 0 || qdepth === 0) return standPat;
  let best = standPat;
  let a = Math.max(alpha, standPat);
  if (a >= beta) return best;
  for (const m of caps) {
    const next = applyIdx(board, m, color);
    const score = -qsearch(next, enemy, -beta, -a, ply + 1, ctx, qdepth - 1);
    if (score > best) best = score;
    if (score > a) a = score;
    if (a >= beta) break;
  }
  return best;
}

function negamax(
  board: number[],
  color: 1 | 2,
  depth: number,
  alpha: number,
  beta: number,
  ply: number,
  ctx: SearchCtx,
  rich = false,
): number {
  ctx.nodes += 1;
  if (ctx.nodes > ctx.budget) throw ABORT;
  if ((ctx.nodes & 255) === 0 && Date.now() > ctx.deadline) throw ABORT;
  const enemy = color === 1 ? 2 : 1;
  if (suraCountPieces(board, enemy) === 0) return MATE - ply;
  if (suraCountPieces(board, color) === 0) return -MATE + ply;
  const moves = genMovesIdx(board, color);
  if (moves.length === 0) return -MATE + ply; // no move: loses the turn battle
  if (depth === 0) {
    return rich
      ? qsearch(board, color, alpha, beta, ply, ctx, 2)
      : evaluate(board, color, moves);
  }
  // Captures first — they order the search and are usually strongest.
  moves.sort((a, b) => Number(b.capture) - Number(a.capture));
  let best = -Infinity;
  let a = alpha;
  for (const m of moves) {
    const next = applyIdx(board, m, color);
    const score = -negamax(next, enemy, depth - 1, -beta, -a, ply + 1, ctx, rich);
    if (score > best) best = score;
    if (score > a) a = score;
    if (a >= beta) break;
  }
  return best;
}

/**
 * Hard Lia, no restraint: iterative deepening from two plies up to
 * SURA_DEPTH.hard, each round reordering the root moves by the previous
 * round's scores. Starting at two plies guarantees a fully searched
 * fallback exists almost immediately; the 1.5s deadline (checked every
 * 256 nodes inside the search and again here between root moves) stops
 * the deepening and keeps the best move of the last completed round,
 * so one move never approaches the ~2s ceiling — the full opening
 * board, the most expensive position of the game, included.
 */
function chooseSurakartaHard(board: number[], color: 1 | 2): SuraMove | null {
  const moves = genMovesIdx(board, color);
  if (moves.length === 0) return null;
  const enemy = color === 1 ? 2 : 1;
  const ctx: SearchCtx = {
    nodes: 0,
    budget: SURA_NODE_BUDGET.hard,
    deadline: Date.now() + 1500,
    qnodes: 0,
  };
  let order = [...moves].sort(
    (a, b) => Number(b.capture) - Number(a.capture),
  );
  let best: IdxMove = order[0]!;
  for (let depth = 2; depth <= SURA_DEPTH.hard; depth += 1) {
    try {
      const scored: Array<{ m: IdxMove; s: number }> = [];
      let alpha = -Infinity;
      for (const m of order) {
        if (Date.now() > ctx.deadline) throw ABORT;
        const next = applyIdx(board, m, color);
        const s =
          suraCountPieces(next, enemy) === 0
            ? MATE - 1
            : -negamax(next, enemy, depth - 1, -Infinity, -alpha, 1, ctx, true);
        scored.push({ m, s });
        if (s > alpha) alpha = s;
      }
      scored.sort((a, b) => b.s - a.s);
      order = scored.map((x) => x.m);
      best = order[0]!;
    } catch (e) {
      if (e !== ABORT) throw e;
      break; // out of budget/time: keep the last completed round's best
    }
  }
  return toSuraMove(best);
}

/**
 * Lia chooses her Surakarta move for `color` at the given difficulty.
 * Easy also lets a little randomness in, so she occasionally picks a
 * merely-decent move over the sharpest one.
 */
export function chooseSurakartaMove(
  board: number[],
  color: 1 | 2,
  difficulty: SuraDifficulty = "normal",
): SuraMove | null {
  if (difficulty === "hard") return chooseSurakartaHard(board, color);
  const moves = genMovesIdx(board, color);
  if (moves.length === 0) return null;
  const enemy = color === 1 ? 2 : 1;
  const ctx: SearchCtx = {
    nodes: 0,
    budget: SURA_NODE_BUDGET[difficulty],
    deadline: Infinity,
    qnodes: 0,
  };
  const depth = SURA_DEPTH[difficulty];
  moves.sort((a, b) => Number(b.capture) - Number(a.capture));

  let best: IdxMove = moves[0]!;
  let bestScore = -Infinity;
  let alpha = -Infinity;
  try {
    for (const m of moves) {
      const next = applyIdx(board, m, color);
      let score: number;
      if (suraCountPieces(next, enemy) === 0) {
        score = MATE - 1;
      } else {
        score =
          -negamax(next, enemy, depth - 1, -Infinity, -alpha, 1, ctx) +
          (difficulty === "easy" ? Math.random() * 26 : Math.random() * 2);
      }
      if (score > bestScore) {
        bestScore = score;
        best = m;
      }
      if (score > alpha) alpha = score;
    }
  } catch (e) {
    if (e !== ABORT) throw e;
    // Budget exhausted: keep the best fully scored root move.
  }
  return toSuraMove(best);
}
