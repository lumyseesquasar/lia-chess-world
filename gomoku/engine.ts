// Gomoku (五子棋) rules + Lia's move-choosing logic.
//
// Board representation: number[225], row-major (index = y * 15 + x).
//   0 = empty, 1 = user, 2 = Lia — values are player identity, not colour.
//   Who plays black (and moves first) alternates each game and is tracked
//   on the game row (`black_player`); the client maps identity -> colour.
//
// Lia's strength comes in three tiers:
//   easy   — the original one-step static scoring (kept verbatim below).
//   normal — negamax + alpha-beta search, depth 3, 25k node budget.
//   hard   — negamax + alpha-beta search, depth 5, 120k node budget.
// The search reuses the same pattern scores (`pointScore`) at its leaves:
// a side's potential is its best available pattern plus most of its second
// best, so double threats (双活三, 冲四活三) — invisible to one-step play —
// show up in the leaf value and get created / blocked by the search.

export const SIZE = 15;
export const USER = 1;
export const LIA = 2;

export type Move = { x: number; y: number; player: 1 | 2 };
export type Point = { x: number; y: number };

export type Difficulty = "easy" | "normal" | "hard";

export const SEARCH_DEPTH: Record<Difficulty, number> = {
  easy: 0,
  normal: 3,
  hard: 5,
};
export const NODE_BUDGET: Record<Difficulty, number> = {
  easy: 5_000,
  normal: 25_000,
  hard: 120_000,
};

export function emptyBoard(): number[] {
  return new Array<number>(SIZE * SIZE).fill(0);
}

export function idx(x: number, y: number): number {
  return y * SIZE + x;
}

function inBounds(x: number, y: number): boolean {
  return x >= 0 && x < SIZE && y >= 0 && y < SIZE;
}

const DIRECTIONS: ReadonlyArray<readonly [number, number]> = [
  [1, 0],
  [0, 1],
  [1, 1],
  [1, -1],
];

/**
 * If placing `player`'s stone at (x, y) completes five in a row, return the
 * full contiguous line of winning stones (5 or more); otherwise null.
 * Assumes the stone has already been placed on the board.
 */
export function findWinLine(
  board: number[],
  x: number,
  y: number,
  player: number,
): Point[] | null {
  for (const [dx, dy] of DIRECTIONS) {
    const line: Point[] = [{ x, y }];
    for (const sign of [1, -1] as const) {
      let cx = x + dx * sign;
      let cy = y + dy * sign;
      while (inBounds(cx, cy) && board[idx(cx, cy)] === player) {
        line.push({ x: cx, y: cy });
        cx += dx * sign;
        cy += dy * sign;
      }
    }
    if (line.length >= 5) return line;
  }
  return null;
}

/** Score one direction for a hypothetical stone of `player` at (x, y). */
function directionScore(
  board: number[],
  x: number,
  y: number,
  dx: number,
  dy: number,
  player: number,
): number {
  let count = 1;
  let openEnds = 0;
  for (const sign of [1, -1] as const) {
    let cx = x + dx * sign;
    let cy = y + dy * sign;
    while (inBounds(cx, cy) && board[idx(cx, cy)] === player) {
      count += 1;
      cx += dx * sign;
      cy += dy * sign;
    }
    if (inBounds(cx, cy) && board[idx(cx, cy)] === 0) openEnds += 1;
  }
  if (count >= 5) return 1_000_000;
  if (count === 4) return openEnds === 2 ? 100_000 : openEnds === 1 ? 12_000 : 0;
  if (count === 3) return openEnds === 2 ? 5_000 : openEnds === 1 ? 420 : 0;
  if (count === 2) return openEnds === 2 ? 220 : openEnds === 1 ? 32 : 0;
  return openEnds === 2 ? 12 : openEnds === 1 ? 2 : 0;
}

function pointScore(board: number[], x: number, y: number, player: number): number {
  let total = 0;
  for (const [dx, dy] of DIRECTIONS) {
    total += directionScore(board, x, y, dx, dy, player);
  }
  return total;
}

/** Empty intersections within two cells of an existing stone. */
function candidateCells(board: number[], moves: Move[]): number[] {
  const candidates = new Set<number>();
  for (const m of moves) {
    for (let dy = -2; dy <= 2; dy += 1) {
      for (let dx = -2; dx <= 2; dx += 1) {
        const cx = m.x + dx;
        const cy = m.y + dy;
        if (inBounds(cx, cy) && board[idx(cx, cy)] === 0) {
          candidates.add(idx(cx, cy));
        }
      }
    }
  }
  return [...candidates];
}

/** Static ordering score of a cell for `player` (attack-biased, like easy mode). */
function staticScore(board: number[], x: number, y: number, player: number): number {
  const other = player === LIA ? USER : LIA;
  const attack = pointScore(board, x, y, player);
  const defence = pointScore(board, x, y, other);
  const centreBonus = 14 - (Math.abs(x - 7) + Math.abs(y - 7));
  return Math.max(attack * 1.05, defence) + Math.min(attack, defence) * 0.35 + centreBonus;
}

/* ------------------------------------------------------------------ */
/* Easy mode: the original one-step static scoring, unchanged.         */
/* ------------------------------------------------------------------ */

function chooseGreedyMove(board: number[], moves: Move[]): Point | null {
  if (moves.length === 0) return { x: 7, y: 7 };

  const candidates = candidateCells(board, moves);
  if (candidates.length === 0) return null;

  // Opening reply: answer near the centre with a little variety.
  if (moves.length === 1) {
    const first = moves[0];
    if (first) {
      const offsets: Point[] = [
        { x: 1, y: 1 },
        { x: -1, y: 1 },
        { x: 1, y: -1 },
        { x: -1, y: -1 },
        { x: 1, y: 0 },
        { x: 0, y: 1 },
      ];
      const options = offsets
        .map((o) => ({ x: first.x + o.x, y: first.y + o.y }))
        .filter((p) => inBounds(p.x, p.y) && board[idx(p.x, p.y)] === 0);
      if (options.length > 0) {
        return options[Math.floor(Math.random() * options.length)] ?? { x: 7, y: 7 };
      }
    }
  }

  let best: Point | null = null;
  let bestScore = -1;
  for (const cell of candidates) {
    const x = cell % SIZE;
    const y = Math.floor(cell / SIZE);
    const score = staticScore(board, x, y, LIA) + Math.random() * 6;
    if (score > bestScore) {
      bestScore = score;
      best = { x, y };
    }
  }
  return best;
}

/* ------------------------------------------------------------------ */
/* Search modes: negamax + alpha-beta over the static pattern scores.  */
/* ------------------------------------------------------------------ */

const MATE_SCORE = 100_000_000;
const ABORT = Symbol("gomoku-budget-abort");

/**
 * A side's potential from its candidate cells: best pattern score plus most
 * of the second best. Two strong cells at once (a double-three, or a four
 * plus a three) are nearly as dangerous as one bigger threat, because only
 * one of them can be blocked.
 */
function sidePotential(board: number[], moves: Move[], player: number): number {
  let best = 0;
  let second = 0;
  for (const cell of candidateCells(board, moves)) {
    const s = pointScore(board, cell % SIZE, Math.floor(cell / SIZE), player);
    if (s > best) {
      second = best;
      best = s;
    } else if (s > second) {
      second = s;
    }
  }
  return best + second * 0.85;
}

/** Leaf evaluation, relative to the player to move. */
function evaluate(board: number[], moves: Move[], player: number): number {
  const other = player === LIA ? USER : LIA;
  return sidePotential(board, moves, player) * 1.02 - sidePotential(board, moves, other);
}

/** Candidate cells for `player`, best-first by static score, capped. */
function orderedCandidates(
  board: number[],
  moves: Move[],
  player: number,
  limit: number,
): Point[] {
  const scored = candidateCells(board, moves).map((cell) => {
    const x = cell % SIZE;
    const y = Math.floor(cell / SIZE);
    return { x, y, s: staticScore(board, x, y, player) };
  });
  scored.sort((a, b) => b.s - a.s);
  return scored.slice(0, limit).map(({ x, y }) => ({ x, y }));
}

interface SearchCtx {
  nodes: number;
  budget: number;
}

function negamax(
  board: number[],
  moves: Move[],
  depth: number,
  alpha: number,
  beta: number,
  player: number,
  ply: number,
  ctx: SearchCtx,
): number {
  ctx.nodes += 1;
  if (ctx.nodes > ctx.budget) throw ABORT;
  if (depth === 0) return evaluate(board, moves, player);

  const limit = depth >= 4 ? 12 : depth >= 2 ? 10 : 8;
  const cands = orderedCandidates(board, moves, player, limit);
  if (cands.length === 0) return evaluate(board, moves, player);

  const other = player === LIA ? USER : LIA;
  let best = -Infinity;
  let a = alpha;
  for (const c of cands) {
    board[idx(c.x, c.y)] = player;
    moves.push({ x: c.x, y: c.y, player: player as 1 | 2 });
    let score: number;
    if (findWinLine(board, c.x, c.y, player)) {
      score = MATE_SCORE - ply - 1;
    } else if (moves.length >= SIZE * SIZE) {
      score = 0;
    } else {
      score = -negamax(board, moves, depth - 1, -beta, -a, other, ply + 1, ctx);
    }
    moves.pop();
    board[idx(c.x, c.y)] = 0;
    if (score > best) best = score;
    if (score > a) a = score;
    if (a >= beta) break;
  }
  return best;
}

function chooseSearchMove(
  board: number[],
  moves: Move[],
  difficulty: Exclude<Difficulty, "easy">,
): Point | null {
  const depth = SEARCH_DEPTH[difficulty];
  const ctx: SearchCtx = { nodes: 0, budget: NODE_BUDGET[difficulty] };
  const workBoard = [...board];
  const workMoves = [...moves];
  const cands = orderedCandidates(workBoard, workMoves, LIA, 24);
  if (cands.length === 0) return null;

  // An immediate five needs no search.
  for (const c of cands) {
    if (pointScore(workBoard, c.x, c.y, LIA) >= 1_000_000) return c;
  }

  let best: Point = cands[0]!;
  let bestScore = -Infinity;
  let alpha = -Infinity;
  try {
    for (const c of cands) {
      workBoard[idx(c.x, c.y)] = LIA;
      workMoves.push({ x: c.x, y: c.y, player: LIA as 1 | 2 });
      let score: number;
      if (findWinLine(workBoard, c.x, c.y, LIA)) {
        score = MATE_SCORE - 1;
      } else {
        score =
          -negamax(workBoard, workMoves, depth - 1, -Infinity, -alpha, USER, 1, ctx) +
          Math.random() * 3;
      }
      workMoves.pop();
      workBoard[idx(c.x, c.y)] = 0;
      if (score > bestScore) {
        bestScore = score;
        best = c;
      }
      if (score > alpha) alpha = score;
    }
  } catch (e) {
    if (e !== ABORT) throw e;
    // Budget exhausted mid-search: keep the best fully-scored root move
    // (or the statically best candidate if none finished scoring).
  }
  return best;
}

/**
 * Lia chooses her move at the given difficulty. Easy is the original
 * one-step scoring; normal/hard search with negamax + alpha-beta.
 */
export function chooseLiaMove(
  board: number[],
  moves: Move[],
  difficulty: Difficulty = "easy",
): Point | null {
  if (moves.length === 0) return { x: 7, y: 7 };
  if (difficulty === "easy") return chooseGreedyMove(board, moves);
  return chooseSearchMove(board, moves, difficulty) ?? chooseGreedyMove(board, moves);
}
