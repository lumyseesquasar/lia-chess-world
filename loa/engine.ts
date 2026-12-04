// Lines of Action （连线行动） rules + Lia's move-choosing logic.
//
// Board: 8x8, stored as number[64], row-major (index = y * 8 + x).
// Values are COLOURS, not identities: 0 = empty, 1 = the first
// player's colour (starts on the top and bottom rows, six pieces each,
// corners empty), 2 = the second player's colour (starts on the left
// and right columns). The game row's `blackPlayer` says which identity
// holds colour 1. Colour 1 moves first; the side to move follows from
// the move count.
//
// Movement: a piece moves along a row, column or diagonal by EXACTLY
// the number of pieces (both colours) on that whole line. It may jump
// over its own pieces but never over an enemy piece, may not land on
// its own piece, and may land on an enemy piece to capture it. A side
// wins the moment all its remaining pieces form one connected group
// (8-connectivity, diagonals count) — checked for both sides after
// every move, the mover first, because a capture can accidentally
// connect the opponent. Threefold repetition is a draw.
//
// Lia plays negamax with alpha-beta. The evaluation follows the
// classic MIA program's features (Winands et al.): connectedness
// (fewest groups, largest group), concentration around the centre of
// mass, centralisation, the quad heuristic (2x2 blocks — a cheap
// connectedness proxy borrowed from MIA's evaluator), mobility, and a
// small material term. Hard Lia iterative-deepens under a 1.5s
// deadline, captures ordered first.

export type LoaDifficulty = "easy" | "normal" | "hard";

export const LOA_SIZE = 8;
const CELLS = LOA_SIZE * LOA_SIZE;

export interface LoaMove {
  from: string;
  to: string;
  uci: string;
  capture: boolean;
}

const FILES = "abcdefgh";

export function loaIdx(x: number, y: number): number {
  return y * LOA_SIZE + x;
}
function sqName(x: number, y: number): string {
  return `${FILES[x] ?? "?"}${LOA_SIZE - y}`;
}
function inBounds(x: number, y: number): boolean {
  return x >= 0 && x < LOA_SIZE && y >= 0 && y < LOA_SIZE;
}

export function loaInitialBoard(): number[] {
  const board = new Array<number>(CELLS).fill(0);
  for (let x = 1; x <= 6; x += 1) {
    board[loaIdx(x, 0)] = 1;
    board[loaIdx(x, 7)] = 1;
  }
  for (let y = 1; y <= 6; y += 1) {
    board[loaIdx(0, y)] = 2;
    board[loaIdx(7, y)] = 2;
  }
  return board;
}

export function loaSideToMove(moveCount: number): 1 | 2 {
  return moveCount % 2 === 0 ? 1 : 2;
}

export function loaPositionKey(board: number[], moveCount: number): string {
  return `${board.join("")}|${loaSideToMove(moveCount)}`;
}

export function loaCountPieces(board: number[], color: 1 | 2): number {
  let n = 0;
  for (const v of board) if (v === color) n += 1;
  return n;
}

/* --------------------------- connectedness --------------------------- */

/** Sizes of `color`'s connected groups (8-connectivity), largest first. */
export function loaGroupSizes(board: number[], color: 1 | 2): number[] {
  const seen = new Array<boolean>(CELLS).fill(false);
  const sizes: number[] = [];
  for (let i = 0; i < CELLS; i += 1) {
    if (board[i] !== color || seen[i]) continue;
    let size = 0;
    const stack = [i];
    seen[i] = true;
    while (stack.length > 0) {
      const u = stack.pop()!;
      size += 1;
      const ux = u % LOA_SIZE;
      const uy = Math.floor(u / LOA_SIZE);
      for (let dy = -1; dy <= 1; dy += 1) {
        for (let dx = -1; dx <= 1; dx += 1) {
          if (dx === 0 && dy === 0) continue;
          const vx = ux + dx;
          const vy = uy + dy;
          if (!inBounds(vx, vy)) continue;
          const v = loaIdx(vx, vy);
          if (!seen[v] && board[v] === color) {
            seen[v] = true;
            stack.push(v);
          }
        }
      }
    }
    sizes.push(size);
  }
  return sizes.sort((a, b) => b - a);
}

/** True when all of `color`'s remaining pieces form a single group. */
export function loaIsConnected(board: number[], color: 1 | 2): boolean {
  const n = loaCountPieces(board, color);
  if (n === 0) return false;
  return loaGroupSizes(board, color).length === 1;
}

/* --------------------------- move generation --------------------------- */

interface IdxMove {
  from: number;
  to: number;
  capture: boolean;
}

const DIRS: ReadonlyArray<readonly [number, number]> = [
  [1, 0],
  [-1, 0],
  [0, 1],
  [0, -1],
  [1, 1],
  [1, -1],
  [-1, 1],
  [-1, -1],
];

function genMovesIdx(board: number[], color: 1 | 2): IdxMove[] {
  const enemy = color === 1 ? 2 : 1;
  const moves: IdxMove[] = [];
  for (let from = 0; from < CELLS; from += 1) {
    if (board[from] !== color) continue;
    const fx = from % LOA_SIZE;
    const fy = Math.floor(from / LOA_SIZE);
    for (const [dx, dy] of DIRS) {
      // Count every piece (both colours) on the whole line through
      // this piece in this direction — the move distance.
      let count = 0;
      for (const sgn of [1, -1]) {
        let x = fx;
        let y = fy;
        for (;;) {
          x += dx * sgn;
          y += dy * sgn;
          if (!inBounds(x, y)) break;
          if (board[loaIdx(x, y)] !== 0) count += 1;
        }
      }
      count += 1; // the piece itself
      const tx = fx + dx * count;
      const ty = fy + dy * count;
      if (!inBounds(tx, ty)) continue;
      // The path may cross own pieces but never an enemy piece.
      let blocked = false;
      for (let s = 1; s < count; s += 1) {
        if (board[loaIdx(fx + dx * s, fy + dy * s)] === enemy) {
          blocked = true;
          break;
        }
      }
      if (blocked) continue;
      const target = board[loaIdx(tx, ty)] ?? 0;
      if (target === color) continue;
      moves.push({ from, to: loaIdx(tx, ty), capture: target === enemy });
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

function toLoaMove(m: IdxMove): LoaMove {
  const from = sqName(m.from % LOA_SIZE, Math.floor(m.from / LOA_SIZE));
  const to = sqName(m.to % LOA_SIZE, Math.floor(m.to / LOA_SIZE));
  return { from, to, uci: `${from}${to}`, capture: m.capture };
}

export function loaLegalMoves(board: number[], color: 1 | 2): LoaMove[] {
  return genMovesIdx(board, color).map(toLoaMove);
}

export function loaApplyMove(
  board: number[],
  uci: string,
  color: 1 | 2,
): number[] | null {
  const move = genMovesIdx(board, color).find((m) => toLoaMove(m).uci === uci);
  if (!move) return null;
  return applyIdx(board, move, color);
}

/* --------------------------------- AI --------------------------------- */

const MATE = 1_000_000;
const ABORT = Symbol("loa-budget-abort");

interface SearchCtx {
  nodes: number;
  deadline: number;
}

/** Static evaluation from `color`'s perspective (MIA-style features). */
function evaluate(board: number[], color: 1 | 2): number {
  const enemy = color === 1 ? 2 : 1;
  const mine = loaGroupSizes(board, color);
  const theirs = loaGroupSizes(board, enemy);
  if (mine.length === 1 && loaCountPieces(board, color) > 0) return MATE;
  if (theirs.length === 1 && loaCountPieces(board, enemy) > 0) return -MATE;
  let score = 0;
  // Connectedness: fewer groups and a bigger main group.
  score -= (mine.length - theirs.length) * 130;
  score += ((mine[0] ?? 0) - (theirs[0] ?? 0)) * 14;
  // Material (mild: capturing can connect the opponent, so don't chase it).
  score += (loaCountPieces(board, color) - loaCountPieces(board, enemy)) * 6;
  // Concentration + centralisation around each side's centre of mass.
  const conc = (c: 1 | 2): number => {
    let sx = 0;
    let sy = 0;
    let n = 0;
    for (let i = 0; i < CELLS; i += 1) {
      if (board[i] === c) {
        sx += i % LOA_SIZE;
        sy += Math.floor(i / LOA_SIZE);
        n += 1;
      }
    }
    if (n === 0) return 0;
    const cx = sx / n;
    const cy = sy / n;
    let dist = 0;
    for (let i = 0; i < CELLS; i += 1) {
      if (board[i] === c) {
        dist += Math.abs((i % LOA_SIZE) - cx) + Math.abs(Math.floor(i / LOA_SIZE) - cy);
      }
    }
    const centrePull = Math.abs(cx - 3.5) + Math.abs(cy - 3.5);
    return dist / n + centrePull * 0.6;
  };
  score -= (conc(color) - conc(enemy)) * 7;
  // Quads: 2x2 blocks rich in one colour read as solid, connected mass.
  const quads = (c: 1 | 2): number => {
    let s = 0;
    for (let y = 0; y < LOA_SIZE - 1; y += 1) {
      for (let x = 0; x < LOA_SIZE - 1; x += 1) {
        let k = 0;
        if (board[loaIdx(x, y)] === c) k += 1;
        if (board[loaIdx(x + 1, y)] === c) k += 1;
        if (board[loaIdx(x, y + 1)] === c) k += 1;
        if (board[loaIdx(x + 1, y + 1)] === c) k += 1;
        if (k >= 2) s += (k - 1) * (k - 1);
      }
    }
    return s;
  };
  score += (quads(color) - quads(enemy)) * 4;
  // Mobility.
  score += (genMovesIdx(board, color).length - genMovesIdx(board, enemy).length) * 1;
  return score;
}

function negamax(
  board: number[],
  color: 1 | 2,
  depth: number,
  alpha: number,
  beta: number,
  ply: number,
  ctx: SearchCtx,
): number {
  ctx.nodes += 1;
  if ((ctx.nodes & 255) === 0 && Date.now() > ctx.deadline) throw ABORT;
  const enemy = color === 1 ? 2 : 1;
  // The previous mover was `enemy`: if their move connected their own
  // pieces they won, so the side to move has lost. If it connected the
  // side to move instead (a capture can do that), the side to move won.
  if (loaIsConnected(board, enemy)) return -MATE + ply;
  if (loaIsConnected(board, color)) return MATE - ply;
  if (depth === 0) return evaluate(board, color);
  const moves = genMovesIdx(board, color);
  if (moves.length === 0) return evaluate(board, color);
  moves.sort((a, b) => Number(b.capture) - Number(a.capture));
  let best = -Infinity;
  let a = alpha;
  for (const m of moves) {
    const next = applyIdx(board, m, color);
    // If this move connects the mover, it wins immediately.
    const s = loaIsConnected(next, color)
      ? MATE - ply - 1
      : -negamax(next, enemy, depth - 1, -beta, -a, ply + 1, ctx);
    if (s > best) best = s;
    if (s > a) a = s;
    if (a >= beta) break;
  }
  return best;
}

/**
 * Lia chooses her Lines of Action move for `color`. Easy searches two
 * plies with a wander streak; normal three; hard iterative-deepens to
 * five plies under a 1.5s deadline, keeping the last completed round.
 */
export function chooseLoaMove(
  board: number[],
  color: 1 | 2,
  difficulty: LoaDifficulty = "normal",
): LoaMove | null {
  const moves = genMovesIdx(board, color);
  if (moves.length === 0) return null;
  const enemy = color === 1 ? 2 : 1;
  moves.sort((a, b) => Number(b.capture) - Number(a.capture));

  const scoreRoot = (
    order: IdxMove[],
    depth: number,
    ctx: SearchCtx,
    noise: number,
  ): IdxMove => {
    let best: IdxMove = order[0]!;
    let bestScore = -Infinity;
    let alpha = -Infinity;
    for (const m of order) {
      const next = applyIdx(board, m, color);
      let s: number;
      if (loaIsConnected(next, color)) s = MATE - 1;
      else if (loaIsConnected(next, enemy)) s = -MATE + 1;
      else {
        s = -negamax(next, enemy, depth - 1, -Infinity, -alpha, 1, ctx);
      }
      if (noise > 0) s += Math.random() * noise;
      if (s > bestScore) {
        bestScore = s;
        best = m;
      }
      if (s > alpha) alpha = s;
    }
    return best;
  };

  if (difficulty === "easy") {
    const ctx: SearchCtx = { nodes: 0, deadline: Infinity };
    return toLoaMove(scoreRoot(moves, 2, ctx, 40));
  }
  if (difficulty === "normal") {
    const ctx: SearchCtx = { nodes: 0, deadline: Infinity };
    return toLoaMove(scoreRoot(moves, 3, ctx, 2));
  }
  // Hard: iterative deepening, deadline-guarded.
  const ctx: SearchCtx = { nodes: 0, deadline: Date.now() + 1500 };
  let order = [...moves];
  let best: IdxMove = order[0]!;
  for (let depth = 2; depth <= 5; depth += 1) {
    try {
      best = scoreRoot(order, depth, ctx, 0);
      // Reorder by trying the previous best first next round: scoreRoot
      // already returns it; put it at the front.
      order = [best, ...order.filter((m) => m !== best)];
    } catch (e) {
      if (e !== ABORT) throw e;
      break;
    }
    if (Date.now() > ctx.deadline) break;
  }
  return toLoaMove(best);
}
