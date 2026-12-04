// Fanorona （法诺罗纳） rules + Lia's move-choosing logic.
//
// Board: 9 columns x 5 rows of intersections joined by lines, stored
// as number[45], row-major (index = y * 9 + x), row 0 at the top.
// Values are COLOURS, not identities: 0 = empty, 1 = the first
// player's colour (starts on the two bottom rows), 2 = the second
// player's colour (starts on the two top rows). The middle row runs
// 2,1,2,1,empty,2,1,2,1 from the left — the standard setup (verified
// against published rule diagrams: the arrangement looks the same
// turned half a circle), with only the centre point empty. The game
// row's `blackPlayer` says which identity holds colour 1; colour 1
// moves first. Diagonals exist only at "strong" points, where (x + y)
// is even — corners and centre included; other points join only
// horizontally and vertically.
//
// A turn is one step along a line to an adjacent empty point, or a
// capture: stepping TOWARD an unbroken enemy line (approach) or
// directly AWAY from one (withdrawal) removes that whole line. When a
// step could capture both ways the player chooses one. Captures are
// compulsory — a quiet step (paika) is legal only when no capture
// exists anywhere. After a capture the same piece may capture again,
// but never twice in the same direction in a row and never onto a
// point it has already visited this turn; stopping after any capture
// is allowed, so every prefix of a chain is a legal turn of its own.
// Capturing every enemy piece wins; a side to move with no legal turn
// loses; threefold repetition draws.
//
// Lia plays negamax with alpha-beta over whole turns (chains
// enumerated as single moves). The evaluation is material-dominant —
// one capture can sweep a whole line — with mobility, each side's
// biggest available capture, and strong-point occupancy as secondary
// terms. Hard Lia iterative-deepens under a 1.5s deadline, captures
// ordered first. (Published Fanorona programs, and the 2007 weak
// solution of the game, use the same minimax + material-eval shape.)

export type FanoDifficulty = "easy" | "normal" | "hard";

export const FANO_W = 9;
export const FANO_H = 5;
const CELLS = FANO_W * FANO_H;

export interface FanoStep {
  from: string;
  to: string;
  /** "a" approach, "w" withdrawal, "p" paika (quiet step). */
  kind: "a" | "w" | "p";
  /** Board indices captured by this step. */
  captured: number[];
}

export interface FanoTurn {
  /** Steps joined by "-", each step like "e2e3a" (paika has no suffix). */
  uci: string;
  steps: FanoStep[];
  captures: number;
}

const FILES = "abcdefghi";

export function fanoIdx(x: number, y: number): number {
  return y * FANO_W + x;
}
function sqName(x: number, y: number): string {
  return `${FILES[x] ?? "?"}${FANO_H - y}`;
}
function sqXY(sq: string): { x: number; y: number } {
  return { x: FILES.indexOf(sq[0] ?? ""), y: FANO_H - Number(sq[1] ?? "0") };
}
function inBounds(x: number, y: number): boolean {
  return x >= 0 && x < FANO_W && y >= 0 && y < FANO_H;
}

/** Adjacent points along the drawn lines (diagonals at strong points). */
const NEIGHBORS: ReadonlyArray<ReadonlyArray<number>> = (() => {
  const out: number[][] = Array.from({ length: CELLS }, () => []);
  for (let y = 0; y < FANO_H; y += 1) {
    for (let x = 0; x < FANO_W; x += 1) {
      const strong = (x + y) % 2 === 0;
      for (let dy = -1; dy <= 1; dy += 1) {
        for (let dx = -1; dx <= 1; dx += 1) {
          if (dx === 0 && dy === 0) continue;
          if (dx !== 0 && dy !== 0 && !strong) continue;
          const vx = x + dx;
          const vy = y + dy;
          if (inBounds(vx, vy)) out[fanoIdx(x, y)]!.push(fanoIdx(vx, vy));
        }
      }
    }
  }
  return out;
})();

export function fanoInitialBoard(): number[] {
  const board = new Array<number>(CELLS).fill(0);
  for (let x = 0; x < FANO_W; x += 1) {
    board[fanoIdx(x, 0)] = 2;
    board[fanoIdx(x, 1)] = 2;
    board[fanoIdx(x, 3)] = 1;
    board[fanoIdx(x, 4)] = 1;
  }
  const middle: ReadonlyArray<number> = [2, 1, 2, 1, 0, 2, 1, 2, 1];
  for (let x = 0; x < FANO_W; x += 1) board[fanoIdx(x, 2)] = middle[x]!;
  return board;
}

export function fanoSideToMove(moveCount: number): 1 | 2 {
  return moveCount % 2 === 0 ? 1 : 2;
}

export function fanoPositionKey(board: number[], moveCount: number): string {
  return `${board.join("")}|${fanoSideToMove(moveCount)}`;
}

export function fanoCountPieces(board: number[], color: 1 | 2): number {
  let n = 0;
  for (const v of board) if (v === color) n += 1;
  return n;
}

/* --------------------------- capture geometry --------------------------- */

/** The unbroken enemy line starting at (sx, sy) walking (dx, dy). */
function enemyLine(
  board: number[],
  sx: number,
  sy: number,
  dx: number,
  dy: number,
  enemy: 1 | 2,
): number[] {
  const out: number[] = [];
  let x = sx;
  let y = sy;
  while (inBounds(x, y) && board[fanoIdx(x, y)] === enemy) {
    out.push(fanoIdx(x, y));
    x += dx;
    y += dy;
  }
  return out;
}

interface StepOption {
  to: number;
  kind: "a" | "w";
  captured: number[];
  dx: number;
  dy: number;
}

/** Capture steps available to the piece at `from` on `board`. */
function captureStepsFrom(
  board: number[],
  from: number,
  color: 1 | 2,
  visited: ReadonlySet<number>,
  lastDx: number,
  lastDy: number,
  hasLast: boolean,
): StepOption[] {
  const enemy = color === 1 ? 2 : 1;
  const fx = from % FANO_W;
  const fy = Math.floor(from / FANO_W);
  const out: StepOption[] = [];
  for (const to of NEIGHBORS[from]!) {
    if (board[to] !== 0 || visited.has(to)) continue;
    const tx = to % FANO_W;
    const ty = Math.floor(to / FANO_W);
    const dx = Math.sign(tx - fx);
    const dy = Math.sign(ty - fy);
    // Never twice in the same direction in a row.
    if (hasLast && dx === lastDx && dy === lastDy) continue;
    // Approach: the enemy line directly beyond the landing point.
    const approach = enemyLine(board, tx + dx, ty + dy, dx, dy, enemy);
    if (approach.length > 0) {
      out.push({ to, kind: "a", captured: approach, dx, dy });
    }
    // Withdrawal: the enemy line directly behind the point left.
    const withdrawal = enemyLine(board, fx - dx, fy - dy, -dx, -dy, enemy);
    if (withdrawal.length > 0) {
      out.push({ to, kind: "w", captured: withdrawal, dx, dy });
    }
  }
  return out;
}

function stepName(from: number, opt: StepOption): FanoStep {
  const fx = from % FANO_W;
  const fy = Math.floor(from / FANO_W);
  const tx = opt.to % FANO_W;
  const ty = Math.floor(opt.to / FANO_W);
  return {
    from: sqName(fx, fy),
    to: sqName(tx, ty),
    kind: opt.kind,
    captured: opt.captured,
  };
}

function turnUci(steps: FanoStep[]): string {
  return steps
    .map((s) => `${s.from}${s.to}${s.kind === "p" ? "" : s.kind}`)
    .join("-");
}

/** Depth-first chain enumeration: every stopping point is a turn. */
function chainsFrom(
  board: number[],
  start: number,
  color: 1 | 2,
  out: FanoTurn[],
): void {
  const walk = (
    b: number[],
    pos: number,
    visited: Set<number>,
    lastDx: number,
    lastDy: number,
    hasLast: boolean,
    steps: FanoStep[],
  ): void => {
    const options = captureStepsFrom(b, pos, color, visited, lastDx, lastDy, hasLast);
    for (const opt of options) {
      const next = [...b];
      next[opt.to] = color;
      next[pos] = 0;
      for (const cap of opt.captured) next[cap] = 0;
      const step = stepName(pos, opt);
      const nextSteps = [...steps, step];
      out.push({
        uci: turnUci(nextSteps),
        steps: nextSteps,
        captures: nextSteps.reduce((n, s) => n + s.captured.length, 0),
      });
      const nextVisited = new Set(visited);
      nextVisited.add(opt.to);
      walk(next, opt.to, nextVisited, opt.dx, opt.dy, true, nextSteps);
    }
  };
  walk(board, start, new Set([start]), 0, 0, false, []);
}

/** All legal turns for `color` (captures compulsory when they exist). */
export function fanoLegalTurns(board: number[], color: 1 | 2): FanoTurn[] {
  const captures: FanoTurn[] = [];
  for (let i = 0; i < CELLS; i += 1) {
    if (board[i] === color) chainsFrom(board, i, color, captures);
  }
  if (captures.length > 0) return captures;
  const quiet: FanoTurn[] = [];
  for (let i = 0; i < CELLS; i += 1) {
    if (board[i] !== color) continue;
    const fx = i % FANO_W;
    const fy = Math.floor(i / FANO_W);
    for (const to of NEIGHBORS[i]!) {
      if (board[to] !== 0) continue;
      const tx = to % FANO_W;
      const ty = Math.floor(to / FANO_W);
      const step: FanoStep = {
        from: sqName(fx, fy),
        to: sqName(tx, ty),
        kind: "p",
        captured: [],
      };
      quiet.push({ uci: turnUci([step]), steps: [step], captures: 0 });
    }
  }
  return quiet;
}

/** Apply a legal turn by its string form; null when illegal. */
export function fanoApplyTurn(
  board: number[],
  uci: string,
  color: 1 | 2,
): number[] | null {
  const turn = fanoLegalTurns(board, color).find((t) => t.uci === uci);
  if (!turn) return null;
  const next = [...board];
  for (const step of turn.steps) {
    const from = sqXY(step.from);
    const to = sqXY(step.to);
    if (from.x < 0 || to.x < 0) return null;
    next[fanoIdx(to.x, to.y)] = color;
    next[fanoIdx(from.x, from.y)] = 0;
    for (const cap of step.captured) next[cap] = 0;
  }
  return next;
}

/* --------------------------------- AI --------------------------------- */

const MATE = 1_000_000;
const ABORT = Symbol("fano-budget-abort");

interface SearchCtx {
  nodes: number;
  deadline: number;
}

const STRONG_POINTS: ReadonlySet<number> = (() => {
  const s = new Set<number>();
  for (let y = 0; y < FANO_H; y += 1) {
    for (let x = 0; x < FANO_W; x += 1) {
      if ((x + y) % 2 === 0) s.add(fanoIdx(x, y));
    }
  }
  return s;
})();

/** Static evaluation from `color`'s perspective. */
function evaluate(board: number[], color: 1 | 2, myTurns?: FanoTurn[]): number {
  const enemy = color === 1 ? 2 : 1;
  const mine = fanoCountPieces(board, color);
  const theirs = fanoCountPieces(board, enemy);
  if (theirs === 0) return MATE;
  if (mine === 0) return -MATE;
  let score = (mine - theirs) * 100;
  const mineTurns = myTurns ?? fanoLegalTurns(board, color);
  const theirTurns = fanoLegalTurns(board, enemy);
  score += (mineTurns.length - theirTurns.length) * 2;
  // The biggest capture each side could make next turn: initiative.
  const bestCap = (ts: FanoTurn[]): number =>
    ts.reduce((m, t) => Math.max(m, t.captures), 0);
  score += (bestCap(mineTurns) - bestCap(theirTurns)) * 9;
  // Strong points (with diagonals) are the board's crossroads.
  let strong = 0;
  for (const sq of STRONG_POINTS) {
    const v = board[sq] ?? 0;
    if (v === color) strong += 1;
    else if (v === enemy) strong -= 1;
  }
  score += strong * 2;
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
  if (fanoCountPieces(board, enemy) === 0) return MATE - ply;
  if (fanoCountPieces(board, color) === 0) return -MATE + ply;
  const turns = fanoLegalTurns(board, color);
  if (turns.length === 0) return -MATE + ply; // no move: loses
  if (depth === 0) return evaluate(board, color, turns);
  turns.sort((a, b) => b.captures - a.captures);
  let best = -Infinity;
  let a = alpha;
  for (const t of turns) {
    const next = applyTurnDirect(board, t, color);
    const s = -negamax(next, enemy, depth - 1, -beta, -a, ply + 1, ctx);
    if (s > best) best = s;
    if (s > a) a = s;
    if (a >= beta) break;
  }
  return best;
}

function applyTurnDirect(board: number[], turn: FanoTurn, color: 1 | 2): number[] {
  const next = [...board];
  for (const step of turn.steps) {
    const from = sqXY(step.from);
    const to = sqXY(step.to);
    next[fanoIdx(to.x, to.y)] = color;
    next[fanoIdx(from.x, from.y)] = 0;
    for (const cap of step.captured) next[cap] = 0;
  }
  return next;
}

/**
 * Lia chooses her Fanorona turn for `color`. Easy looks one turn ahead
 * (and loves a big capture); normal searches three turns; hard
 * iterative-deepens to five under a 1.5s deadline.
 */
export function chooseFanoronaMove(
  board: number[],
  color: 1 | 2,
  difficulty: FanoDifficulty = "normal",
): FanoTurn | null {
  const turns = fanoLegalTurns(board, color);
  if (turns.length === 0) return null;
  const enemy = color === 1 ? 2 : 1;
  turns.sort((a, b) => b.captures - a.captures);

  const scoreRoot = (
    order: FanoTurn[],
    depth: number,
    ctx: SearchCtx,
    noise: number,
  ): FanoTurn => {
    let best: FanoTurn = order[0]!;
    let bestScore = -Infinity;
    let alpha = -Infinity;
    for (const t of order) {
      const next = applyTurnDirect(board, t, color);
      let s: number;
      if (fanoCountPieces(next, enemy) === 0) s = MATE - 1;
      else if (depth <= 1) s = -evaluate(next, enemy);
      else s = -negamax(next, enemy, depth - 1, -Infinity, -alpha, 1, ctx);
      if (noise > 0) s += Math.random() * noise;
      if (s > bestScore) {
        bestScore = s;
        best = t;
      }
      if (s > alpha) alpha = s;
    }
    return best;
  };

  if (difficulty === "easy") {
    return scoreRoot(turns, 1, { nodes: 0, deadline: Infinity }, 60);
  }
  if (difficulty === "normal") {
    // Depth 3, but deadline-guarded: a dense paika position (no
    // captures anywhere, a hundred quiet turns) must not stall.
    const ctx: SearchCtx = { nodes: 0, deadline: Date.now() + 1200 };
    try {
      return scoreRoot(turns, 3, ctx, 2);
    } catch (e) {
      if (e !== ABORT) throw e;
      return scoreRoot(turns, 1, { nodes: 0, deadline: Infinity }, 2);
    }
  }
  const ctx: SearchCtx = { nodes: 0, deadline: Date.now() + 1500 };
  let order = [...turns];
  let best: FanoTurn = order[0]!;
  for (let depth = 2; depth <= 5; depth += 1) {
    try {
      best = scoreRoot(order, depth, ctx, 0);
      order = [best, ...order.filter((t) => t !== best)];
    } catch (e) {
      if (e !== ABORT) throw e;
      break;
    }
    if (Date.now() > ctx.deadline) break;
  }
  return best;
}
