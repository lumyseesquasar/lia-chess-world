// Quarto （奎托棋） rules + Lia's move-choosing logic.
//
// Board: 4x4, stored as number[16], row-major (index = y * 4 + x).
// -1 = empty; otherwise a piece id 0..15 whose four bits are the four
// attributes: bit0 tall(1)/short(0), bit1 dark(1)/light(0),
// bit2 round(1)/square(0), bit3 solid(1)/hollow(0). (The bitboard
// encoding follows the classic Quarto solvers, e.g. the open-source
// ChokerJoker engine: four attribute planes make a winning line a
// couple of AND operations.)
//
// A turn is two half-moves: place the piece your opponent handed you,
// then choose a piece to hand back. Whoever places the piece that
// completes a line of four sharing one attribute value wins. The game
// row's `blackPlayer` names who gives the very first piece (and so
// "moves first"); turns then alternate. The state also tracks
// `current`: the piece waiting to be placed (-1 only before the first
// give of the game).
//
// Lia searches the compound (place, give) action with alpha-beta.
// The evaluation borrows ChokerJoker's "strangler" idea: what matters
// most is how many SAFE pieces remain — pieces that would not complete
// a line if handed over. When the safe pieces run out, someone is
// forced to hand over a loaded piece; the parity of the safe count
// decides who gets squeezed, so the leaf score tracks it, alongside
// immediate wins-in-hand and the threat lines themselves. Hard Lia
// iterative-deepens under a 1.5s deadline; perfect Quarto is a draw,
// so her edge comes from never blundering and strangling the user's
// safe replies.

export type QuartoDifficulty = "easy" | "normal" | "hard";

export const QUARTO_CELLS = 16;

/** One ply: a placement (null for the opening give) plus the piece
 * handed to the opponent (null when the placement ended the game). */
export interface QuartoPly {
  place: number | null;
  give: number | null;
  /** Player identity: 1 = user, 2 = Lia. */
  player: 1 | 2;
}

export function quartoEmptyBoard(): number[] {
  return new Array<number>(QUARTO_CELLS).fill(-1);
}

const LINES: ReadonlyArray<readonly [number, number, number, number]> = [
  [0, 1, 2, 3],
  [4, 5, 6, 7],
  [8, 9, 10, 11],
  [12, 13, 14, 15],
  [0, 4, 8, 12],
  [1, 5, 9, 13],
  [2, 6, 10, 14],
  [3, 7, 11, 15],
  [0, 5, 10, 15],
  [3, 6, 9, 12],
];

const ATTR_NAMES: ReadonlyArray<readonly [string, string]> = [
  ["高个", "矮个"],
  ["深色", "浅色"],
  ["圆形", "方形"],
  ["实心", "空心"],
];

/**
 * If a line of four shares an attribute value, return a Chinese label
 * for the shared attribute (e.g. "同为高个"); otherwise null.
 */
export function quartoWinInfo(board: number[]): string | null {
  for (const line of LINES) {
    const [a, b, c, d] = line;
    const pa = board[a]!;
    const pb = board[b]!;
    const pc = board[c]!;
    const pd = board[d]!;
    if (pa < 0 || pb < 0 || pc < 0 || pd < 0) continue;
    const allSet = pa & pb & pc & pd;
    const allClear = ~pa & ~pb & ~pc & ~pd & 0xf;
    const shared = allSet | allClear;
    for (let bit = 0; bit < 4; bit += 1) {
      if (shared & (1 << bit)) {
        const names = ATTR_NAMES[bit]!;
        return `同为${allSet & (1 << bit) ? names[0] : names[1]}`;
      }
    }
  }
  return null;
}

export function quartoWinner(board: number[]): boolean {
  return quartoWinInfo(board) !== null;
}

function usedPieces(board: number[]): boolean[] {
  const used = new Array<boolean>(16).fill(false);
  for (const v of board) if (v >= 0) used[v] = true;
  return used;
}

/** Pieces neither on the board nor in hand. */
export function quartoUnused(board: number[], inHand: number): number[] {
  const used = usedPieces(board);
  const out: number[] = [];
  for (let p = 0; p < 16; p += 1) {
    if (!used[p] && p !== inHand) out.push(p);
  }
  return out;
}

interface Threat {
  /** The empty cell of the line. */
  cell: number;
  /** (bit, value) pairs that complete the line. */
  attrs: Array<readonly [number, number]>;
}

/** Lines with exactly three pieces that agree on at least one attribute. */
function threats(board: number[]): Threat[] {
  const out: Threat[] = [];
  for (const line of LINES) {
    let filled = 0;
    let empty = -1;
    let andAll = 0xf;
    let orAll = 0;
    for (const cell of line) {
      const v = board[cell]!;
      if (v < 0) {
        empty = cell;
      } else {
        filled += 1;
        andAll &= v;
        orAll |= v;
      }
    }
    if (filled !== 3 || empty < 0) continue;
    // Attributes the three pieces agree on: bit set in all (andAll) or
    // clear in all (bit never appears in orAll).
    const attrs: Array<readonly [number, number]> = [];
    for (let bit = 0; bit < 4; bit += 1) {
      if (andAll & (1 << bit)) attrs.push([bit, 1] as const);
      else if (!(orAll & (1 << bit))) attrs.push([bit, 0] as const);
    }
    if (attrs.length > 0) out.push({ cell: empty, attrs });
  }
  return out;
}

function completes(piece: number, t: Threat): boolean {
  return t.attrs.some(([bit, val]) => ((piece >> bit) & 1) === val);
}

/** Would placing `piece` anywhere win immediately? Returns the cell. */
export function quartoWinningCell(board: number[], piece: number): number | null {
  for (const t of threats(board)) {
    if (completes(piece, t)) return t.cell;
  }
  return null;
}

/* --------------------------------- AI --------------------------------- */

const MATE = 1_000_000;
const ABORT = Symbol("quarto-budget-abort");

interface SearchCtx {
  nodes: number;
  deadline: number;
}

/**
 * Leaf evaluation from the perspective of the player about to place
 * `inHand`. The strangler terms dominate: a piece in hand that
 * completes a line is a win about to happen; an empty safe pool means
 * the placer, after placing, must hand over a loaded piece and lose.
 */
function evaluate(board: number[], inHand: number): number {
  const ts = threats(board);
  if (inHand >= 0 && ts.some((t) => completes(inHand, t))) return 900_000;
  const unused = quartoUnused(board, inHand);
  let dangerous = 0;
  for (const p of unused) {
    if (ts.some((t) => completes(p, t))) dangerous += 1;
  }
  const safe = unused.length - dangerous;
  if (safe === 0 && dangerous > 0) return -900_000;
  let score = ts.length * 5;
  // Parity of the safe pool: the placer gives first, so an odd safe
  // count means the opponent makes the last safe give and gets squeezed.
  score += safe % 2 === 1 ? 60 : -60;
  score -= dangerous * 3;
  // Two-in-a-line foundations, a mild building signal.
  for (const line of LINES) {
    let filled = 0;
    let andAll = 0xf;
    let orAll = 0;
    for (const cell of line) {
      const v = board[cell]!;
      if (v >= 0) {
        filled += 1;
        andAll &= v;
        orAll |= v;
      }
    }
    if (filled === 2 && (andAll | (~orAll & 0xf)) !== 0) score += 2;
  }
  return score;
}

function emptyCells(board: number[]): number[] {
  const out: number[] = [];
  for (let i = 0; i < QUARTO_CELLS; i += 1) if (board[i] === -1) out.push(i);
  return out;
}

/**
 * Negamax over compound (place, give) plies, from the perspective of
 * the player who must place `inHand`. Depth counts plies.
 */
function negamax(
  board: number[],
  inHand: number,
  depth: number,
  alpha: number,
  beta: number,
  ply: number,
  ctx: SearchCtx,
): number {
  ctx.nodes += 1;
  if ((ctx.nodes & 255) === 0 && Date.now() > ctx.deadline) throw ABORT;
  if (depth === 0) return evaluate(board, inHand);

  const cells = emptyCells(board);
  if (cells.length === 0) return 0; // board full: draw
  const winCell = quartoWinningCell(board, inHand);
  if (winCell !== null) return MATE - ply;

  let best = -Infinity;
  let a = alpha;
  // Order placements: ones creating threats first (they squeeze the
  // safe pool), judged by the threat count after placing.
  const ordered = cells
    .map((cell) => {
      board[cell] = inHand;
      const t = threats(board).length;
      board[cell] = -1;
      return { cell, t };
    })
    .sort((x, y) => y.t - x.t);
  for (const { cell } of ordered) {
    board[cell] = inHand;
    const unused = quartoUnused(board, -1);
    let value: number;
    if (unused.length === 0) {
      value = 0; // placed the last piece without winning: draw
    } else if (depth === 1) {
      // After my give, the opponent places: evaluate from their side.
      let bestGive = -Infinity;
      for (const g of unused) {
        const v = -evaluate(board, g);
        if (v > bestGive) bestGive = v;
      }
      value = bestGive;
    } else {
      let bestGive = -Infinity;
      let ga = -Infinity;
      for (const g of unused) {
        const v = -negamax(board, g, depth - 1, -beta, -ga, ply + 1, ctx);
        if (v > bestGive) bestGive = v;
        if (v > ga) ga = v;
        if (ga >= beta) break;
      }
      value = bestGive;
    }
    board[cell] = -1;
    if (value > best) best = value;
    if (value > a) a = value;
    if (a >= beta) break;
  }
  return best;
}

export interface QuartoChoice {
  place: number | null;
  give: number | null;
}

/** Root search: best (place, give) for the player holding `inHand`. */
function searchRoot(
  board: number[],
  inHand: number,
  depth: number,
  ctx: SearchCtx,
): QuartoChoice | null {
  const cells = emptyCells(board);
  if (cells.length === 0) return null;
  const winCell = quartoWinningCell(board, inHand);
  if (winCell !== null) return { place: winCell, give: null };

  let best: QuartoChoice | null = null;
  let bestValue = -Infinity;
  let alpha = -Infinity;
  for (const cell of cells) {
    board[cell] = inHand;
    const unused = quartoUnused(board, -1);
    if (unused.length === 0) {
      if (0 > bestValue) {
        bestValue = 0;
        best = { place: cell, give: null };
      }
      board[cell] = -1;
      continue;
    }
    for (const g of unused) {
      const v =
        depth <= 1
          ? -evaluate(board, g)
          : -negamax(board, g, depth - 1, -Infinity, -alpha, 1, ctx);
      if (v > bestValue) {
        bestValue = v;
        best = { place: cell, give: g };
      }
      if (v > alpha) alpha = v;
    }
    board[cell] = -1;
  }
  return best;
}

/** Score every candidate give at one fixed search depth. */
function bestGiveAtDepth(
  board: number[],
  unused: number[],
  depth: number,
  ctx: SearchCtx,
): QuartoChoice | null {
  let best: QuartoChoice | null = null;
  let bestValue = -Infinity;
  for (const g of unused) {
    const v = -negamax(board, g, depth, -Infinity, Infinity, 1, ctx);
    if (v > bestValue) {
      bestValue = v;
      best = { place: null, give: g };
    }
  }
  return best;
}

/** Choose only a piece to give (the opening move of the game). */
function chooseGiveOnly(
  board: number[],
  difficulty: QuartoDifficulty,
): QuartoChoice | null {
  const unused = quartoUnused(board, -1);
  const first = unused[0];
  if (first === undefined) return null;
  if (difficulty === "easy") {
    const pick = unused[Math.floor(Math.random() * unused.length)] ?? first;
    return { place: null, give: pick };
  }
  if (difficulty === "normal") {
    return bestGiveAtDepth(board, unused, 2, { nodes: 0, deadline: Infinity });
  }
  // Hard: iterative deepening under the deadline — the empty-board
  // opening branches too widely for a blind deep search.
  const ctx: SearchCtx = { nodes: 0, deadline: Date.now() + 1500 };
  let best = bestGiveAtDepth(board, unused, 1, { nodes: 0, deadline: Infinity });
  for (let depth = 2; depth <= 5; depth += 1) {
    try {
      const choice = bestGiveAtDepth(board, unused, depth, ctx);
      if (choice) best = choice;
    } catch (e) {
      if (e !== ABORT) throw e;
      break;
    }
    if (Date.now() > ctx.deadline) break;
  }
  return best ?? { place: null, give: first };
}

/**
 * Lia chooses her Quarto turn: place `inHand` (or, when inHand is -1,
 * only give the opening piece), then give the next piece. Easy plays
 * one ply with human-sized blind spots — she spots her own win most of
 * the time and usually hands over a safe piece, but not always.
 */
export function chooseQuartoMove(
  board: number[],
  inHand: number,
  difficulty: QuartoDifficulty = "normal",
): QuartoChoice | null {
  const work = [...board];
  const ctx: SearchCtx = { nodes: 0, deadline: Infinity };

  if (inHand < 0) {
    return chooseGiveOnly(work, difficulty);
  }

  if (difficulty === "easy") {
    const cells = emptyCells(work);
    if (cells.length === 0) return null;
    const winCell = quartoWinningCell(work, inHand);
    let place: number;
    if (winCell !== null && Math.random() < 0.65) {
      place = winCell;
    } else {
      place = cells[Math.floor(Math.random() * cells.length)] ?? cells[0]!;
    }
    work[place] = inHand;
    if (quartoWinner(work)) return { place, give: null };
    const unused = quartoUnused(work, -1);
    if (unused.length === 0) return { place, give: null };
    const ts = threats(work);
    const safe = unused.filter((p) => !ts.some((t) => completes(p, t)));
    let give: number;
    if (safe.length > 0 && Math.random() < 0.7) {
      give = safe[Math.floor(Math.random() * safe.length)] ?? safe[0]!;
    } else {
      give = unused[Math.floor(Math.random() * unused.length)] ?? unused[0]!;
    }
    return { place, give };
  }

  if (difficulty === "normal") {
    return searchRoot(work, inHand, 2, ctx);
  }

  // Hard: iterative deepening under a hard deadline; keep the best
  // fully searched depth's choice.
  ctx.deadline = Date.now() + 1500;
  let best = searchRoot(work, inHand, 1, { nodes: 0, deadline: Infinity });
  for (let depth = 2; depth <= 8; depth += 1) {
    try {
      const choice = searchRoot(work, inHand, depth, ctx);
      if (choice) best = choice;
    } catch (e) {
      if (e !== ABORT) throw e;
      break;
    }
    if (Date.now() > ctx.deadline) break;
  }
  return best;
}
