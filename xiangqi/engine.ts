// Chinese chess (中国象棋 / Xiangqi) engine for 星罗棋境.
//
// Rules implemented in full: the general (将) is confined to the palace,
// advisors (士) move one point diagonally inside the palace, elephants (象)
// move exactly two points diagonally, may not cross the river, and are
// blocked by a piece on the midpoint (塞象眼); knights (马) are hobbled by
// an adjacent piece on the orthogonal first step (蹩马腿); cannons (炮)
// capture only over exactly one screen (隔子打); pawns (兵) gain sideways
// steps after crossing the river; and the two generals may never face each
// other on an open file (将帅照面) — the "flying general" capture is part
// of move generation, and any move that leaves the generals facing is
// illegal, as is any move that leaves the own general under attack.
// A side with no legal move loses (将死 if in check, 困毙 if stalemated —
// unlike international chess, stalemate is a loss in xiangqi).
//
// The public interface works in a FEN-like string (placement rows from
// Black's back rank to Red's, uppercase = Red) plus UCI-like moves in
// board coordinates: files a–i left→right from Red's side, ranks 0–9
// from Red's back rank (rank 0) to Black's back rank (rank 9).
// Lia's strength is a node budget, the same tiers as the chess module:
// easy 5k, normal 25k, hard 120k searched nodes.

export type Difficulty = "easy" | "normal" | "hard";

export const XQ_NODE_BUDGET: Record<Difficulty, number> = {
  easy: 5_000,
  normal: 25_000,
  hard: 120_000,
};

export const XQ_INITIAL_FEN =
  "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w";

/* ------------------------------ board ------------------------------ */
// Board array: index = row * 9 + file. Row 0 is Black's back rank (the
// top of the board from Red's viewpoint), row 9 is Red's back rank.
// Pieces are single letters: uppercase Red, lowercase Black.
// K 将 A 士 B 象 N 马 R 车 C 炮 P 兵.

const FILES = "abcdefghi";

function idx(file: number, row: number): number {
  return row * 9 + file;
}
function inBoard(file: number, row: number): boolean {
  return file >= 0 && file <= 8 && row >= 0 && row <= 9;
}
function isRed(piece: string): boolean {
  return piece === piece.toUpperCase();
}
function sqName(file: number, row: number): string {
  return `${FILES[file] ?? "?"}${9 - row}`;
}
function parseSq(sq: string): { file: number; row: number } | null {
  const file = FILES.indexOf(sq[0] ?? "");
  const rank = Number(sq[1]);
  if (file < 0 || !Number.isInteger(rank) || rank < 0 || rank > 9) return null;
  return { file, row: 9 - rank };
}

interface Position {
  board: string[];
  redTurn: boolean;
}

function parseFen(fen: string): Position {
  const [placement = "", side = "w"] = fen.trim().split(/\s+/);
  const board = new Array<string>(90).fill("");
  const rows = placement.split("/");
  rows.forEach((rowStr, row) => {
    let file = 0;
    for (const ch of rowStr) {
      if (ch >= "1" && ch <= "9") {
        file += Number(ch);
      } else {
        if (inBoard(file, row)) board[idx(file, row)] = ch;
        file += 1;
      }
    }
  });
  return { board, redTurn: side !== "b" };
}

function toFen(pos: Position): string {
  const rows: string[] = [];
  for (let row = 0; row < 10; row += 1) {
    let out = "";
    let empty = 0;
    for (let file = 0; file < 9; file += 1) {
      const piece = pos.board[idx(file, row)] ?? "";
      if (!piece) {
        empty += 1;
      } else {
        if (empty > 0) out += String(empty);
        empty = 0;
        out += piece;
      }
    }
    if (empty > 0) out += String(empty);
    rows.push(out);
  }
  return `${rows.join("/")} ${pos.redTurn ? "w" : "b"}`;
}

export function xqPositionKey(fen: string): string {
  const [placement = "", side = "w"] = fen.trim().split(/\s+/);
  return `${placement} ${side}`;
}

export function xqSideToMove(fen: string): "w" | "b" {
  return fen.trim().split(/\s+/)[1] === "b" ? "b" : "w";
}

/* --------------------------- move generation --------------------------- */

export interface XqMove {
  from: string;
  to: string;
  uci: string;
}

const ORTHO: ReadonlyArray<readonly [number, number]> = [
  [1, 0],
  [-1, 0],
  [0, 1],
  [0, -1],
];
const DIAG: ReadonlyArray<readonly [number, number]> = [
  [1, 1],
  [1, -1],
  [-1, 1],
  [-1, -1],
];

function inPalace(file: number, row: number, red: boolean): boolean {
  if (file < 3 || file > 5) return false;
  return red ? row >= 7 && row <= 9 : row >= 0 && row <= 2;
}

/** Pseudo-legal moves for the piece on (file,row); check-filtering happens in legalMoveList. */
function pseudoMoves(board: string[], file: number, row: number): Array<[number, number]> {
  const piece = board[idx(file, row)] ?? "";
  if (!piece) return [];
  const red = isRed(piece);
  const type = piece.toUpperCase();
  const out: Array<[number, number]> = [];
  const ownAt = (f: number, r: number): boolean => {
    const p = board[idx(f, r)] ?? "";
    return p !== "" && isRed(p) === red;
  };
  const freeOrCapture = (f: number, r: number): boolean =>
    inBoard(f, r) && !ownAt(f, r);

  if (type === "K") {
    for (const [df, dr] of ORTHO) {
      const f = file + df;
      const r = row + dr;
      if (inPalace(f, r, red) && freeOrCapture(f, r)) out.push([f, r]);
    }
    // Flying general: along an open file the general "captures" the
    // opposing general — this both allows the capture itself and makes
    // facing generals count as an attack in the legality filter.
    const step = red ? -1 : 1;
    let r = row + step;
    while (inBoard(file, r)) {
      const p = board[idx(file, r)] ?? "";
      if (p) {
        if (p.toUpperCase() === "K" && isRed(p) !== red) out.push([file, r]);
        break;
      }
      r += step;
    }
  } else if (type === "A") {
    for (const [df, dr] of DIAG) {
      const f = file + df;
      const r = row + dr;
      if (inPalace(f, r, red) && freeOrCapture(f, r)) out.push([f, r]);
    }
  } else if (type === "B") {
    for (const [df, dr] of DIAG) {
      const f = file + df * 2;
      const r = row + dr * 2;
      if (!inBoard(f, r)) continue;
      // Elephants may not cross the river.
      if (red ? r < 5 : r > 4) continue;
      // The midpoint (象眼) must be empty.
      if ((board[idx(file + df, row + dr)] ?? "") !== "") continue;
      if (freeOrCapture(f, r)) out.push([f, r]);
    }
  } else if (type === "N") {
    // Knight: one point orthogonally (the leg — must be empty), then one
    // point diagonally outward.
    for (const [df, dr] of ORTHO) {
      const legF = file + df;
      const legR = row + dr;
      if (!inBoard(legF, legR)) continue;
      if ((board[idx(legF, legR)] ?? "") !== "") continue; // 蹩马腿
      const turns: ReadonlyArray<readonly [number, number]> =
        df !== 0 ? [[0, 1], [0, -1]] : [[1, 0], [-1, 0]];
      for (const [tf, tr] of turns) {
        const f = legF + df + tf;
        const r = legR + dr + tr;
        if (freeOrCapture(f, r)) out.push([f, r]);
      }
    }
  } else if (type === "R" || type === "C") {
    for (const [df, dr] of ORTHO) {
      let f = file + df;
      let r = row + dr;
      let screens = 0;
      while (inBoard(f, r)) {
        const p = board[idx(f, r)] ?? "";
        if (type === "R") {
          if (!p) {
            out.push([f, r]);
          } else {
            if (isRed(p) !== red) out.push([f, r]);
            break;
          }
        } else {
          // Cannon: quiet moves only before the screen; a capture needs
          // exactly one screen between cannon and target.
          if (!p) {
            if (screens === 0) out.push([f, r]);
          } else if (screens === 0) {
            screens = 1;
          } else {
            if (isRed(p) !== red) out.push([f, r]);
            break;
          }
        }
        f += df;
        r += dr;
      }
    }
  } else if (type === "P") {
    const forward = red ? -1 : 1;
    if (freeOrCapture(file, row + forward)) out.push([file, row + forward]);
    // Sideways steps only after crossing the river.
    const crossed = red ? row <= 4 : row >= 5;
    if (crossed) {
      if (freeOrCapture(file - 1, row)) out.push([file - 1, row]);
      if (freeOrCapture(file + 1, row)) out.push([file + 1, row]);
    }
  }
  return out;
}

function findGeneral(board: string[], red: boolean): number {
  const target = red ? "K" : "k";
  return board.indexOf(target);
}

/** Is the general of `red` under attack (including facing the other general)? */
function generalAttacked(board: string[], red: boolean): boolean {
  const gi = findGeneral(board, red);
  if (gi < 0) return true;
  const gf = gi % 9;
  const gr = Math.floor(gi / 9);
  const enemy = (p: string): boolean => p !== "" && isRed(p) !== red;

  // Rooks, cannons and the opposing general along the four straight lines:
  // a rook or a facing general attacks with no piece between, a cannon
  // with exactly one screen between.
  for (const [df, dr] of ORTHO) {
    let f = gf + df;
    let r = gr + dr;
    let screens = 0;
    while (inBoard(f, r)) {
      const p = board[idx(f, r)] ?? "";
      if (p) {
        if (enemy(p)) {
          const t = p.toUpperCase();
          if (screens === 0 && (t === "R" || (df === 0 && t === "K"))) return true;
          if (screens === 1 && t === "C") return true;
        }
        screens += 1;
        if (screens > 1) break;
      }
      f += df;
      r += dr;
    }
  }

  // Knights: a knight on a knight-move square attacks unless its leg —
  // the orthogonal neighbour on the long leg's side — is occupied.
  const knightOffsets: ReadonlyArray<readonly [number, number]> = [
    [1, 2], [2, 1], [-1, 2], [-2, 1],
    [1, -2], [2, -1], [-1, -2], [-2, -1],
  ];
  for (const [df, dr] of knightOffsets) {
    const f = gf + df;
    const r = gr + dr;
    if (!inBoard(f, r)) continue;
    const p = board[idx(f, r)] ?? "";
    if (!enemy(p) || p.toUpperCase() !== "N") continue;
    const legF = Math.abs(df) === 2 ? f - Math.sign(df) : f;
    const legR = Math.abs(dr) === 2 ? r - Math.sign(dr) : r;
    if ((board[idx(legF, legR)] ?? "") === "") return true;
  }

  // Pawns: one step ahead of the pawn, or sideways once it has crossed.
  const enemyRed = !red;
  const aheadRow = enemyRed ? gr + 1 : gr - 1; // a red pawn attacks upward (row-1)
  if (inBoard(gf, aheadRow)) {
    const p = board[idx(gf, aheadRow)] ?? "";
    if (enemy(p) && p.toUpperCase() === "P") return true;
  }
  for (const df of [1, -1]) {
    const f = gf + df;
    if (!inBoard(f, gr)) continue;
    const p = board[idx(f, gr)] ?? "";
    if (!enemy(p) || p.toUpperCase() !== "P") continue;
    const crossed = enemyRed ? gr <= 4 : gr >= 5;
    if (crossed) return true;
  }
  return false;
}

export function xqGeneralAttacked(fen: string, red: boolean): boolean {
  return generalAttacked(parseFen(fen).board, red);
}

/**
 * Split the side-to-move's pseudo-legal moves into `legal` ones and
 * `blocked` ones — moves that obey the piece's own movement rules but are
 * illegal because they would leave the own general under attack (an
 * absolute pin, most often a cannon or rook line through the palace).
 * Blocked moves are never playable; the client shows them greyed out so a
 * pinned piece doesn't look like the board forgot its moves.
 */
function classifiedMoves(pos: Position): { legal: XqMove[]; blocked: XqMove[] } {
  const { board, redTurn } = pos;
  const legal: XqMove[] = [];
  const blocked: XqMove[] = [];
  for (let i = 0; i < 90; i += 1) {
    const piece = board[i] ?? "";
    if (!piece || isRed(piece) !== redTurn) continue;
    const f = i % 9;
    const r = Math.floor(i / 9);
    for (const [tf, tr] of pseudoMoves(board, f, r)) {
      const next = board.slice();
      next[idx(tf, tr)] = piece;
      next[i] = "";
      const from = sqName(f, r);
      const to = sqName(tf, tr);
      const move: XqMove = { from, to, uci: `${from}${to}` };
      if (generalAttacked(next, redTurn)) blocked.push(move);
      else legal.push(move);
    }
  }
  return { legal, blocked };
}

function legalMoveList(pos: Position): XqMove[] {
  return classifiedMoves(pos).legal;
}

/**
 * Moves the side to move could make by movement rules alone but may not,
 * because the own general would be left under attack. Display-only: the
 * client greys these squares out instead of silently omitting them.
 */
export function xqBlockedMoves(fen: string): XqMove[] {
  const pos = parseFen(fen);
  if (findGeneral(pos.board, true) < 0 || findGeneral(pos.board, false) < 0) {
    return [];
  }
  return classifiedMoves(pos).blocked;
}

export function xqLegalMoves(fen: string): XqMove[] {
  const pos = parseFen(fen);
  if (findGeneral(pos.board, true) < 0 || findGeneral(pos.board, false) < 0) {
    return [];
  }
  return legalMoveList(pos);
}

/** Apply a UCI move if it is legal; returns the new FEN or null. */
export function xqApplyMove(fen: string, uci: string): string | null {
  const pos = parseFen(fen);
  const from = parseSq(uci.slice(0, 2));
  const to = parseSq(uci.slice(2, 4));
  if (!from || !to) return null;
  const legal = legalMoveList(pos);
  const match = legal.find((m) => m.uci === uci);
  if (!match) return null;
  const piece = pos.board[idx(from.file, from.row)] ?? "";
  pos.board[idx(to.file, to.row)] = piece;
  pos.board[idx(from.file, from.row)] = "";
  pos.redTurn = !pos.redTurn;
  return toFen(pos);
}

/* ------------------------------ game end ------------------------------ */

export type XqEnd =
  | { kind: "checkmate"; winnerRed: boolean }
  | { kind: "stalemate"; winnerRed: boolean }
  | { kind: "draw"; reason: "threefold" | "material" };

/** Does either side still have a piece that can give check? */
function hasAttackingPieces(board: string[], red: boolean): boolean {
  for (const p of board) {
    if (!p || isRed(p) !== red) continue;
    const t = p.toUpperCase();
    if (t === "R" || t === "N" || t === "C" || t === "P") return true;
  }
  return false;
}

export function xqGameEnd(fen: string, repetitions: number): XqEnd | null {
  const pos = parseFen(fen);
  const moves = legalMoveList(pos);
  if (moves.length === 0) {
    const inCheck = generalAttacked(pos.board, pos.redTurn);
    return inCheck
      ? { kind: "checkmate", winnerRed: !pos.redTurn }
      : { kind: "stalemate", winnerRed: !pos.redTurn };
  }
  if (repetitions >= 3) return { kind: "draw", reason: "threefold" };
  if (!hasAttackingPieces(pos.board, true) && !hasAttackingPieces(pos.board, false)) {
    return { kind: "draw", reason: "material" };
  }
  return null;
}

/* ------------------------------- engine ------------------------------- */

const VALUE: Record<string, number> = {
  K: 100_000,
  R: 600,
  N: 270,
  C: 300,
  B: 120,
  A: 120,
  P: 60,
};

// Pawn bonus by advancement (rows from Red's perspective: red pawns move
// toward row 0). Crossed-river pawns are worth much more.
function pawnBonus(_board: string[], i: number, red: boolean): number {
  const row = Math.floor(i / 9);
  const file = i % 9;
  const advance = red ? 9 - row : row; // 0 at own back rank, 9 at the far end
  let bonus = advance * 6;
  const crossed = red ? row <= 4 : row >= 5;
  if (crossed) {
    bonus += 60;
    // Central files and deeper penetration are stronger.
    bonus += (4 - Math.abs(4 - file)) * 4 + advance * 4;
  }
  return bonus;
}

function evaluate(board: string[]): number {
  // Score from Red's perspective.
  let score = 0;
  for (let i = 0; i < 90; i += 1) {
    const p = board[i] ?? "";
    if (!p) continue;
    const t = p.toUpperCase();
    let v = VALUE[t] ?? 0;
    if (t === "P") v += pawnBonus(board, i, isRed(p));
    score += isRed(p) ? v : -v;
  }
  return score;
}

interface SearchState {
  nodes: number;
  budget: number;
}

class BudgetOut extends Error {}

function orderedMoves(pos: Position, moves: XqMove[]): XqMove[] {
  const scored = moves.map((m) => {
    const from = parseSq(m.from);
    const to = parseSq(m.to);
    let s = 0;
    if (from && to) {
      const victim = pos.board[idx(to.file, to.row)] ?? "";
      if (victim) s = 10_000 + (VALUE[victim.toUpperCase()] ?? 0) * 10 - (VALUE[(pos.board[idx(from.file, from.row)] ?? "").toUpperCase()] ?? 0);
    }
    return { m, s };
  });
  scored.sort((a, b) => b.s - a.s);
  return scored.map((x) => x.m);
}

function applyOnBoard(pos: Position, m: XqMove): Position {
  const from = parseSq(m.from);
  const to = parseSq(m.to);
  if (!from || !to) return pos;
  const board = pos.board.slice();
  board[idx(to.file, to.row)] = board[idx(from.file, from.row)] ?? "";
  board[idx(from.file, from.row)] = "";
  return { board, redTurn: !pos.redTurn };
}

const MATE_SCORE = 900_000;

function quiescence(pos: Position, alpha: number, beta: number, st: SearchState, ply: number): number {
  st.nodes += 1;
  if (st.nodes > st.budget) throw new BudgetOut();
  const stand = (pos.redTurn ? 1 : -1) * evaluate(pos.board);
  if (ply > 8) return stand;
  let best = stand;
  if (stand >= beta) return stand;
  if (stand > alpha) alpha = stand;
  const captures = legalMoveList(pos).filter((m) => {
    const to = parseSq(m.to);
    return to !== null && (pos.board[idx(to.file, to.row)] ?? "") !== "";
  });
  for (const m of orderedMoves(pos, captures)) {
    const score = -quiescence(applyOnBoard(pos, m), -beta, -alpha, st, ply + 1);
    if (score > best) best = score;
    if (score > alpha) alpha = score;
    if (alpha >= beta) break;
  }
  return best;
}

function negamax(pos: Position, depth: number, alpha: number, beta: number, st: SearchState, ply: number): number {
  st.nodes += 1;
  if (st.nodes > st.budget) throw new BudgetOut();
  if (depth <= 0) return quiescence(pos, alpha, beta, st, ply);
  const moves = legalMoveList(pos);
  if (moves.length === 0) {
    // Checkmate or stalemate: the side to move loses in xiangqi.
    return -MATE_SCORE + ply;
  }
  let best = -Infinity;
  for (const m of orderedMoves(pos, moves)) {
    const score = -negamax(applyOnBoard(pos, m), depth - 1, -beta, -alpha, st, ply + 1);
    if (score > best) best = score;
    if (score > alpha) alpha = score;
    if (alpha >= beta) break;
  }
  return best;
}

/**
 * Pick Lia's move at the given difficulty (node budget). Iterative
 * deepening keeps the best fully-searched move when the budget runs out;
 * on easy, a little randomness among near-best root moves keeps games
 * human. Returns null when there is no legal move.
 */
export function chooseXiangqiMove(
  fen: string,
  difficulty: Difficulty,
): { uci: string } | null {
  const pos = parseFen(fen);
  const moves = legalMoveList(pos);
  if (moves.length === 0) return null;
  if (moves.length === 1) return { uci: moves[0]!.uci };

  const budget = XQ_NODE_BUDGET[difficulty];
  const st: SearchState = { nodes: 0, budget };
  let bestMove: XqMove | null = null;
  let bestScore = -Infinity;
  let rootScores: Array<{ m: XqMove; s: number }> = [];

  for (let depth = 1; depth <= 12; depth += 1) {
    try {
      let alpha = -Infinity;
      let iterBest: XqMove | null = null;
      let iterBestScore = -Infinity;
      const iterScores: Array<{ m: XqMove; s: number }> = [];
      for (const m of orderedMoves(pos, moves)) {
        const score = -negamax(applyOnBoard(pos, m), depth - 1, -Infinity, -alpha === -Infinity ? Infinity : -alpha, st, 1);
        iterScores.push({ m, s: score });
        if (score > iterBestScore) {
          iterBestScore = score;
          iterBest = m;
        }
        if (score > alpha) alpha = score;
      }
      bestMove = iterBest;
      bestScore = iterBestScore;
      rootScores = iterScores;
      if (bestScore > MATE_SCORE - 100) break;
    } catch (e) {
      if (!(e instanceof BudgetOut)) throw e;
      break;
    }
  }

  if (!bestMove) return { uci: moves[0]!.uci };

  if (difficulty === "easy" && rootScores.length > 1) {
    // Easy Lia sometimes picks a merely-decent move instead of the best.
    const decent = rootScores.filter((x) => x.s >= bestScore - 120);
    if (decent.length > 1 && Math.random() < 0.55) {
      const pick = decent[Math.floor(Math.random() * decent.length)]!;
      return { uci: pick.m.uci };
    }
  }
  return { uci: bestMove.uci };
}
