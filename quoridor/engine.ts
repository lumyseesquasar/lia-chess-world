// Quoridor （步步为营） rules + Lia's move-choosing logic.
//
// Board: 9x9 cells. Each side has one pawn and ten walls. Colour 1
// starts at the bottom centre (4, 8) and races to row 0; colour 2
// starts at the top centre (4, 0) and races to row 8. The game row's
// `blackPlayer` says which identity holds colour 1; colour 1 moves
// first. A turn is either a pawn step (one cell orthogonally, walls
// permitting — with the standard jump: facing the opponent pawn, step
// over it, or sidestep diagonally when a wall or the edge blocks the
// jump) or a wall placement. Walls sit on the 8x8 grid of junctions:
// anchor (x, y) covers the junction between cells (x,y), (x+1,y),
// (x,y+1), (x+1,y+1); orientation "h" blocks the two vertical passages
// across that junction line, "v" the two horizontal ones. A wall may
// not overlap or cross another, and may never leave either pawn
// without a path to its goal row. First pawn to reach its goal row
// wins; threefold repetition draws.
//
// State: { p: [pawn1, pawn2] (cell indices), walls: number[64] over
// anchors (0 none, 1 = h, 2 = v), left: [wallsLeft1, wallsLeft2] }.
//
// Lia plays negamax with alpha-beta on the classic evaluation — the
// difference of BFS shortest-path lengths (the approach every
// published Quoridor engine is built on), plus a small term for walls
// in hand. The wall branching factor (~128) is tamed the way the
// literature tames it: inside the search only walls near a pawn or
// cutting a shortest path are considered. Hard Lia iterative-deepens
// under a 1.5s deadline.

export type QuorDifficulty = "easy" | "normal" | "hard";

export const QUOR_SIZE = 9;
const CELLS = QUOR_SIZE * QUOR_SIZE;
const ANCHORS = 64;

export interface QuorState {
  /** Pawn cell indices for colours 1 and 2. */
  p: [number, number];
  /** Anchor grid: 0 = none, 1 = horizontal wall, 2 = vertical wall. */
  walls: number[];
  /** Walls remaining for colours 1 and 2. */
  left: [number, number];
}

const FILES = "abcdefghi";

export function quorIdx(x: number, y: number): number {
  return y * QUOR_SIZE + x;
}
function sqName(x: number, y: number): string {
  return `${FILES[x] ?? "?"}${QUOR_SIZE - y}`;
}
function sqXY(sq: string): { x: number; y: number } {
  return { x: FILES.indexOf(sq[0] ?? ""), y: QUOR_SIZE - Number(sq[1] ?? "0") };
}
function inBounds(x: number, y: number): boolean {
  return x >= 0 && x < QUOR_SIZE && y >= 0 && y < QUOR_SIZE;
}

export function quorInitialState(): QuorState {
  return {
    p: [quorIdx(4, 8), quorIdx(4, 0)],
    walls: new Array<number>(ANCHORS).fill(0),
    left: [10, 10],
  };
}

export function quorSideToMove(moveCount: number): 1 | 2 {
  return moveCount % 2 === 0 ? 1 : 2;
}

export function quorPositionKey(state: QuorState, moveCount: number): string {
  return `${state.p[0]},${state.p[1]}|${state.walls.join("")}|${state.left[0]},${state.left[1]}|${quorSideToMove(moveCount)}`;
}

function goalRow(color: 1 | 2): number {
  return color === 1 ? 0 : QUOR_SIZE - 1;
}

/* ------------------------------ walls ------------------------------ */

function anchorIdx(x: number, y: number): number {
  return y * 8 + x;
}

/** Is the passage from (x, y) in direction (dx, dy) blocked by a wall? */
function wallBlocks(state: QuorState, x: number, y: number, dx: number, dy: number): boolean {
  const w = state.walls;
  if (dy === 1) {
    // Moving down across the junction line below (x, y).
    return (
      (x <= 7 && w[anchorIdx(x, y)] === 1) ||
      (x >= 1 && w[anchorIdx(x - 1, y)] === 1)
    );
  }
  if (dy === -1) return wallBlocks(state, x, y - 1, 0, 1);
  if (dx === 1) {
    return (
      (y <= 7 && w[anchorIdx(x, y)] === 2) ||
      (y >= 1 && w[anchorIdx(x, y - 1)] === 2)
    );
  }
  return wallBlocks(state, x - 1, y, 1, 0);
}

/** BFS shortest path length (in pawn steps) to the goal row. */
export function quorShortestPath(state: QuorState, color: 1 | 2): number {
  const start = state.p[color - 1]!;
  const goal = goalRow(color);
  if (Math.floor(start / QUOR_SIZE) === goal) return 0;
  const dist = new Array<number>(CELLS).fill(-1);
  dist[start] = 0;
  const queue = [start];
  while (queue.length > 0) {
    const u = queue.shift()!;
    const ux = u % QUOR_SIZE;
    const uy = Math.floor(u / QUOR_SIZE);
    for (const [dx, dy] of DIRS) {
      const vx = ux + dx;
      const vy = uy + dy;
      if (!inBounds(vx, vy)) continue;
      const v = quorIdx(vx, vy);
      if (dist[v] !== -1) continue;
      if (wallBlocks(state, ux, uy, dx, dy)) continue;
      dist[v] = dist[u]! + 1;
      if (vy === goal) return dist[v]!;
      queue.push(v);
    }
  }
  return Infinity;
}

const DIRS: ReadonlyArray<readonly [number, number]> = [
  [1, 0],
  [-1, 0],
  [0, 1],
  [0, -1],
];

/**
 * The cheap half of wall legality: inventory, bounds, and no overlap
 * or crossing. The path rule (the expensive BFS half) is separate —
 * the search filters by shape first so it only pays for BFS on the
 * handful of walls it actually considers.
 */
export function quorWallShapeLegal(state: QuorState, color: 1 | 2, ax: number, ay: number, o: 1 | 2): boolean {
  if (state.left[color - 1]! <= 0) return false;
  if (ax < 0 || ax > 7 || ay < 0 || ay > 7) return false;
  const a = anchorIdx(ax, ay);
  if (state.walls[a] !== 0) return false; // occupied or crossed
  if (o === 1) {
    if (ax >= 1 && state.walls[anchorIdx(ax - 1, ay)] === 1) return false;
    if (ax <= 6 && state.walls[anchorIdx(ax + 1, ay)] === 1) return false;
  } else {
    if (ay >= 1 && state.walls[anchorIdx(ax, ay - 1)] === 2) return false;
    if (ay <= 6 && state.walls[anchorIdx(ax, ay + 1)] === 2) return false;
  }
  return true;
}

/** Can `color` legally place the wall (ax, ay, o)? Path rule included. */
export function quorWallLegal(state: QuorState, color: 1 | 2, ax: number, ay: number, o: 1 | 2): boolean {
  if (!quorWallShapeLegal(state, color, ax, ay, o)) return false;
  const next: QuorState = {
    p: state.p,
    walls: [...state.walls],
    left: state.left,
  };
  next.walls[anchorIdx(ax, ay)] = o;
  return (
    quorShortestPath(next, 1) !== Infinity &&
    quorShortestPath(next, 2) !== Infinity
  );
}

function wallCode(ax: number, ay: number, o: 1 | 2): string {
  return `${sqName(ax, ay)}${o === 1 ? "h" : "v"}`;
}

/* --------------------------- move generation --------------------------- */

/** Pawn moves for `color`, as coordinate strings ("e2e3"). */
export function quorPawnMoves(state: QuorState, color: 1 | 2): string[] {
  const me = state.p[color - 1]!;
  const opp = state.p[color === 1 ? 1 : 0]!;
  const mx = me % QUOR_SIZE;
  const my = Math.floor(me / QUOR_SIZE);
  const ox = opp % QUOR_SIZE;
  const oy = Math.floor(opp / QUOR_SIZE);
  const from = sqName(mx, my);
  const out: string[] = [];
  for (const [dx, dy] of DIRS) {
    const nx = mx + dx;
    const ny = my + dy;
    if (!inBounds(nx, ny)) continue;
    if (wallBlocks(state, mx, my, dx, dy)) continue;
    if (nx !== ox || ny !== oy) {
      out.push(`${from}${sqName(nx, ny)}`);
      continue;
    }
    // Facing the opponent: jump straight over if possible…
    const jx = ox + dx;
    const jy = oy + dy;
    if (inBounds(jx, jy) && !wallBlocks(state, ox, oy, dx, dy)) {
      out.push(`${from}${sqName(jx, jy)}`);
    } else {
      // …otherwise sidestep diagonally off the opponent's cell.
      const perps: ReadonlyArray<readonly [number, number]> =
        dx !== 0 ? [[0, 1], [0, -1]] : [[1, 0], [-1, 0]];
      for (const [px, py] of perps) {
        const sx = ox + px;
        const sy = oy + py;
        if (!inBounds(sx, sy)) continue;
        if (wallBlocks(state, ox, oy, px, py)) continue;
        out.push(`${from}${sqName(sx, sy)}`);
      }
    }
  }
  return out;
}

/** All legal wall codes for `color` ("e3h" / "e3v"). */
export function quorLegalWalls(state: QuorState, color: 1 | 2): string[] {
  const out: string[] = [];
  if (state.left[color - 1]! <= 0) return out;
  for (let ay = 0; ay < 8; ay += 1) {
    for (let ax = 0; ax < 8; ax += 1) {
      for (const o of [1, 2] as const) {
        if (quorWallLegal(state, color, ax, ay, o)) out.push(wallCode(ax, ay, o));
      }
    }
  }
  return out;
}

/** Every legal move for `color`: pawn moves first, then walls. */
export function quorLegalMoves(state: QuorState, color: 1 | 2): string[] {
  return [...quorPawnMoves(state, color), ...quorLegalWalls(state, color)];
}

export function quorIsWallCode(uci: string): boolean {
  return uci.length === 3;
}

/** Apply a legal move; null when illegal. */
export function quorApplyMove(state: QuorState, uci: string, color: 1 | 2): QuorState | null {
  if (quorIsWallCode(uci)) {
    const at = sqXY(uci.slice(0, 2));
    const o = uci[2] === "h" ? 1 : uci[2] === "v" ? 2 : 0;
    if (at.x < 0 || at.x > 7 || at.y < 0 || at.y > 7 || o === 0) return null;
    if (!quorWallLegal(state, color, at.x, at.y, o as 1 | 2)) return null;
    const walls = [...state.walls];
    walls[anchorIdx(at.x, at.y)] = o;
    const left: [number, number] = [...state.left] as [number, number];
    left[color - 1] = left[color - 1]! - 1;
    return { p: state.p, walls, left };
  }
  if (!quorPawnMoves(state, color).includes(uci)) return null;
  const to = sqXY(uci.slice(2, 4));
  if (to.x < 0) return null;
  const p: [number, number] = [...state.p] as [number, number];
  p[color - 1] = quorIdx(to.x, to.y);
  return { p, walls: state.walls, left: state.left };
}

/** The colour that has reached its goal row, if any. */
export function quorWinner(state: QuorState): 1 | 2 | null {
  if (Math.floor(state.p[0]! / QUOR_SIZE) === 0) return 1;
  if (Math.floor(state.p[1]! / QUOR_SIZE) === QUOR_SIZE - 1) return 2;
  return null;
}

/* --------------------------------- AI --------------------------------- */

const MATE = 1_000_000;
const ABORT = Symbol("quor-budget-abort");

interface SearchCtx {
  nodes: number;
  deadline: number;
}

/** Static evaluation from `color`'s perspective: the race, above all. */
function evaluate(state: QuorState, color: 1 | 2): number {
  const enemy = color === 1 ? 2 : 1;
  const myDist = quorShortestPath(state, color);
  const theirDist = quorShortestPath(state, enemy);
  if (myDist === 0) return MATE;
  if (theirDist === 0) return -MATE;
  let score = (theirDist - myDist) * 12;
  score += (state.left[color - 1]! - state.left[enemy - 1]!) * 2;
  return score;
}

/**
 * Search candidates: every pawn move, plus walls that sit near a pawn
 * or cut one of the two shortest paths — the filter the Quoridor
 * literature uses to keep the wall branching factor sane.
 */
function candidateMoves(state: QuorState, color: 1 | 2): string[] {
  const pawnMoves = quorPawnMoves(state, color);
  if (state.left[color - 1]! <= 0) return pawnMoves;
  const near = new Set<string>();
  const anchorsNear = (pawnIdx: number) => {
    const px = pawnIdx % QUOR_SIZE;
    const py = Math.floor(pawnIdx / QUOR_SIZE);
    for (let ay = Math.max(0, py - 2); ay <= Math.min(7, py + 1); ay += 1) {
      for (let ax = Math.max(0, px - 2); ax <= Math.min(7, px + 1); ax += 1) {
        near.add(`${ax},${ay}`);
      }
    }
  };
  anchorsNear(state.p[0]!);
  anchorsNear(state.p[1]!);
  // Anchors blocking an edge of either pawn's shortest path.
  const pathEdges = (c: 1 | 2): void => {
    // Walk one shortest path by descending the BFS distance field.
    const goal = goalRow(c);
    const dist = new Array<number>(CELLS).fill(Infinity);
    const start = state.p[c - 1]!;
    dist[start] = 0;
    const queue = [start];
    while (queue.length > 0) {
      const u = queue.shift()!;
      const ux = u % QUOR_SIZE;
      const uy = Math.floor(u / QUOR_SIZE);
      for (const [dx, dy] of DIRS) {
        const vx = ux + dx;
        const vy = uy + dy;
        if (!inBounds(vx, vy)) continue;
        const v = quorIdx(vx, vy);
        if (dist[v] !== Infinity) continue;
        if (wallBlocks(state, ux, uy, dx, dy)) continue;
        dist[v] = dist[u]! + 1;
        queue.push(v);
      }
    }
    let cur = -1;
    for (let i = 0; i < CELLS; i += 1) {
      if (Math.floor(i / QUOR_SIZE) === goal && dist[i] !== Infinity) {
        if (cur < 0 || dist[i]! < dist[cur]!) cur = i;
      }
    }
    while (cur >= 0 && dist[cur]! > 0) {
      const cx = cur % QUOR_SIZE;
      const cy = Math.floor(cur / QUOR_SIZE);
      let stepped = false;
      for (const [dx, dy] of DIRS) {
        const vx = cx + dx;
        const vy = cy + dy;
        if (!inBounds(vx, vy)) continue;
        const v = quorIdx(vx, vy);
        if (dist[v] !== dist[cur]! - 1) continue;
        if (wallBlocks(state, cx, cy, dx, dy)) continue;
        // Edge cur->v: record the anchors that would block it.
        if (dy !== 0) {
          const ay = Math.min(cy, vy);
          for (const ax of [cx, cx - 1]) {
            if (ax >= 0 && ax <= 7) near.add(`${ax},${ay}`);
          }
        } else {
          const ax = Math.min(cx, vx);
          for (const ay of [cy, cy - 1]) {
            if (ay >= 0 && ay <= 7) near.add(`${ax},${ay}`);
          }
        }
        cur = v;
        stepped = true;
        break;
      }
      if (!stepped) break;
    }
  };
  pathEdges(1);
  pathEdges(2);
  // Shape-check every anchor (cheap), keep the near/path ones, and
  // only then pay for the path-rule BFS on the survivors.
  const walls: string[] = [];
  for (let ay = 0; ay < 8; ay += 1) {
    for (let ax = 0; ax < 8; ax += 1) {
      if (!near.has(`${ax},${ay}`)) continue;
      for (const o of [1, 2] as const) {
        if (quorWallLegal(state, color, ax, ay, o)) walls.push(wallCode(ax, ay, o));
      }
    }
  }
  // Walls that lengthen the opponent's path first (better ordering).
  const enemy = color === 1 ? 2 : 1;
  const baseDist = quorShortestPath(state, enemy);
  const scored = walls
    .map((code) => {
      const next = quorApplyMove(state, code, color);
      const gain = next ? quorShortestPath(next, enemy) - baseDist : 0;
      return { code, gain };
    })
    .sort((a, b) => b.gain - a.gain);
  return [...pawnMoves, ...scored.slice(0, 18).map((s) => s.code)];
}

function negamax(
  state: QuorState,
  color: 1 | 2,
  depth: number,
  alpha: number,
  beta: number,
  ply: number,
  ctx: SearchCtx,
): number {
  ctx.nodes += 1;
  if ((ctx.nodes & 63) === 0 && Date.now() > ctx.deadline) throw ABORT;
  const winner = quorWinner(state);
  if (winner !== null) return winner === color ? MATE - ply : -MATE + ply;
  if (depth === 0) return evaluate(state, color);
  const enemy = color === 1 ? 2 : 1;
  const moves = candidateMoves(state, color);
  let best = -Infinity;
  let a = alpha;
  for (const m of moves) {
    const next = quorApplyMove(state, m, color);
    if (!next) continue;
    const s = -negamax(next, enemy, depth - 1, -beta, -a, ply + 1, ctx);
    if (s > best) best = s;
    if (s > a) a = s;
    if (a >= beta) break;
  }
  return best === -Infinity ? evaluate(state, color) : best;
}

/**
 * Lia chooses her Quoridor move for `color`. Easy races greedily with
 * the odd careless wall; normal searches two plies over the filtered
 * candidates; hard iterative-deepens to four plies under a 1.5s
 * deadline.
 */
export function chooseQuoridorMove(
  state: QuorState,
  color: 1 | 2,
  difficulty: QuorDifficulty = "normal",
): string | null {
  const legal = quorLegalMoves(state, color);
  if (legal.length === 0) return null;
  const enemy = color === 1 ? 2 : 1;

  const scoreRoot = (
    order: string[],
    depth: number,
    ctx: SearchCtx,
    noise: number,
  ): string => {
    let best: string = order[0]!;
    let bestScore = -Infinity;
    let alpha = -Infinity;
    for (const m of order) {
      const next = quorApplyMove(state, m, color);
      if (!next) continue;
      let s: number;
      if (quorWinner(next) === color) s = MATE - 1;
      else if (depth <= 1) s = -evaluate(next, enemy);
      else s = -negamax(next, enemy, depth - 1, -Infinity, -alpha, 1, ctx);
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
    // Greedy race with a wandering streak: pawn moves judged by the
    // path difference, but one time in five she just ambles, and her
    // occasional wall lands wherever it happens to fit.
    const pawnOnly = quorPawnMoves(state, color);
    if (Math.random() < 0.2) {
      return pawnOnly[Math.floor(Math.random() * pawnOnly.length)] ?? pawnOnly[0]!;
    }
    const pick = scoreRoot(pawnOnly, 1, { nodes: 0, deadline: Infinity }, 10);
    if (state.left[color - 1]! > 0 && Math.random() < 0.2) {
      const cands = candidateMoves(state, color).filter(quorIsWallCode);
      if (cands.length > 0) {
        return cands[Math.floor(Math.random() * cands.length)] ?? pick;
      }
    }
    return pick;
  }
  if (difficulty === "normal") {
    return scoreRoot(candidateMoves(state, color), 2, { nodes: 0, deadline: Infinity }, 1);
  }
  const ctx: SearchCtx = { nodes: 0, deadline: Date.now() + 1300 };
  let order = candidateMoves(state, color);
  let best: string = order[0] ?? legal[0]!;
  for (let depth = 2; depth <= 5; depth += 1) {
    try {
      best = scoreRoot(order, depth, ctx, 0);
      order = [best, ...order.filter((m) => m !== best)];
    } catch (e) {
      if (e !== ABORT) throw e;
      break;
    }
    if (Date.now() > ctx.deadline) break;
  }
  return best;
}
