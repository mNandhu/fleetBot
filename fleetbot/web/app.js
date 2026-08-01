/* fleetbot console.
 *
 * One long-lived session drives the floor plan; the sheet is redrawn from the
 * cached static terrain with the live bot array tweened on top, so playback
 * reads as movement instead of teleporting. Everything the operator changes
 * (floor, controller, seed, any parameter) opens a fresh session, because the
 * simulator has no way to change those mid-episode. Opening one closes the one
 * it replaces: an abandoned session pins a whole World on the server.
 *
 * Layout and controller vocabularies come from /api/meta only: nothing here
 * knows what a layout or an algorithm is called, and the work budget the server
 * enforces is read from there too. The rest of that payload -- `cells`,
 * `actions`, `events`, `outcomes` -- is deliberately left unread. Each terrain
 * code is drawn by its own branch of drawStation and named by its own KEY_ITEMS
 * entry, and each outcome is worded by its own branch of describe(), so reading
 * the numbers off the server would hide that coupling behind data rather than
 * remove it, and would make the legend canvases wait on a round trip before they
 * could paint. The codes below are the contract instead.
 */

const $ = (id) => document.getElementById(id);

/** Write text into a node that may have been rebuilt out from under the caller.
 *  renderParams() replaces the whole settings panel, so anything holding an id
 *  into it has to survive the node being gone. */
function setText(id, text) {
  const node = $(id);
  if (node) node.textContent = text;
}

const REDUCE = matchMedia("(prefers-reduced-motion: reduce)");
const STEP_MS = 190; // one request per beat during playback
const LOG_CAP = 200;
const TRAIL = 6; // cells of survey trail kept per bot

// Terrain codes, matching Cell on the server. 2 is BOT, which never appears in
// terrain -- bots ride on top of the grid -- so it is not listed here.
const CELL = { EMPTY: 0, WALL: 1, PICKUP: 3, DROPOFF: 4, CHARGER: 5 };
const HEADING = { 1: [-1, 0], 2: [1, 0], 3: [0, 1], 4: [0, -1] };

// -- palette ------------------------------------------------------------------
// Canvas needs concrete colours, so the eight tokens are read once from the
// stylesheet and every shade below is a mix of two of them.

const TOKENS = ["ink", "sheet", "panel", "chalk", "chalk-dim", "hazard", "signal", "charge"];

function readPalette() {
  const css = getComputedStyle(document.documentElement);
  const out = {};
  for (const name of TOKENS) {
    const key = name === "chalk-dim" ? "chalkDim" : name;
    out[key] = parseHex(css.getPropertyValue(`--${name}`).trim());
  }
  return out;
}

function parseHex(text) {
  const clean = text.replace("#", "");
  const full = clean.length === 3 ? clean.replace(/./g, (c) => c + c) : clean;
  const n = Number.parseInt(full, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

const rgba = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
const solid = (c) => `rgb(${c[0]},${c[1]},${c[2]})`;

function mix(a, b, t) {
  return solid([0, 1, 2].map((i) => Math.round(a[i] + (b[i] - a[i]) * t)));
}

const P = readPalette();
// Built structure reads as lighter hatched poche against dark open floor.
const WALL_FILL = mix(P.sheet, P.chalk, 0.13);
const SERIES = [P.hazard, P.charge, P.signal, P.chalk, P.chalkDim];

function batteryColor(charge) {
  if (charge > 0.5) return P.charge;
  if (charge > 0.2) return P.hazard;
  return P.signal;
}

// -- formatting ---------------------------------------------------------------

const int = (v) => (Number.isFinite(v) ? Math.round(v).toLocaleString("en-US") : "--");
const fixed = (v, d) => (Number.isFinite(v) ? v.toFixed(d) : "--");
const dash = (v, d) => (Number.isFinite(v) && v > 0 ? v.toFixed(d) : "\u2014");

// -- transport ----------------------------------------------------------------

class ApiError extends Error {
  constructor(status, detail) {
    super(detail);
    this.status = status;
    this.detail = detail;
  }
}

/** Readable text for an error body's `detail`.
 *
 *  Pydantic answers a 422 with `detail` as a *list* of error objects, and this
 *  used to be assigned straight into the banner, so a validation failure reached
 *  the operator as "[object Object]" and named neither the field nor the reason. */
function detailText(detail) {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((entry) => {
        if (!entry || typeof entry !== "object") return String(entry);
        // `loc` reads ["body", "seed"]; the "body" prefix is noise to an operator.
        const loc = Array.isArray(entry.loc) ? entry.loc.filter((part) => part !== "body").join(".") : "";
        const msg = entry.msg || JSON.stringify(entry);
        return loc ? `${loc}: ${msg}` : msg;
      })
      .join("; ");
  }
  if (detail && typeof detail === "object") return JSON.stringify(detail);
  return String(detail);
}

async function api(path, { method = "GET", body } = {}) {
  const res = await fetch(path, {
    method,
    headers: body === undefined ? undefined : { "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const payload = await res.json();
      if (payload && payload.detail) detail = detailText(payload.detail) || detail;
    } catch {
      /* not a JSON error body; the status line is all we have */
    }
    throw new ApiError(res.status, detail);
  }
  return res.json();
}

// -- state --------------------------------------------------------------------

const S = {
  meta: null,
  state: null,
  session: null,
  params: {}, // knob values per algorithm key
  playing: false,
  busy: false,
  playToken: 0,
  logRows: 0,
  bench: null,
  benchSort: { key: "delivered", dir: -1 },
  // Trend samples for the live episode, one per request that advanced the world.
  // Client-side only: the step reply carries every number these curves plot.
  history: [],
  // Highest value each plotted key has reached this episode. See pushSample.
  peaks: {},
  // Episodes of learning the live agent has accumulated. A new session builds a
  // fresh agent, so this resets with it.
  trained: 0,
  // One point per training episode, in order, across every Train press this
  // session. Cleared alongside `trained`, for the same reason.
  trainCurve: [],
  // A training request is in flight. Distinct from `busy`: it is what the model
  // chip reports, and it outlives no session change.
  training: false,
  // Bumped by anything that replaces the world; see the request sequencing note.
  epoch: 0,
  // The server's synchronous work ceiling in episode-ticks, from /api/meta.
  // Infinity until it is known, which leaves the server's 400 as the only guard.
  workBudget: Infinity,
  // Why there is no session, when there is none. Without it the status line sat
  // on "Opening a session..." for the life of the page after the first failure.
  fault: null,
};

/** Recover from a session the server no longer has.
 *
 *  Sessions are evicted on a TTL and an LRU cap, and this client closes the ones
 *  it abandons, so a 404 here means a server restart or a tab that idled past the
 *  TTL rather than routine housekeeping. One fresh session, one retry.
 *
 *  Opening that session bumps `S.epoch`, which is what invalidates every *other*
 *  request in flight; the retry below is a continuation of the caller's own
 *  intent, so the caller's guard is re-baselined onto the new epoch. Without that
 *  the caller would recover the session and then throw the reply away. */
async function withSession(guard, call) {
  try {
    return await call(S.session);
  } catch (err) {
    if (err instanceof ApiError && err.status === 404) {
      notice("That session had expired, so a fresh one was opened at tick 0. Carry on.");
      await openSession({ quiet: true });
      if (!S.session) throw err; // the fresh open failed too; its own banner stands
      guard.epoch = S.epoch;
      return await call(S.session);
    }
    throw err;
  }
}

// -- the drawing sheet --------------------------------------------------------

class SheetView {
  /** Renders the floor plan as an engineering drawing and tweens the fleet. */
  constructor(canvas, wrap) {
    this.canvas = canvas;
    this.wrap = wrap;
    this.ctx = canvas.getContext("2d");
    this.dpr = 1;
    this.w = 0;
    this.h = 0;
    this.layout = null;
    this.bots = new Map();
    this.packages = [];
    this.cache = null; // rendered static floor, keyed by cell size
    this.dirty = true;
    new ResizeObserver(() => this.resize()).observe(wrap);
    this.resize();
    requestAnimationFrame(this.frame);
  }

  resize() {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(120, Math.round(this.wrap.clientWidth));
    const h = Math.max(120, Math.round(this.wrap.clientHeight));
    if (w === this.w && h === this.h && dpr === this.dpr) return;
    this.w = w;
    this.h = h;
    this.dpr = dpr;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    this.cache = null;
    this.dirty = true;
    this.fitHeight();
  }

  /** Ask for exactly the height this plan needs at this width, so a stacked
   *  layout strands no empty sheet. Wide layouts flex-grow past it and the plan
   *  simply uses the extra. Converges: the request depends on width alone. */
  fitHeight() {
    if (!this.layout) return;
    const g = this.gutters();
    const cell = Math.max(5, Math.floor((this.w - g.l - g.r) / this.layout.cols));
    const ideal = Math.round(g.t + cell * this.layout.rows + g.b);
    if (this.requested === ideal) return;
    this.requested = ideal;
    this.wrap.style.height = `${ideal}px`;
  }

  setLayout(layout) {
    this.layout = layout;
    this.cache = null;
    this.bots.clear();
    this.dirty = true;
    this.fitHeight();
  }

  /** Point every bot at its new cell. Jumps of more than one cell snap. */
  setFleet(bots, packages, { snap = false } = {}) {
    const now = performance.now();
    const tween = snap || REDUCE.matches ? 0 : Math.min(STEP_MS, 170);
    const seen = new Set();
    for (const bot of bots) {
      seen.add(bot.id);
      const to = { r: bot.pos[0], c: bot.pos[1] };
      const entry = this.bots.get(bot.id);
      if (!entry) {
        this.bots.set(bot.id, { bot, from: to, to, t0: now, dur: 0, trail: [[to.r, to.c]] });
        continue;
      }
      const from = this.at(entry, now);
      const jumped = Math.abs(to.r - entry.to.r) + Math.abs(to.c - entry.to.c) > 1;
      if (entry.to.r !== to.r || entry.to.c !== to.c) {
        entry.trail.push([entry.to.r, entry.to.c]);
        if (entry.trail.length > TRAIL) entry.trail.shift();
      }
      entry.bot = bot;
      entry.from = jumped ? to : from;
      entry.to = to;
      entry.t0 = now;
      entry.dur = jumped ? 0 : tween;
    }
    for (const id of [...this.bots.keys()]) if (!seen.has(id)) this.bots.delete(id);
    this.packages = packages;
    this.dirty = true;
  }

  at(entry, now) {
    if (entry.dur <= 0) return entry.to;
    const t = Math.min(1, (now - entry.t0) / entry.dur);
    const e = 1 - (1 - t) ** 3; // ease-out-cubic: settles, never overshoots
    return {
      r: entry.from.r + (entry.to.r - entry.from.r) * e,
      c: entry.from.c + (entry.to.c - entry.from.c) * e,
    };
  }

  frame = (now) => {
    requestAnimationFrame(this.frame);
    const moving = [...this.bots.values()].some((e) => e.dur > 0 && now - e.t0 < e.dur);
    if (!this.dirty && !moving) return;
    this.dirty = moving;
    this.draw(now);
  };

  /** Stamp size drives the bottom gutter, so the plan never runs under it. */
  stamp() {
    const compact = this.w < 560;
    return {
      compact,
      w: Math.min(compact ? 306 : 392, this.w - 28),
      h: compact ? 68 : 78,
      head: compact ? 17 : 19,
      rowGap: compact ? 22 : 26,
    };
  }

  /** Margins around the plan: index ticks on two edges, stamp band on the third. */
  gutters() {
    const tight = this.w < 560;
    return {
      l: tight ? 22 : 30,
      t: tight ? 16 : 20,
      r: tight ? 10 : 14,
      b: this.stamp().h + 26,
    };
  }

  geometry() {
    const { rows, cols } = this.layout;
    const gutter = this.gutters();
    const planW = this.w - gutter.l - gutter.r;
    const planH = this.h - gutter.t - gutter.b;
    const cell = Math.max(5, Math.floor(Math.min(planW / cols, planH / rows)));
    return {
      cell,
      ox: gutter.l + Math.max(0, (planW - cell * cols) / 2),
      // Slack pools below the plan, where a real sheet keeps its stamp and scale.
      oy: gutter.t + Math.min(Math.max(0, (planH - cell * rows) / 2), 30),
      rows,
      cols,
    };
  }

  draw(now) {
    const ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.w, this.h);
    ctx.fillStyle = solid(P.sheet);
    ctx.fillRect(0, 0, this.w, this.h);
    this.drawSheetBorder(ctx);
    if (!this.layout) {
      ctx.fillStyle = rgba(P.chalkDim, 0.85);
      ctx.font = '11px "IBM Plex Mono", monospace';
      ctx.textBaseline = "alphabetic";
      ctx.textAlign = "left";
      ctx.fillText("Waiting for the floor plan\u2026", 22, 34);
      return;
    }

    const g = this.geometry();
    const floor = this.staticLayer(g);
    ctx.drawImage(floor, g.ox, g.oy, g.cell * g.cols, g.cell * g.rows);
    this.drawIndex(ctx, g);
    this.drawPackages(ctx, g);
    this.drawTrails(ctx, g);
    this.drawFleet(ctx, g, now);
    this.drawTitleBlock(ctx, g);
  }

  drawSheetBorder(ctx) {
    ctx.lineWidth = 1 / this.dpr;
    ctx.strokeStyle = rgba(P.chalkDim, 0.45);
    ctx.strokeRect(4.5, 4.5, this.w - 9, this.h - 9);
    ctx.strokeStyle = rgba(P.chalkDim, 0.2);
    ctx.strokeRect(8.5, 8.5, this.w - 17, this.h - 17);
  }

  /** The static floor is expensive and never changes, so it is cached. */
  staticLayer(g) {
    if (this.cache && this.cache.cell === g.cell && this.cache.key === this.layout.key) {
      return this.cache.canvas;
    }
    const canvas = document.createElement("canvas");
    const w = g.cell * g.cols;
    const h = g.cell * g.rows;
    canvas.width = Math.round(w * this.dpr);
    canvas.height = Math.round(h * this.dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    const hair = 1 / this.dpr;

    ctx.fillStyle = rgba(P.ink, 0.42);
    ctx.fillRect(0, 0, w, h);

    // Hairline grid, every fifth line stronger: this is squared drawing paper.
    ctx.lineWidth = hair;
    for (let c = 0; c <= g.cols; c += 1) {
      ctx.strokeStyle = rgba(P.chalk, c % 5 === 0 ? 0.16 : 0.07);
      ctx.beginPath();
      ctx.moveTo(c * g.cell, 0);
      ctx.lineTo(c * g.cell, h);
      ctx.stroke();
    }
    for (let r = 0; r <= g.rows; r += 1) {
      ctx.strokeStyle = rgba(P.chalk, r % 5 === 0 ? 0.16 : 0.07);
      ctx.beginPath();
      ctx.moveTo(0, r * g.cell);
      ctx.lineTo(w, r * g.cell);
      ctx.stroke();
    }

    // Walls as one hatched region: fill, then rule 45-degree lines through a clip.
    const walls = new Path2D();
    const terrain = this.layout.terrain;
    for (let r = 0; r < g.rows; r += 1) {
      for (let c = 0; c < g.cols; c += 1) {
        if (terrain[r][c] === CELL.WALL) walls.rect(c * g.cell, r * g.cell, g.cell, g.cell);
      }
    }
    ctx.fillStyle = WALL_FILL;
    ctx.fill(walls);
    ctx.save();
    ctx.clip(walls);
    ctx.strokeStyle = rgba(P.chalk, 0.26);
    ctx.lineWidth = hair;
    const gap = Math.max(4, Math.round(g.cell / 3));
    ctx.beginPath();
    for (let o = -h; o < w + h; o += gap) {
      ctx.moveTo(o, 0);
      ctx.lineTo(o + h, h);
    }
    ctx.stroke();
    ctx.restore();
    ctx.strokeStyle = rgba(P.chalk, 0.22);
    ctx.lineWidth = hair;
    ctx.stroke(walls);

    for (let r = 0; r < g.rows; r += 1) {
      for (let c = 0; c < g.cols; c += 1) {
        const kind = terrain[r][c];
        if (kind === CELL.WALL || kind === CELL.EMPTY) continue;
        drawStation(ctx, kind, c * g.cell, r * g.cell, g.cell);
      }
    }

    this.cache = { canvas, cell: g.cell, key: this.layout.key };
    return canvas;
  }

  /** Row and column index ticks, the way a plan sheet is dimensioned. */
  drawIndex(ctx, g) {
    const stride = g.cell >= 15 ? 1 : 5;
    ctx.font = '9px "IBM Plex Mono", monospace';
    ctx.fillStyle = rgba(P.chalkDim, 0.85);
    ctx.strokeStyle = rgba(P.chalkDim, 0.35);
    ctx.lineWidth = 1 / this.dpr;
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    for (let r = 0; r < g.rows; r += stride) {
      const y = g.oy + r * g.cell + g.cell / 2;
      ctx.fillText(String(r), g.ox - 7, y);
      ctx.beginPath();
      ctx.moveTo(g.ox - 4, y);
      ctx.lineTo(g.ox - 1, y);
      ctx.stroke();
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    for (let c = 0; c < g.cols; c += stride) {
      const x = g.ox + c * g.cell + g.cell / 2;
      ctx.fillText(String(c), x, g.oy - 7);
      ctx.beginPath();
      ctx.moveTo(x, g.oy - 4);
      ctx.lineTo(x, g.oy - 1);
      ctx.stroke();
    }
  }

  drawPackages(ctx, g) {
    const waiting = new Map();
    for (const pkg of this.packages) {
      if (pkg.picked_tick !== null) continue; // riding a bot, drawn with the bot
      const key = `${pkg.origin[0]},${pkg.origin[1]}`;
      const seen = waiting.get(key);
      if (seen) seen.count += 1;
      else waiting.set(key, { r: pkg.origin[0], c: pkg.origin[1], count: 1 });
    }
    for (const spot of waiting.values()) {
      drawCrate(ctx, g.ox + spot.c * g.cell, g.oy + spot.r * g.cell, g.cell, spot.count, this.dpr);
    }
  }

  drawTrails(ctx, g) {
    const flat = REDUCE.matches;
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 3]);
    for (const entry of this.bots.values()) {
      const path = entry.trail;
      if (path.length < 2 || entry.bot.stranded) continue;
      for (let i = 1; i < path.length; i += 1) {
        const a = path[i - 1];
        const b = path[i];
        ctx.strokeStyle = rgba(P.hazard, flat ? 0.25 : 0.08 + 0.3 * (i / path.length));
        ctx.beginPath();
        ctx.moveTo(g.ox + (a[1] + 0.5) * g.cell, g.oy + (a[0] + 0.5) * g.cell);
        ctx.lineTo(g.ox + (b[1] + 0.5) * g.cell, g.oy + (b[0] + 0.5) * g.cell);
        ctx.stroke();
      }
    }
    ctx.setLineDash([]);
  }

  drawFleet(ctx, g, now) {
    for (const entry of this.bots.values()) {
      const pos = this.at(entry, now);
      drawBot(ctx, g.ox + pos.c * g.cell, g.oy + pos.r * g.cell, g.cell, entry.bot);
    }
  }

  /** The stamp in the corner: what this drawing is of, and where the run stands. */
  drawTitleBlock(ctx, g) {
    const state = S.state;
    const { compact, w, h, head, rowGap } = this.stamp();
    const x = this.w - 14 - w;
    const y = this.h - 14 - h;
    const hair = 1 / this.dpr;

    ctx.fillStyle = solid(P.panel);
    ctx.fillRect(x, y, w, h);
    ctx.lineWidth = 1;
    ctx.strokeStyle = rgba(P.chalk, 0.6);
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

    ctx.lineWidth = hair;
    ctx.strokeStyle = rgba(P.chalk, 0.35);
    ctx.beginPath();
    ctx.moveTo(x, y + head + 0.5);
    ctx.lineTo(x + w, y + head + 0.5);
    ctx.stroke();

    ctx.textBaseline = "alphabetic";
    ctx.textAlign = "left";
    ctx.font = `600 ${compact ? 10 : 11}px "Saira Condensed", "Arial Narrow", sans-serif`;
    ctx.fillStyle = rgba(P.chalk, 0.92);
    ctx.fillText(letterspace("FLEET CONTROL SHEET"), x + 9, y + 13);
    ctx.textAlign = "right";
    ctx.fillStyle = rgba(P.chalkDim, 0.95);
    ctx.font = '400 9px "IBM Plex Mono", monospace';
    ctx.fillText(`${g.rows} \u00d7 ${g.cols} cells`, x + w - 9, y + 13);

    const status = describe(state);
    const cols = [
      { w: 0.4, cells: [["FLOOR", this.layout.name], ["CONTROLLER", algorithmLabel()]] },
      {
        w: 0.29,
        cells: [
          ["SEED", state ? String(state.seed) : "\u2014"],
          ["TICK", state ? `${state.tick} / ${state.max_ticks}` : "\u2014"],
        ],
      },
      {
        w: 0.31,
        cells: [
          ["STATUS", status.stamp, status.color],
          ["FLEET", state ? `${state.bots.length} bots` : "\u2014"],
        ],
      },
    ];
    let cx = x;
    cols.forEach((col, index) => {
      const cw = index === cols.length - 1 ? x + w - cx : Math.round(w * col.w);
      if (index > 0) {
        ctx.strokeStyle = rgba(P.chalk, 0.35);
        ctx.lineWidth = hair;
        ctx.beginPath();
        ctx.moveTo(cx + 0.5, y + head);
        ctx.lineTo(cx + 0.5, y + h);
        ctx.stroke();
      }
      col.cells.forEach(([label, value, tone], row) => {
        const ty = y + head + (compact ? 6 : 7) + row * rowGap;
        ctx.textAlign = "left";
        ctx.font = `500 ${compact ? 8 : 9}px "Saira Condensed", "Arial Narrow", sans-serif`;
        ctx.fillStyle = rgba(P.chalkDim, 0.95);
        ctx.fillText(letterspace(label), cx + 9, ty + 6);
        ctx.font = `400 ${compact ? 11 : 12}px "IBM Plex Mono", monospace`;
        ctx.fillStyle = tone ? solid(tone) : solid(P.chalk);
        ctx.fillText(clipText(ctx, String(value), cw - 18), cx + 9, ty + (compact ? 18 : 21));
      });
      cx += cw;
    });

    // Scale bar, left of the stamp: five cells, measured.
    const bw = g.cell * 5;
    if (x - 26 > bw + 40) {
      const bx = 18;
      const by = y + h - 14;
      ctx.strokeStyle = rgba(P.chalkDim, 0.7);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(bx, by);
      ctx.lineTo(bx + bw, by);
      for (let i = 0; i <= 5; i += 1) {
        ctx.moveTo(bx + i * g.cell, by - 4);
        ctx.lineTo(bx + i * g.cell, by + 4);
      }
      ctx.stroke();
      ctx.fillStyle = rgba(P.chalkDim, 0.9);
      ctx.font = '400 9px "IBM Plex Mono", monospace';
      ctx.textAlign = "left";
      ctx.fillText("5 cells", bx, by - 9);
    }
  }
}

/** Canvas has no letter-spacing in every engine, so widen lettering by hand. */
function letterspace(text) {
  return text.split("").join("\u2009");
}

function clipText(ctx, text, max) {
  if (ctx.measureText(text).width <= max) return text;
  let out = text;
  while (out.length > 1 && ctx.measureText(`${out}\u2026`).width > max) out = out.slice(0, -1);
  return `${out}\u2026`;
}

// -- cell glyphs: shape first, colour second ----------------------------------

function drawStation(ctx, kind, x, y, s) {
  const pad = Math.max(1.5, s * 0.16);
  const inner = s - pad * 2;
  const m = s / 2;
  ctx.lineWidth = 1;
  if (kind === CELL.PICKUP) {
    ctx.fillStyle = rgba(P.chalk, 0.07);
    ctx.fillRect(x + pad, y + pad, inner, inner);
    ctx.strokeStyle = rgba(P.chalk, 0.8);
    ctx.strokeRect(x + pad + 0.5, y + pad + 0.5, inner - 1, inner - 1);
    // Outbound triangle: goods leave from here.
    const t = inner * 0.3;
    ctx.beginPath();
    ctx.moveTo(x + m, y + m - t);
    ctx.lineTo(x + m + t, y + m + t * 0.8);
    ctx.lineTo(x + m - t, y + m + t * 0.8);
    ctx.closePath();
    ctx.strokeStyle = rgba(P.chalk, 0.95);
    ctx.stroke();
    return;
  }
  if (kind === CELL.DROPOFF) {
    ctx.fillStyle = rgba(P.signal, 0.14);
    ctx.fillRect(x + pad, y + pad, inner, inner);
    ctx.save();
    ctx.beginPath();
    ctx.rect(x + pad, y + pad, inner, inner);
    ctx.clip();
    ctx.strokeStyle = rgba(P.signal, 0.75);
    ctx.lineWidth = Math.max(1, s * 0.09);
    const step = Math.max(3, inner / 3);
    ctx.beginPath();
    for (let o = -inner; o < inner * 2; o += step) {
      ctx.moveTo(x + pad + o, y + pad + inner);
      ctx.lineTo(x + pad + o + inner, y + pad);
    }
    ctx.stroke();
    ctx.restore();
    ctx.lineWidth = 1;
    ctx.strokeStyle = solid(P.signal);
    ctx.strokeRect(x + pad + 0.5, y + pad + 0.5, inner - 1, inner - 1);
    return;
  }
  if (kind === CELL.CHARGER) {
    const r = inner / 2;
    ctx.beginPath();
    ctx.arc(x + m, y + m, r, 0, Math.PI * 2);
    ctx.fillStyle = rgba(P.charge, 0.12);
    ctx.fill();
    ctx.strokeStyle = solid(P.charge);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x + m + r * 0.25, y + m - r * 0.62);
    ctx.lineTo(x + m - r * 0.3, y + m + r * 0.05);
    ctx.lineTo(x + m + r * 0.12, y + m + r * 0.05);
    ctx.lineTo(x + m - r * 0.2, y + m + r * 0.66);
    ctx.lineWidth = Math.max(1, s * 0.07);
    ctx.stroke();
    ctx.lineWidth = 1;
  }
}

function drawCrate(ctx, x, y, s, count, dpr = 1) {
  const pad = Math.max(2, s * 0.27);
  const inner = s - pad * 2;
  ctx.fillStyle = mix(P.sheet, P.chalk, 0.16);
  ctx.fillRect(x + pad, y + pad, inner, inner);
  ctx.lineWidth = 1;
  ctx.strokeStyle = rgba(P.chalk, 0.9);
  ctx.strokeRect(x + pad + 0.5, y + pad + 0.5, inner - 1, inner - 1);
  ctx.lineWidth = 1 / dpr;
  ctx.strokeStyle = rgba(P.chalk, 0.5);
  ctx.beginPath();
  ctx.moveTo(x + pad, y + pad + inner);
  ctx.lineTo(x + pad + inner, y + pad);
  ctx.stroke();
  ctx.lineWidth = 1;
  if (count > 1 && s >= 14) {
    ctx.font = '500 9px "IBM Plex Mono", monospace';
    ctx.textAlign = "right";
    ctx.textBaseline = "alphabetic";
    ctx.fillStyle = solid(P.chalk);
    ctx.fillText(`\u00d7${count}`, x + s - 1, y + s - 1);
  }
}

function drawBot(ctx, x, y, s, bot) {
  const cx = x + s / 2;
  const cy = y + s / 2;
  const r = Math.max(3, s * 0.31);
  const charge = Math.max(0, Math.min(1, bot.charge));

  // Battery ring: a dim track plus an arc that drains and changes colour.
  const ring = r * 1.42;
  ctx.lineWidth = Math.max(1.5, s * 0.075);
  ctx.strokeStyle = rgba(P.chalkDim, 0.3);
  ctx.beginPath();
  ctx.arc(cx, cy, ring, 0, Math.PI * 2);
  ctx.stroke();
  if (charge > 0) {
    ctx.strokeStyle = solid(bot.stranded ? P.signal : batteryColor(charge));
    ctx.beginPath();
    ctx.arc(cx, cy, ring, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * charge);
    ctx.stroke();
  }

  roundRect(ctx, cx - r, cy - r, r * 2, r * 2, r * 0.42);
  if (bot.stranded) {
    ctx.lineWidth = Math.max(1.2, s * 0.06);
    ctx.strokeStyle = solid(P.signal);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(cx - r, cy - r);
    ctx.lineTo(cx + r, cy + r);
    ctx.moveTo(cx + r, cy - r);
    ctx.lineTo(cx - r, cy + r);
    ctx.stroke();
    ctx.lineWidth = 1;
    return;
  }

  ctx.fillStyle = solid(P.hazard);
  ctx.fill();

  const dir = HEADING[bot.heading] || HEADING[1];
  ctx.strokeStyle = solid(P.ink);
  ctx.lineWidth = Math.max(1.4, s * 0.08);
  ctx.beginPath();
  ctx.moveTo(cx + dir[1] * r * 0.25, cy + dir[0] * r * 0.25);
  ctx.lineTo(cx + dir[1] * r * 1.05, cy + dir[0] * r * 1.05);
  ctx.stroke();

  if (bot.carrying !== null && bot.carrying !== undefined) {
    // Loaded: a filled crate marker, ringed so it stays distinct from the heading tick.
    const q = r * 0.5;
    ctx.beginPath();
    ctx.moveTo(cx, cy - q);
    ctx.lineTo(cx + q, cy);
    ctx.lineTo(cx, cy + q);
    ctx.lineTo(cx - q, cy);
    ctx.closePath();
    ctx.fillStyle = solid(P.ink);
    ctx.fill();
    ctx.lineWidth = Math.max(1, s * 0.045);
    ctx.strokeStyle = solid(P.chalk);
    ctx.stroke();
  }
  ctx.lineWidth = 1;
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

// -- delivery curve chart -----------------------------------------------------

class CurveChart {
  /** Overlaid delivery curves, drawn in the same hairline idiom as the sheet. */
  constructor(canvas, wrap) {
    this.canvas = canvas;
    this.wrap = wrap;
    this.ctx = canvas.getContext("2d");
    this.rows = [];
    new ResizeObserver(() => this.render()).observe(wrap);
  }

  setRows(rows) {
    this.rows = rows;
    this.render();
  }

  render() {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(160, Math.round(this.wrap.clientWidth));
    const h = Math.max(140, Math.round(this.wrap.clientHeight));
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    const ctx = this.ctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = rgba(P.ink, 0.4);
    ctx.fillRect(0, 0, w, h);
    const hair = 1 / dpr;
    ctx.lineWidth = hair;
    ctx.strokeStyle = rgba(P.chalkDim, 0.35);
    ctx.strokeRect(0.5, 0.5, w - 1, h - 1);
    if (!this.rows.length) return;

    const pad = { l: 40, r: 12, t: 12, b: 26 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const maxTick = Math.max(...this.rows.map((row) => (row.timeline || []).length - 1), 1);
    const peak = Math.max(1, this.rows.reduce((hi, row) => seriesPeak(row.timeline, hi), 0));
    const yMax = niceCeil(peak);
    const xOf = (t) => pad.l + (t / maxTick) * pw;
    const yOf = (v) => pad.t + ph - (v / yMax) * ph;

    ctx.font = '9px "IBM Plex Mono", monospace';
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    const ySteps = 4;
    for (let i = 0; i <= ySteps; i += 1) {
      const value = (yMax / ySteps) * i;
      const y = yOf(value);
      ctx.strokeStyle = rgba(P.chalk, i === 0 ? 0.28 : 0.1);
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
      ctx.fillStyle = rgba(P.chalkDim, 0.9);
      ctx.fillText(value % 1 === 0 ? String(value) : value.toFixed(1), pad.l - 6, y);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i <= 5; i += 1) {
      const tick = Math.round((maxTick / 5) * i);
      const x = xOf(tick);
      ctx.strokeStyle = rgba(P.chalk, i === 0 ? 0.28 : 0.08);
      ctx.beginPath();
      ctx.moveTo(x, pad.t);
      ctx.lineTo(x, pad.t + ph);
      ctx.stroke();
      ctx.fillStyle = rgba(P.chalkDim, 0.9);
      ctx.fillText(String(tick), x, pad.t + ph + 6);
    }
    ctx.fillStyle = rgba(P.chalkDim, 0.9);
    ctx.textAlign = "right";
    ctx.textBaseline = "top";
    ctx.font = '9px "Saira Condensed", "Arial Narrow", sans-serif';
    ctx.fillText(letterspace("TICK"), w - pad.r, pad.t + ph + 6);
    ctx.save();
    ctx.translate(12, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(letterspace("DELIVERED"), 0, 0);
    ctx.restore();

    this.rows.forEach((row, index) => {
      const series = row.timeline || [];
      if (!series.length) return;
      ctx.strokeStyle = solid(SERIES[index % SERIES.length]);
      ctx.lineWidth = 1.6;
      ctx.setLineDash(index === 0 ? [] : [6, 3 + index]);
      ctx.beginPath();
      series.forEach((value, tick) => {
        const x = xOf(tick);
        const y = yOf(value);
        if (tick === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.setLineDash([]);
    });
  }
}

function niceCeil(value) {
  const step = value <= 5 ? 1 : value <= 20 ? 2 : value <= 60 ? 5 : 10;
  return Math.max(step, Math.ceil(value / step) * step);
}

/** Largest value in a series.
 *
 *  `Math.max(0, ...series)` spread a whole timeline into an argument list. A
 *  timeline is one entry per tick and `max_ticks` now reaches 20000, which is
 *  long enough to hit the engine's argument limit and throw. */
function seriesPeak(series, initial = 0) {
  let peak = initial;
  for (const value of series || []) if (value > peak) peak = value;
  return peak;
}

/** Rounded-up axis top that also works below 1.
 *
 *  niceCeil's smallest step is 1, which is right for package counts and useless
 *  for a throughput of 0.03 -- every rate curve would be pinned to the floor of a
 *  0..1 axis. Above 5 it defers to niceCeil so the two charts that share a scale
 *  idiom keep agreeing; below it, the top is the first 1/2/2.5/5 of the value's
 *  own magnitude. */
function niceMax(value) {
  if (!(value > 0)) return 1;
  if (value >= 5) return niceCeil(value);
  const mag = 10 ** Math.floor(Math.log10(value));
  for (const step of [1, 2, 2.5, 5]) if (value <= step * mag) return step * mag;
  return 10 * mag;
}

/** Enough decimals to tell two gridlines apart, and no more.
 *
 *  Precision comes from the *step* between gridlines, not the axis top: those
 *  differ by the number of steps, and taking it from the top rounded a gridline
 *  at 7.5 to "8" on any axis topping out at 30. A label naming a height the line
 *  is not drawn at is worse than a noisy one. Whole values still print whole, so
 *  a count axis reads 0/15/30 rather than 0.0/15.0/30.0. */
function axisLabel(value, step) {
  if (Number.isInteger(value)) return String(value);
  // Decimals the step actually needs, not the bucket its magnitude falls in.
  // Bucketing was still the bug it was written to fix: a peak of 3 gives yMax 5
  // and a step of 1.25, which took the `step >= 1` branch and printed "1.3" on a
  // gridline drawn at 1.25. Every yMax whose quarter crosses a decade boundary
  // hit it -- 5, 7, 9, 25 and every 2.5 x 10^n.
  // Four is not arbitrary: a throughput peak of 0.03 gives a 0.0125 step, and the
  // Throughput chart lives in exactly that range -- twelve packages over a
  // six-hundred tick limit is 0.02 per tick.
  for (let digits = 1; digits < 5; digits += 1) {
    const scale = 10 ** digits;
    // Trailing zeros dropped: the step fixes how much precision a label may need,
    // not how much this particular one uses, so a 0.0125 step still prints "0.025".
    if (Math.abs(step * scale - Math.round(step * scale)) < 1e-9) {
      return String(Number(value.toFixed(digits)));
    }
  }
  return value.toFixed(4);
}

// -- live run trends ----------------------------------------------------------
// The comparison chart above answers "which controller", these answer "what is
// this run doing right now". Nothing extra comes off the wire for them: every
// point is read out of the state the step reply already carries, so the panel
// costs one array push per request.

const HISTORY_CAP = 400;
const RATE_WINDOW = 20; // ticks of look-back behind the recent-throughput series

const TRENDS = [
  {
    title: "Queue",
    aside: "packages",
    axis: "PACKAGES",
    series: [
      { key: "delivered", label: "Delivered", color: P.charge },
      { key: "pending", label: "Waiting", color: P.hazard },
      { key: "transit", label: "In transit", color: P.signal },
    ],
  },
  {
    title: "Throughput",
    aside: "deliveries per tick",
    axis: "PER TICK",
    digits: 3,
    series: [
      { key: "throughput", label: "Whole run", color: P.charge },
      { key: "recent", label: `Last ${RATE_WINDOW} ticks`, color: P.hazard },
    ],
  },
  {
    title: "Fleet battery",
    aside: "percent of capacity",
    axis: "CHARGE %",
    digits: 0,
    yMax: 100,
    series: [
      { key: "battery", label: "Fleet mean", color: P.charge },
      { key: "batteryMin", label: "Flattest bot", color: P.signal },
    ],
  },
  {
    title: "Friction",
    aside: "running totals",
    axis: "EVENTS",
    series: [
      { key: "conflicts", label: "Conflicts", color: P.hazard },
      { key: "bumps", label: "Wall bumps", color: P.chalkDim },
      { key: "stranded", label: "Stranded", color: P.signal },
    ],
  },
];

class TrendChart {
  /** One small series, in the CurveChart idiom.
   *
   *  Builds its own figure so a new chart is a spec entry and nothing else -- no
   *  markup to keep in step with the spec.
   *
   *  The x axis is a spec field rather than a hardcoded tick, because the training
   *  charts plot the same shape against an episode index. So is where the axis top
   *  comes from: a live trend has to read it from S.peaks (see the note in
   *  render()), while a training curve is never decimated and can honestly take it
   *  from the buffer it is drawing. */
  constructor(spec, host) {
    this.spec = spec;
    this.samples = [];

    const figure = document.createElement("figure");
    figure.className = "curve-figure";
    const caption = document.createElement("figcaption");
    caption.className = "curve-title";
    const name = document.createElement("span");
    name.textContent = spec.title;
    const aside = document.createElement("span");
    aside.className = "panel-aside";
    aside.textContent = spec.aside;
    caption.append(name, aside);

    this.wrap = document.createElement("div");
    this.wrap.className = "trend-wrap";
    this.canvas = document.createElement("canvas");
    this.wrap.append(this.canvas);

    const legend = document.createElement("ul");
    legend.className = "legend";
    // The legend doubles as the readout: on a 170px chart the latest value is
    // easier to read here than off the curve.
    this.values = spec.series.map((series) => {
      const li = document.createElement("li");
      const swatch = document.createElement("span");
      swatch.className = "swatch";
      swatch.style.background = solid(series.color);
      const label = document.createElement("b");
      label.textContent = series.label;
      const value = document.createElement("span");
      value.textContent = "—";
      li.append(swatch, label, value);
      legend.append(li);
      return value;
    });

    figure.append(caption, this.wrap, legend);
    host.append(figure);
    this.ctx = this.canvas.getContext("2d");
    new ResizeObserver(() => this.render()).observe(this.wrap);
  }

  setSamples(samples) {
    this.samples = samples;
    this.render();
  }

  /** Highest value this series has reached, from wherever the spec says to look. */
  peakOf(key) {
    if (this.spec.peaks !== "buffer") return S.peaks[key] || 0;
    let peak = 0;
    for (const sample of this.samples) if (sample[key] > peak) peak = sample[key];
    return peak;
  }

  render() {
    const spec = this.spec;
    const xKey = spec.xKey || "tick";
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(160, Math.round(this.wrap.clientWidth));
    const h = Math.max(120, Math.round(this.wrap.clientHeight));
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    const ctx = this.ctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = rgba(P.ink, 0.4);
    ctx.fillRect(0, 0, w, h);
    const hair = 1 / dpr;
    ctx.lineWidth = hair;
    ctx.strokeStyle = rgba(P.chalkDim, 0.35);
    ctx.strokeRect(0.5, 0.5, w - 1, h - 1);

    const samples = this.samples;
    const latest = samples[samples.length - 1];
    const digits = spec.digits ?? 0;
    // The latest *reported* value, not the latest sample: a series with gaps ends
    // on one as often as not, and a readout that blanks out because this episode
    // delivered nothing is less use than the last number there was.
    this.values.forEach((node, index) => {
      const key = spec.series[index].key;
      let value = NaN;
      for (let i = samples.length - 1; i >= 0; i -= 1) {
        if (Number.isFinite(samples[i][key])) {
          value = samples[i][key];
          break;
        }
      }
      node.textContent = Number.isFinite(value) ? fixed(value, digits) : "—";
    });
    // One sample is a position, not a trend. Leave the frame empty rather than
    // draw a dot the eye reads as a flat line at zero.
    if (samples.length < 2) return;

    const pad = { l: 40, r: 10, t: 10, b: 20 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const maxTick = Math.max(1, latest[xKey]);
    // For a live trend the peak comes from S.peaks, not from the buffer: decimate()
    // can drop the sample that held it, and `pending` and the recent rate both fall
    // as well as rise, so a peak read off the buffer would let the axis top shrink
    // mid-run and the curve jump upward under it without a number having changed.
    let peak = 0;
    for (const series of spec.series) peak = Math.max(peak, this.peakOf(series.key));
    const yMax = spec.yMax ?? niceMax(peak);
    const xOf = (tick) => pad.l + (tick / maxTick) * pw;
    const yOf = (value) => pad.t + ph - (Math.min(value, yMax) / yMax) * ph;

    ctx.font = '9px "IBM Plex Mono", monospace';
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    const ySteps = 4;
    for (let i = 0; i <= ySteps; i += 1) {
      const value = (yMax / ySteps) * i;
      const y = yOf(value);
      ctx.strokeStyle = rgba(P.chalk, i === 0 ? 0.28 : 0.1);
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
      ctx.fillStyle = rgba(P.chalkDim, 0.9);
      ctx.fillText(axisLabel(value, yMax / ySteps), pad.l - 6, y);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i <= 4; i += 1) {
      const tick = Math.round((maxTick / 4) * i);
      const x = xOf(tick);
      ctx.strokeStyle = rgba(P.chalk, i === 0 ? 0.28 : 0.08);
      ctx.beginPath();
      ctx.moveTo(x, pad.t);
      ctx.lineTo(x, pad.t + ph);
      ctx.stroke();
      ctx.fillStyle = rgba(P.chalkDim, 0.9);
      ctx.fillText(String(tick), x, pad.t + ph + 5);
    }
    ctx.fillStyle = rgba(P.chalkDim, 0.9);
    ctx.font = '9px "Saira Condensed", "Arial Narrow", sans-serif';
    ctx.textAlign = "right";
    ctx.textBaseline = "top";
    ctx.fillText(letterspace(spec.xAxis || "TICK"), w - pad.r, pad.t + ph + 5);
    ctx.save();
    ctx.translate(11, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(letterspace(spec.axis), 0, 0);
    ctx.restore();

    // Dashes as well as colour, so the series stay separable without it.
    //
    // A non-finite value is a gap, not a zero, and the line breaks across it: an
    // episode that delivered nothing has no mean latency to report, and drawing
    // that as 0 would say the packages arrived instantly. A run of them leaves
    // isolated points, which a polyline cannot show at all, so those get a dot.
    spec.series.forEach((series, index) => {
      ctx.strokeStyle = solid(series.color);
      ctx.fillStyle = solid(series.color);
      ctx.lineWidth = 1.4;
      ctx.setLineDash(index === 0 ? [] : [6, 3 + index]);
      ctx.beginPath();
      let open = false;
      samples.forEach((sample, i) => {
        const value = sample[series.key];
        if (!Number.isFinite(value)) {
          open = false;
          return;
        }
        const x = xOf(sample[xKey]);
        const y = yOf(value);
        if (open) {
          ctx.lineTo(x, y);
        } else {
          ctx.moveTo(x, y);
          const next = samples[i + 1];
          if (!next || !Number.isFinite(next[series.key])) ctx.fillRect(x - 0.9, y - 0.9, 1.8, 1.8);
        }
        open = true;
      });
      ctx.stroke();
      ctx.setLineDash([]);
    });
  }
}

const trendCharts = [];

/** Every key any chart plots, so peaks are tracked once rather than per chart. */
const PLOT_KEYS = [...new Set(TRENDS.flatMap((spec) => spec.series.map((series) => series.key)))];

function buildTrends() {
  const host = $("trendGrid");
  host.replaceChildren();
  trendCharts.length = 0;
  for (const spec of TRENDS) trendCharts.push(new TrendChart(spec, host));
}

/** One point on every curve, read out of a state the console already holds. */
function sampleState(state) {
  const charges = (state.bots || []).map((bot) => bot.charge);
  return {
    tick: state.tick,
    delivered: state.metrics.delivered,
    pending: state.pending,
    transit: state.in_transit,
    throughput: state.metrics.throughput,
    recent: state.metrics.throughput, // replaced below once there is a look-back
    battery: charges.length ? mean(charges) * 100 : 0,
    batteryMin: charges.length ? Math.min(...charges) * 100 : 0,
    conflicts: state.metrics.conflicts,
    bumps: state.metrics.bumps,
    stranded: state.metrics.stranded,
  };
}

/** Halve the buffer, keeping the ends.
 *
 *  A run reaches max_ticks and the console samples once per request, so a long
 *  playback would otherwise grow this without bound and hand every chart tens of
 *  thousands of points to draw at 190ms intervals. Dropping every second sample
 *  doubles the effective stride and leaves the shape of the whole run intact,
 *  which is what a trend is for; the alternative -- a sliding window -- would
 *  quietly amputate the start of the episode instead. */
function decimate(history) {
  const kept = [];
  for (let i = 0; i < history.length; i += 2) kept.push(history[i]);
  const last = history[history.length - 1];
  if (kept[kept.length - 1] !== last) kept.push(last);
  history.length = 0;
  for (const sample of kept) history.push(sample);
}

function pushSample(state) {
  const history = S.history;
  const sample = sampleState(state);
  const previous = history[history.length - 1];
  // A step that advanced nothing -- a finished episode, a rejected request -- is
  // the same tick again, not a new point, so it replaces rather than appends and
  // inherits the rate that was measured for that tick.
  const repeat = Boolean(previous) && previous.tick === sample.tick;
  if (repeat) {
    sample.recent = previous.recent;
  } else {
    // Cumulative throughput flattens out and stops saying what the fleet is doing
    // *now*, so the second series is the rate over the last RATE_WINDOW ticks.
    let anchor = null;
    for (let i = history.length - 1; i >= 0; i -= 1) {
      anchor = history[i];
      if (sample.tick - anchor.tick >= RATE_WINDOW) break;
    }
    const span = anchor ? sample.tick - anchor.tick : 0;
    if (span > 0) sample.recent = (sample.delivered - anchor.delivered) / span;
  }
  // After `recent` is final, before any decimation: this is the only place that
  // sees every sample, so it is the only place the axis tops can be honest.
  for (const key of PLOT_KEYS) {
    if (sample[key] > (S.peaks[key] || 0)) S.peaks[key] = sample[key];
  }
  if (repeat) {
    history[history.length - 1] = sample;
    return;
  }
  history.push(sample);
  if (history.length > HISTORY_CAP) decimate(history);
}

/** Start the curves over on the episode `state` opens. */
function resetHistory(state) {
  S.history = [];
  S.peaks = {};
  pushSample(state);
  renderTrends();
}

let trendFrame = 0;

/** Redraw the trends at most once a frame.
 *
 *  Playback calls this every 190ms and a resize can call it far faster; four
 *  canvases per call is cheap but not free, and coalescing costs one flag. */
function renderTrends() {
  if (trendFrame) return;
  trendFrame = requestAnimationFrame(() => {
    trendFrame = 0;
    const ready = S.history.length >= 2;
    const grid = $("trendGrid");
    // Unhide before measuring: a `hidden` wrapper has no box, so every canvas
    // would size its backing store to the 160px floor and paint at the wrong
    // resolution. Reading clientWidth below forces the layout that makes the new
    // box real, and the second pass on the next frame is the belt to that
    // braces: it costs one frame once per episode and removes the assumption.
    const revealed = ready && grid.hidden;
    grid.hidden = !ready;
    $("trendEmpty").hidden = ready;
    if (!ready) return;
    for (const chart of trendCharts) chart.setSamples(S.history);
    if (revealed) requestAnimationFrame(() => renderTrends());
  });
}

// -- training -----------------------------------------------------------------
// The train endpoint has always answered with a per-episode delivery curve and a
// per-episode latency curve; the console used to average their first and last
// fifth into one sentence and drop the rest. These are the same numbers, plotted.

const TRAIN_SMOOTH = 10; // episodes behind the trailing mean

const TRAINING = [
  {
    title: "Learning curve",
    aside: "deliveries per episode",
    axis: "DELIVERED",
    xKey: "episode",
    xAxis: "EPISODE",
    peaks: "buffer",
    digits: 1,
    series: [
      { key: "smooth", label: `Mean of ${TRAIN_SMOOTH}`, color: P.charge },
      { key: "delivered", label: "Episode", color: P.chalkDim },
    ],
  },
  {
    title: "Delivery latency",
    aside: "ticks per package",
    axis: "TICKS",
    xKey: "episode",
    xAxis: "EPISODE",
    peaks: "buffer",
    digits: 1,
    series: [{ key: "latency", label: "Mean latency", color: P.hazard }],
  },
];

const trainCharts = [];

function buildTrainCharts() {
  const host = $("trainGrid");
  host.replaceChildren();
  trainCharts.length = 0;
  for (const spec of TRAINING) trainCharts.push(new TrendChart(spec, host));
}

/** Append one training run's episodes to the session's curve.
 *
 *  Appended rather than replaced: a second Train press continues the same policy,
 *  so it continues the same curve, and the episode axis keeps counting. The
 *  trailing mean is recomputed over the whole buffer because the join is exactly
 *  where a per-run mean would lie -- the first episode of run two is ten episodes
 *  of learning in, not one. */
function appendTrainCurve(curve, latency) {
  const base = S.trainCurve.length;
  curve.forEach((delivered, index) => {
    const ticks = latency[index];
    S.trainCurve.push({
      episode: base + index + 1,
      delivered,
      smooth: 0,
      // The server reports 0.0 for an episode that delivered nothing, which is an
      // absence rather than a measurement; null is what the chart reads as a gap.
      latency: Number.isFinite(ticks) && ticks > 0 ? ticks : null,
    });
  });
  let sum = 0;
  S.trainCurve.forEach((point, index) => {
    sum += point.delivered;
    if (index >= TRAIN_SMOOTH) sum -= S.trainCurve[index - TRAIN_SMOOTH].delivered;
    point.smooth = sum / Math.min(index + 1, TRAIN_SMOOTH);
  });
}

/** Same reveal-then-measure dance as renderTrends: a hidden box has no width. */
function renderTrainCurves() {
  // The dashed frame says "placeholder". Once there is a report to read, the note
  // is a report and should stop being drawn as a hole waiting to be filled.
  $("trainNote").className = S.trainCurve.length ? "note" : "empty";
  const ready = S.trainCurve.length >= 2;
  const grid = $("trainGrid");
  const revealed = ready && grid.hidden;
  grid.hidden = !ready;
  if (!ready) return;
  for (const chart of trainCharts) chart.setSamples(S.trainCurve);
  if (revealed) requestAnimationFrame(() => renderTrainCurves());
}

/** The model chip in the setup row, and the training panel it points at.
 *
 *  Four states, and the fixed-policy one matters most: three of the four shipped
 *  controllers never learn, so "is this trained?" has no answer for them and the
 *  chip has to say so rather than stay blank. */
function renderModelState() {
  const entry = algorithmEntry();
  const chip = $("modelState");
  const trainable = Boolean(entry && entry.trainable);
  chip.disabled = !trainable;
  if (!trainable) {
    chip.dataset.state = "fixed";
    chip.textContent = "fixed policy";
    chip.title = "This controller does not learn. It behaves the same on every run.";
    return;
  }
  if (S.training) {
    chip.dataset.state = "busy";
    chip.textContent = "training…";
    chip.title = "Learning episodes are running.";
    return;
  }
  if (S.trained) {
    chip.dataset.state = "trained";
    chip.textContent = `trained · ${S.trained} ep`;
    chip.title = `${S.trained} learning episodes on this policy. Press Play to watch it.`;
    return;
  }
  chip.dataset.state = "untrained";
  chip.textContent = "untrained";
  chip.title = "This controller learns but has not been trained yet, so it moves at random.";
}

/** Show the training panel for a learner, hide it for everyone else. */
function renderTraining() {
  const entry = algorithmEntry();
  const trainable = Boolean(entry && entry.trainable);
  $("training").hidden = !trainable;
  renderModelState();
  if (!trainable) return;
  setText("trainChip", S.trained ? `${S.trained} episodes so far` : "untrained");
  // Clamp rather than overwrite: the ceiling moves with the spec's max_ticks, and
  // a number the operator typed is theirs until it stops fitting the budget.
  const ceiling = trainCeiling();
  const field = $("trainEpisodes");
  const typed = Math.round(Number(field.value));
  field.max = String(ceiling);
  field.value = String(
    Number.isFinite(typed) && typed > 0 ? Math.min(typed, ceiling) : Math.min(120, ceiling),
  );
  renderTrainCurves();
}

// -- readouts -----------------------------------------------------------------

const READOUTS = [
  { key: "tick", label: "Tick", wide: true, value: (s) => String(s.tick), unit: (s) => `/ ${s.max_ticks}` },
  {
    key: "delivered",
    label: "Delivered",
    value: (s) => int(s.metrics.delivered),
    tone: (s) => (s.metrics.delivered > 0 ? "good" : null),
  },
  { key: "pending", label: "Waiting", value: (s) => int(s.pending) },
  { key: "transit", label: "In transit", value: (s) => int(s.in_transit) },
  { key: "throughput", label: "Per tick", value: (s) => fixed(s.metrics.throughput, 3) },
  { key: "latency", label: "Mean latency", value: (s) => dash(s.metrics.mean_latency, 1), unit: () => "ticks" },
  { key: "energy", label: "Energy / pkg", value: (s) => dash(s.metrics.energy_per_delivery, 1) },
  { key: "conflicts", label: "Conflicts", value: (s) => int(s.metrics.conflicts) },
  { key: "bumps", label: "Wall bumps", value: (s) => int(s.metrics.bumps) },
  {
    key: "stranded",
    label: "Stranded",
    value: (s) => int(s.metrics.stranded),
    tone: (s) => (s.metrics.stranded > 0 ? "warn" : null),
  },
  { key: "lost", label: "Lost", value: (s) => int(s.metrics.lost), tone: (s) => (s.metrics.lost > 0 ? "warn" : null) },
];

const readoutNodes = new Map();

function buildReadouts() {
  const host = $("telemetry");
  host.replaceChildren();
  for (const spec of READOUTS) {
    const box = document.createElement("dl");
    box.className = spec.wide ? "readout readout--wide" : "readout";
    const dt = document.createElement("dt");
    dt.textContent = spec.label;
    const dd = document.createElement("dd");
    const num = document.createElement("span");
    num.textContent = "\u2014";
    const unit = document.createElement("span");
    unit.className = "unit";
    dd.append(num, unit);
    box.append(dt, dd);
    host.append(box);
    readoutNodes.set(spec.key, { box, num, unit });
  }
}

function renderReadouts(state) {
  for (const spec of READOUTS) {
    const node = readoutNodes.get(spec.key);
    node.num.textContent = spec.value(state);
    node.unit.textContent = spec.unit ? spec.unit(state) : "";
    const tone = spec.tone ? spec.tone(state) : null;
    if (tone) node.box.dataset.tone = tone;
    else delete node.box.dataset.tone;
  }
}

// -- fleet list ---------------------------------------------------------------

const fleetNodes = new Map();

function renderFleet(bots) {
  const host = $("fleet");
  if (fleetNodes.size !== bots.length) {
    host.replaceChildren();
    fleetNodes.clear();
    for (const bot of bots) {
      const li = document.createElement("li");
      const id = document.createElement("span");
      id.className = "bot-id";
      id.textContent = `B${bot.id}`;
      const bar = document.createElement("span");
      bar.className = "bot-bar";
      const fill = document.createElement("i");
      bar.append(fill);
      const load = document.createElement("span");
      load.className = "bot-load";
      li.append(id, bar, load);
      host.append(li);
      fleetNodes.set(bot.id, { li, bar, fill, load });
    }
  }
  for (const bot of bots) {
    const node = fleetNodes.get(bot.id);
    if (!node) continue;
    const pct = Math.round(bot.charge * 100);
    node.fill.style.setProperty("--fill", `${pct}%`);
    node.bar.dataset.level = bot.charge > 0.5 ? "high" : bot.charge > 0.2 ? "mid" : "low";
    node.bar.title = `Battery ${bot.battery.toFixed(1)} of ${bot.capacity}`;
    node.li.dataset.stranded = bot.stranded ? "yes" : "no";
    node.load.dataset.carrying = bot.carrying !== null ? "yes" : "no";
    node.load.textContent = bot.stranded
      ? "flat battery"
      : bot.carrying !== null
        ? `${pct}% \u00b7 pkg ${bot.carrying}`
        : `${pct}% \u00b7 empty`;
  }
}

// -- synchronous work budget --------------------------------------------------
// The server refuses any single request whose episode-ticks (max_ticks per
// episode, summed over every episode it would run) exceed MAX_WORK_TICKS,
// because that work happens inline on the request thread. The console used to be
// able to compose a request the server would reject out of hand: the Train field
// shipped a default of 120 episodes and 120 * 600 is 72000. The ceiling depends
// on the spec's max_ticks, so it cannot be hardcoded here -- the server publishes
// the budget in /api/meta and everything below derives from it, one source of
// truth on both sides of the wire.

const TRAIN_EPISODES_CAP = 600; // the server's own field limit on episode counts

/** `max_ticks` of the spec actually in play, falling back to the declared one. */
function specMaxTicks() {
  const live = S.state && S.state.spec ? Number(S.state.spec.max_ticks) : NaN;
  if (Number.isFinite(live) && live > 0) return live;
  const declared = S.meta && S.meta.spec ? Number(S.meta.spec.max_ticks) : NaN;
  return Number.isFinite(declared) && declared > 0 ? declared : 1;
}

/** Most learning episodes one synchronous request can afford. */
function episodeCeiling() {
  if (!Number.isFinite(S.workBudget)) return TRAIN_EPISODES_CAP;
  return Math.max(1, Math.floor(S.workBudget / specMaxTicks()));
}

/** Episode ceiling for the Train control: the budget, or the server's own cap. */
function trainCeiling() {
  return Math.min(TRAIN_EPISODES_CAP, episodeCeiling());
}

/** Fit a comparison inside the work budget.
 *
 *  The budget covers the whole request: every controller's evaluation run on
 *  every seed, plus a warm-up episode set for each learner. Only the warm-up is
 *  negotiable -- seeds are the comparison's statistical basis and the operator
 *  chose them deliberately -- so the warm-up shrinks until the total fits and the
 *  caller says so beside the control. An evaluation that cannot fit on its own is
 *  reported rather than posted: nothing this function may cut would rescue it. */
function benchPlan(seeds, warmup) {
  const ticks = specMaxTicks();
  const entries = S.meta && S.meta.algorithms ? S.meta.algorithms : [];
  const learners = entries.filter((entry) => entry.trainable).length;
  const evalTicks = ticks * Math.max(1, entries.length) * seeds;
  const plan = { fits: evalTicks <= S.workBudget, warmup: 0, evalTicks, algorithms: entries.length };
  if (!plan.fits) return plan;
  const room = learners ? Math.floor((S.workBudget - evalTicks) / (ticks * learners)) : warmup;
  plan.warmup = Math.max(0, Math.min(warmup, room));
  return plan;
}

// -- parameter controls -------------------------------------------------------

let paramTimer = 0;

/** Drop a debounced parameter commit that has not fired yet.
 *
 *  The commit below opens a session 320ms after the last knob move, and nothing
 *  used to cancel it. A knob nudge followed by a floor, controller or seed change
 *  inside that window fired *after* the change handler had already opened a
 *  session: two sessions for one intent, and two replies racing for one `S`.
 *  Every path that opens a session cancels it, and renderParams() cancels it too
 *  because the control the pending commit belongs to is about to be replaced. */
function cancelPendingCommit() {
  clearTimeout(paramTimer);
  paramTimer = 0;
}

function algorithmEntry(key = $("algorithm").value) {
  return (S.meta && S.meta.algorithms ? S.meta.algorithms : []).find((entry) => entry.key === key) || null;
}

function algorithmLabel() {
  const entry = algorithmEntry();
  return entry ? entry.label : $("algorithm").value || "\u2014";
}

function paramValues(key = $("algorithm").value) {
  const entry = algorithmEntry(key);
  if (!entry) return {};
  if (!S.params[key]) {
    S.params[key] = Object.fromEntries(entry.params.map((p) => [p.name, p.default]));
  }
  return S.params[key];
}

function renderParams() {
  cancelPendingCommit();
  const host = $("params");
  const entry = algorithmEntry();
  host.replaceChildren();
  $("algorithmNote").textContent = entry ? entry.description : "";
  if (!entry) return;
  if (entry.params.length) {
    const values = paramValues();
    for (const spec of entry.params) host.append(paramControl(spec, values));
  } else {
    const empty = document.createElement("p");
    empty.className = "empty";
    empty.textContent = "This controller has nothing to tune \u2014 it behaves the same on every run.";
    host.append(empty);
  }
  // Training used to be appended here, under the knobs. It is an action rather
  // than a setting, it is the difference between a learner delivering nothing and
  // working, and in a 336px rail it sat below the fold: it lives in its own panel
  // now, and renderTraining() shows that panel exactly when the controller learns.
  renderTraining();
}

// A learner starts from nothing and delivers nothing, which looks like a broken
// controller rather than an untrained one. This is what makes the difference
// visible: it trains this session's own agent, then rewinds so the trained policy
// can be watched on the same floor, and plots what the training run did.
async function runTraining() {
  const button = $("train");
  const episodes = $("trainEpisodes");
  stopPlayback();
  clearNotice();
  // The field's max comes from the same ceiling, but a typed number ignores it
  // and the shipped default of 120 already exceeded the server's work budget at
  // a 600 tick limit. Clamp, and write the clamp back so the field cannot claim
  // an episode count the run never used.
  const ceiling = trainCeiling();
  const asked = Math.max(1, Math.round(Number(episodes.value)) || 120);
  const count = Math.min(ceiling, asked);
  episodes.max = String(ceiling);
  episodes.value = String(count);
  // Training rewinds the episode, so it invalidates everything in flight, and it
  // holds the transport for the duration: the world it hands back is at tick 0
  // and a step landing on top of it would report a run that no longer exists.
  const guard = newEpoch();
  S.busy = true;
  S.training = true;
  syncTransport();
  button.disabled = true;
  button.textContent = "Training\u2026";
  renderModelState();
  // The panel is static markup now, so these nodes survive a controller change
  // mid-flight -- but say plainly that the console is held, because the whole run
  // happens inside one request and there is nothing to watch until it answers.
  const trimmed =
    count < asked
      ? ` ${asked} is more than one request may do at a ${specMaxTicks()} tick limit, so it was cut to ${count}.`
      : "";
  setText(
    "trainNote",
    `Running ${count} learning episodes.${trimmed} The console is held until they finish ` +
      "\u2014 the curves appear here when they do.",
  );
  try {
    const state = await withSession(guard, (id) =>
      api(`/api/session/${id}/train`, { method: "POST", body: { episodes: count } }),
    );
    // Stale: the operator moved on, so openSession has already closed this
    // session and zeroed the count. The policy died with the session it was
    // fitted to, and there is no panel left to report it to.
    if (stale(guard)) return;
    const training = state.training || {};
    const curve = training.curve || [];
    const latency = training.latency_curve || [];
    S.trained = (S.trained || 0) + count;
    appendTrainCurve(curve, latency);
    S.training = false;
    adoptSession(state);
    setText("trainNote", summariseTraining(count, curve, latency));
  } catch (err) {
    // A real server failure is worth saying out loud even if the panel it was
    // started from is gone, so the banner comes first and unconditionally.
    showError(err);
    setText("trainNote", "Training did not finish. Check the setup, then try again.");
  } finally {
    button.disabled = false;
    button.textContent = "Train";
    S.training = false;
    renderModelState();
    if (!stale(guard)) {
      S.busy = false;
      syncTransport();
    }
  }
}

/** What the run did, in a sentence, for the reader who wants the number not the shape.
 *
 *  The comparison is first fifth against last fifth. Below five episodes those two
 *  windows are the same episodes, and the sentence would read "3.0 at the start,
 *  3.0 by the end" -- which says "learned nothing" about a run too short to tell.
 *  Such a run gets its mean and no claim about a trend. */
function summariseTraining(count, curve, latency) {
  if (!curve.length) return `Trained ${count} episodes. Press Play to watch the policy.`;
  const tail = " Press Play to watch it on this floor, or train it further.";
  if (curve.length < 5) {
    return (
      `Trained ${count} episodes, ${mean(curve).toFixed(1)} deliveries each on average — ` +
      `too few to show a trend, so train a few dozen more to see the curve move.${tail}`
    );
  }
  const slice = Math.floor(curve.length / 5);
  const early = mean(curve.slice(0, slice));
  const late = mean(curve.slice(-slice));
  // Zeros in the latency curve mark episodes that delivered nothing, so averaging
  // them in would drag both ends toward a number no package ever took.
  const delivering = (xs) => xs.filter((value) => value > 0);
  const latencyEarly = mean(delivering(latency.slice(0, slice)));
  const latencyLate = mean(delivering(latency.slice(-slice)));
  const latencyNote =
    latencyEarly > 0 && latencyLate > 0
      ? ` Mean latency went ${latencyEarly.toFixed(1)} to ${latencyLate.toFixed(1)} ticks.`
      : "";
  return (
    `Trained ${count} episodes: ${early.toFixed(1)} deliveries per episode over the first ` +
    `${slice}, ${late.toFixed(1)} over the last ${slice}.${latencyNote}${tail}`
  );
}

const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);

function paramControl(spec, values) {
  const wrap = document.createElement("div");
  wrap.className = "param";
  const head = document.createElement("div");
  head.className = "param-head";
  const label = document.createElement("label");
  label.className = "param-label";
  label.htmlFor = `param-${spec.name}`;
  label.textContent = spec.label;
  const shown = document.createElement("span");
  shown.className = "param-value";
  head.append(label, shown);
  wrap.append(head);

  // A knob is baked into the algorithm at construction, so a change means a
  // fresh session. Debounced, otherwise dragging a slider opens dozens.
  const commit = (value) => {
    values[spec.name] = value;
    shown.textContent = spec.kind === "bool" ? (value ? "on" : "off") : String(value);
    cancelPendingCommit();
    paramTimer = setTimeout(() => openSession(), 320);
  };

  if (spec.kind === "bool") {
    const sw = document.createElement("label");
    sw.className = "switch";
    const input = document.createElement("input");
    input.type = "checkbox";
    input.id = `param-${spec.name}`;
    input.checked = Boolean(values[spec.name]);
    const text = document.createElement("span");
    text.textContent = "enabled";
    sw.append(input, text);
    input.addEventListener("change", () => commit(input.checked));
    shown.textContent = input.checked ? "on" : "off";
    wrap.append(sw);
  } else if (spec.kind === "integer") {
    const stepper = document.createElement("div");
    stepper.className = "stepper";
    const down = document.createElement("button");
    down.type = "button";
    down.textContent = "\u2212";
    down.setAttribute("aria-label", `Lower ${spec.label}`);
    const input = document.createElement("input");
    input.type = "number";
    input.id = `param-${spec.name}`;
    input.step = String(spec.step ?? 1);
    if (spec.minimum !== null) input.min = String(spec.minimum);
    if (spec.maximum !== null) input.max = String(spec.maximum);
    input.value = String(values[spec.name]);
    const up = document.createElement("button");
    up.type = "button";
    up.textContent = "+";
    up.setAttribute("aria-label", `Raise ${spec.label}`);
    stepper.append(down, input, up);
    const nudge = (delta) => {
      const step = Number(spec.step ?? 1) || 1;
      let next = (Number(input.value) || 0) + delta * step;
      if (spec.minimum !== null) next = Math.max(spec.minimum, next);
      if (spec.maximum !== null) next = Math.min(spec.maximum, next);
      input.value = String(Math.round(next));
      commit(Number(input.value));
    };
    down.addEventListener("click", () => nudge(-1));
    up.addEventListener("click", () => nudge(1));
    input.addEventListener("change", () => nudge(0));
    shown.textContent = String(values[spec.name]);
    wrap.append(stepper);
  } else {
    const input = document.createElement("input");
    input.type = "range";
    input.id = `param-${spec.name}`;
    const min = spec.minimum ?? 0;
    const max = spec.maximum ?? Math.max(1, Number(spec.default) * 4 || 1);
    input.min = String(min);
    input.max = String(max);
    input.step = String(spec.step ?? Math.max(0.01, (max - min) / 100));
    input.value = String(values[spec.name]);
    input.addEventListener("input", () => commit(Number(input.value)));
    shown.textContent = String(values[spec.name]);
    wrap.append(input);
  }

  if (spec.help) {
    const help = document.createElement("p");
    help.className = "param-help";
    help.textContent = spec.help;
    wrap.append(help);
  }
  return wrap;
}

// -- dispatch log -------------------------------------------------------------

function appendEvents(events) {
  if (!events.length) return;
  const host = $("log");
  const frag = document.createDocumentFragment();
  // Newest first, so walk the batch backwards and prepend the whole block.
  for (let i = events.length - 1; i >= 0; i -= 1) frag.append(logRow(events[i]));
  host.prepend(frag);
  while (host.childElementCount > LOG_CAP) host.lastElementChild.remove();
  S.logRows = host.childElementCount;
  $("logEmpty").hidden = true;
  $("logCount").textContent = `newest first \u00b7 last ${S.logRows} entries`;
}

function logRow(event) {
  const li = document.createElement("li");
  li.dataset.kind = event.kind;
  const parts = [
    ["lt", `t${String(event.tick).padStart(4, "0")}`],
    ["lk", event.kind],
    ["lb", event.bot === null ? "" : `b${event.bot}`],
    ["lp", event.package === null ? "" : `p${event.package}`],
    ["la", event.at ? `${event.at[0]},${event.at[1]}` : ""],
    ["ld", event.detail || ""],
  ];
  for (const [cls, text] of parts) {
    const span = document.createElement("span");
    span.className = cls;
    span.textContent = text;
    li.append(span);
  }
  return li;
}

function clearLog() {
  $("log").replaceChildren();
  S.logRows = 0;
  $("logEmpty").hidden = false;
  $("logCount").textContent = "";
}

// -- status -------------------------------------------------------------------

function describe(state) {
  if (!state) {
    // `fault` is set when there is no session and there will not be one until the
    // operator acts. Without it this line read "Opening a session..." for the
    // life of the page once the first open had failed.
    if (S.fault) return { stamp: "no session", color: P.signal, tone: "truncated", text: S.fault };
    return { stamp: "opening", color: null, tone: "idle", text: "Opening a session\u2026" };
  }
  if (state.done) {
    const left = state.pending + state.in_transit;
    const plural = left === 1 ? "package" : "packages";
    // The server names the ending; the three are genuinely different results.
    if (state.outcome === "timeout") {
      return {
        stamp: "out of ticks",
        color: P.signal,
        tone: "truncated",
        text: `Ran out of ticks at the ${state.max_ticks} limit with ${left} ${plural} unfinished. Delivered ${state.metrics.delivered}.`,
      };
    }
    if (state.outcome === "stalled") {
      return {
        stamp: "stalled",
        color: P.signal,
        tone: "truncated",
        text: `Stalled at tick ${state.tick} \u2014 every bot is out of battery, so the last ${left} ${plural} can never be delivered. Delivered ${state.metrics.delivered}.`,
      };
    }
    return {
      stamp: "complete",
      color: P.charge,
      tone: "win",
      text: `Queue cleared at tick ${state.tick} \u2014 all ${state.metrics.delivered} packages delivered. Clean finish.`,
    };
  }
  if (S.playing) {
    return { stamp: "running", color: P.hazard, tone: "running", text: `Running \u2014 tick ${state.tick} of ${state.max_ticks}.` };
  }
  return {
    stamp: "paused",
    color: null,
    tone: "idle",
    text: `Paused at tick ${state.tick} of ${state.max_ticks}. Press Step or Play.`,
  };
}

function renderStatus() {
  const info = describe(S.state);
  const node = $("status");
  node.textContent = info.text;
  node.dataset.state = info.tone;
  if (S.sheetView) S.sheetView.dirty = true;
}

function syncTransport() {
  const done = Boolean(S.state && S.state.done);
  const ready = Boolean(S.session);
  $("step").disabled = !ready || done || S.busy;
  $("ff").disabled = !ready || done || S.busy;
  $("play").disabled = !ready || done;
  // Reset means "start an episode", and with no session that is exactly what it
  // does. Gating it on a live session left the console dead in the one state
  // where the error banner tells the operator to press it: the first open failed,
  // so there was no session, so Reset stayed disabled forever. It is live
  // whenever a session *could* be opened and no request is already in flight.
  $("reset").disabled = S.busy || !canOpenSession();
  const play = $("play");
  play.textContent = S.playing ? "Pause" : "Play";
  play.setAttribute("aria-pressed", S.playing ? "true" : "false");
}

function notice(text) {
  const box = $("alert");
  box.textContent = text;
  box.hidden = false;
}

function showError(err) {
  const detail = err instanceof ApiError ? err.detail : err.message;
  notice(`${detail}. Nothing was lost \u2014 change the setting above or press Reset to start a new episode.`);
  console.warn("fleetbot:", err);
}

function clearNotice() {
  $("alert").hidden = true;
}

// -- session ------------------------------------------------------------------

const sheet = new SheetView($("sheet"), $("sheetWrap"));
const chart = new CurveChart($("curve"), $("curveWrap"));
S.sheetView = sheet;

function currentSpec() {
  return { layout: $("layout").value };
}

// -- request sequencing -------------------------------------------------------
// Replies land out of order. Click Step, then change Floor inside one RTT: the
// /api/session reply installed the new floor, and the stale /step reply then
// merged the old run's tick, bots and packages over it, so setFleet drew the
// previous floor's coordinates against the new floor's terrain -- bots standing
// inside walls. Nothing caught it, because both replies were 200s.
//
// The invariant: anything that replaces the world bumps `S.epoch` *before* its
// request goes out, and anything that writes a reply into `S` captures the epoch
// first and drops the write if it no longer matches. Newest request wins, not
// slowest reply. Two overlapping openSession() calls therefore settle on the
// newest, and the loser hands back the session it opened.

/** Invalidate every request in flight; returns the guard for the new epoch. */
function newEpoch() {
  S.epoch += 1;
  return { epoch: S.epoch };
}

/** Guard for a request that reads the world without replacing it. */
function thisEpoch() {
  return { epoch: S.epoch };
}

const stale = (guard) => guard.epoch !== S.epoch;

/** Close a session we are walking away from.
 *
 *  Fire-and-forget by design: the operator asked for a new run, not for a report
 *  on the old one, so a failed close must neither reach the banner nor delay the
 *  new session. Nothing used to do this at all -- every floor, controller, seed
 *  and parameter change orphaned a live session, and each orphan pinned a whole
 *  World on the server until the TTL sweep noticed.
 *
 *  `unloading` is for the pagehide path. navigator.sendBeacon cannot serve it:
 *  beacons are POST-only by specification and this route is a DELETE. keepalive
 *  is what lets the request outlive the document, where a plain fetch would be
 *  cancelled along with it. */
function closeSession(id, { unloading = false } = {}) {
  if (!id) return;
  fetch(`/api/session/${id}`, { method: "DELETE", keepalive: unloading }).catch(() => {});
}

/** Whether a session could be opened at all: no controllers, nothing to open. */
function canOpenSession() {
  return Boolean(S.meta && S.meta.algorithms && S.meta.algorithms.length);
}

/** The seed actually sent, clamped and written back into the field.
 *
 *  `min`/`max`/`step` on a bare input are advisory -- nothing enforces them
 *  outside a submitted form -- so a typed 2.5 posted a float and came back a 422,
 *  and -1 reached /reset as a negative seed and came back a 500. Writing the
 *  clamped value back matters as much as clamping it: otherwise the field claims
 *  a seed the run never used. */
function seedValue() {
  const input = $("seed");
  const min = Number(input.min) || 0;
  const max = Number(input.max) || Number.MAX_SAFE_INTEGER;
  const raw = Number(input.value);
  const seed = Number.isFinite(raw) ? Math.min(max, Math.max(min, Math.round(raw))) : min;
  input.value = String(seed);
  return seed;
}

async function openSession({ quiet = false } = {}) {
  stopPlayback();
  cancelPendingCommit();
  if (!quiet) clearNotice();
  const guard = newEpoch();
  // Held busy for the whole round trip so no step can be issued against the
  // outgoing world: such a step would carry the *new* epoch and pass the guard.
  S.busy = true;
  syncTransport();
  // Benchmark rows are means over one spec, and this call may be changing it;
  // leaving them under the new floor's heading made the table quietly wrong. A
  // quiet reopen is the 404 recovery, same setup, so its rows still stand.
  if (!quiet && S.bench) {
    clearBench("The setup changed, so the last comparison no longer describes it. Run it again to race every controller on this floor.");
  }
  const body = {
    algorithm: $("algorithm").value,
    params: paramValues(),
    seed: seedValue(),
    spec: currentSpec(),
  };
  try {
    const state = await api("/api/session", { method: "POST", body });
    if (stale(guard)) {
      // A newer open already won. Nobody will ever drive this session, so hand
      // it straight back instead of leaving the server holding it.
      closeSession(state.session);
      return;
    }
    // A new session constructs a new agent, so any learned policy is gone, and so
    // is the curve that described it.
    S.trained = 0;
    S.trainCurve = [];
    setText("trainNote", "Not trained yet, so this controller is still moving at random. Press Train and the learning curve plots here, episode by episode.");
    adoptSession(state);
  } catch (err) {
    if (stale(guard)) return;
    showError(err);
    // Leave the previous session, if there is one, alone: it is still drivable.
    // What must not happen is the console freezing on "Opening a session...".
    S.fault = S.session
      ? null
      : "No session is open. Press Reset to try again, or change the floor or controller above.";
    renderStatus();
  } finally {
    if (!stale(guard)) {
      S.busy = false;
      syncTransport();
    }
  }
}

function adoptSession(state) {
  // Close whatever this replaces. Reset and Train hand back the same session id,
  // hence the comparison: closing on every adopt would delete the very session
  // the reply describes.
  if (S.session && S.session !== state.session) closeSession(S.session);
  S.session = state.session;
  S.state = state;
  S.fault = null;
  sheet.setLayout(state.layout);
  sheet.setFleet(state.bots, state.packages, { snap: true });
  clearLog();
  // Every caller of this -- open, reset, train -- hands back an episode at tick
  // 0, so the previous run's curves describe a world that no longer exists.
  resetHistory(state);
  renderReadouts(state);
  renderFleet(state.bots);
  renderStatus();
  // After S.state is assigned: the episode ceiling the training panel clamps to is
  // read off this spec's max_ticks.
  renderTraining();
  syncTransport();
  $("specNote").textContent =
    `${state.spec.bots} bots \u00b7 battery ${state.spec.battery_capacity} \u00b7 ` +
    `${state.spec.initial_packages} packages \u00b7 ${state.spec.max_ticks} tick limit`;
}

async function stepTicks(ticks) {
  if (!S.session || S.busy) return null;
  // An error from the previous step has outlived its cause by the time the next
  // one is asked for; clearing here is what keeps the banner about now.
  clearNotice();
  const guard = thisEpoch();
  S.busy = true;
  syncTransport();
  try {
    const payload = await withSession(guard, (id) =>
      api(`/api/session/${id}/step`, { method: "POST", body: { ticks } }),
    );
    // The reply is a delta merged into `S.state`, so a stale one would splice the
    // previous world's tick, bots and packages into the current one and draw the
    // old run's coordinates against the new floor's terrain. Drop it.
    if (stale(guard)) return null;
    const events = payload.events || [];
    delete payload.events;
    S.state = { ...S.state, ...payload };
    sheet.setFleet(S.state.bots, S.state.packages, { snap: payload.advanced > 1 });
    appendEvents(events);
    // After the stale guard, never before: a dropped reply belongs to an episode
    // these curves are not plotting.
    pushSample(S.state);
    renderTrends();
    renderReadouts(S.state);
    renderFleet(S.state.bots);
    renderStatus();
    return payload;
  } catch (err) {
    if (stale(guard)) return null;
    showError(err);
    return null;
  } finally {
    if (!stale(guard)) {
      S.busy = false;
      syncTransport();
    }
  }
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function playLoop() {
  const token = ++S.playToken;
  while (S.playing && token === S.playToken) {
    const started = performance.now();
    const payload = await stepTicks(1); // one request in flight, always awaited
    if (!payload || payload.advanced === 0 || S.state.done) break;
    await sleep(Math.max(0, STEP_MS - (performance.now() - started)));
  }
  if (token === S.playToken) {
    S.playing = false;
    renderStatus();
    syncTransport();
  }
}

function startPlayback() {
  if (S.playing || !S.session || (S.state && S.state.done)) return;
  S.playing = true;
  renderStatus();
  syncTransport();
  playLoop();
}

function stopPlayback() {
  S.playToken += 1;
  if (!S.playing) return;
  S.playing = false;
  renderStatus();
  syncTransport();
}

function togglePlayback() {
  if (S.playing) stopPlayback();
  else startPlayback();
}

async function resetEpisode() {
  stopPlayback();
  clearNotice();
  cancelPendingCommit();
  if (!S.session) {
    await openSession();
    return;
  }
  // A reset re-seeds the world at tick 0, so a step already in flight describes
  // an episode that no longer exists: bump the epoch and let its reply be
  // dropped rather than merged over the rewound state.
  const guard = newEpoch();
  S.busy = true;
  syncTransport();
  try {
    const state = await withSession(guard, (id) =>
      api(`/api/session/${id}/reset`, { method: "POST", body: { seed: seedValue() } }),
    );
    if (stale(guard)) return;
    adoptSession(state);
  } catch (err) {
    if (stale(guard)) return;
    showError(err);
  } finally {
    if (!stale(guard)) {
      S.busy = false;
      syncTransport();
    }
  }
}

// -- comparison ---------------------------------------------------------------

const BENCH_COLS = [
  { key: "label", label: "Controller", kind: "text" },
  { key: "delivered", label: "Delivered", digits: 1, bar: true },
  { key: "delivered_spread", label: "Spread", digits: 1 },
  { key: "ticks", label: "Ticks", digits: 0 },
  { key: "throughput", label: "Per tick", digits: 3 },
  { key: "mean_latency", label: "Latency", digits: 1 },
  { key: "energy_per_delivery", label: "Energy / pkg", digits: 1 },
  { key: "conflicts", label: "Conflicts", digits: 1 },
  { key: "bumps", label: "Bumps", digits: 1 },
  { key: "stranded", label: "Stranded", digits: 1 },
  { key: "lost", label: "Lost", digits: 1 },
  { key: "wall_seconds", label: "Seconds", digits: 2 },
];

/** Tear the comparison down, leaving `note` in its place.
 *
 *  Rows are means over one spec, so the moment the setup changes they answer a
 *  different question. renderBench() used to bail on an empty row set and leave
 *  the previous run's table, chart and legend on screen underneath a note saying
 *  there was nothing to compare. */
function clearBench(note) {
  S.bench = null;
  chart.setRows([]);
  const table = $("benchTable");
  table.tHead.replaceChildren();
  table.tBodies[0].replaceChildren();
  $("legend").replaceChildren();
  $("benchBody").hidden = true;
  const noteNode = $("benchNote");
  noteNode.hidden = false;
  noteNode.textContent = note;
}

async function runBenchmark() {
  const button = $("bench");
  clearNotice(); // an error banner from the last attempt is not about this one
  const seeds = Number($("benchSeeds").value) || 1;
  const asked = Number($("benchTrain").value) || 0;
  const plan = benchPlan(seeds, asked);
  const note = $("benchNote");
  note.hidden = false;
  if (!plan.fits) {
    note.textContent =
      `Racing ${plan.algorithms} controllers over ${seeds} seeds is ${int(plan.evalTicks)} ticks of work in ` +
      `one request and the server's ceiling is ${int(S.workBudget)}. Choose fewer seeds.`;
    return;
  }
  button.disabled = true;
  button.textContent = "Running\u2026";
  // Say it where the number lives: a warm-up that was cut must not look like the
  // setting took.
  const fallback = plan.warmup ? `so learners get ${plan.warmup}` : "so learners run untrained";
  const trimmed =
    plan.warmup < asked
      ? ` The ${asked}-episode warm-up did not fit the server's work budget alongside ${seeds} seeds, ${fallback}.`
      : "";
  note.textContent = plan.warmup
    ? `Training every learner for ${plan.warmup} episodes, then racing all controllers.${trimmed} This takes a while.`
    : `Racing every controller over the same seeds.${trimmed} This takes a few seconds.`;
  try {
    const payload = await api("/api/benchmark", {
      method: "POST",
      body: {
        algorithms: [],
        // The tuned knobs, keyed by controller -- exactly the shape
        // BenchmarkRequest.params wants. Sending nothing meant the comparison
        // quietly raced every controller on its defaults while the settings panel
        // above showed the operator's own values, so the table answered a question
        // nobody had asked. Controllers never opened are simply absent, and the
        // server falls back to their defaults for those.
        params: S.params,
        seeds,
        train_episodes: plan.warmup,
        spec: currentSpec(),
      },
    });
    S.bench = payload;
    S.benchSort = { key: "delivered", dir: -1 };
    renderBench();
  } catch (err) {
    showError(err);
    note.textContent = "The comparison did not finish. Check the setup above, then run it again.";
  } finally {
    button.disabled = false;
    button.textContent = "Run comparison";
  }
}

function benchOrder() {
  const { key, dir } = S.benchSort;
  return [...S.bench.rows].sort((a, b) => {
    const x = a[key];
    const y = b[key];
    return (typeof x === "string" ? x.localeCompare(y) : x - y) * dir;
  });
}

function renderBench() {
  const payload = S.bench;
  if (!payload || !payload.rows.length) {
    clearBench("No controllers were available to compare.");
    return;
  }
  // Series colour follows the delivered ranking, so table and chart agree.
  const ranked = [...payload.rows].sort((a, b) => b.delivered - a.delivered);
  const colorOf = new Map(ranked.map((row, index) => [row.algorithm, SERIES[index % SERIES.length]]));
  const best = Math.max(...payload.rows.map((row) => row.delivered), 1);

  const table = $("benchTable");
  table.tHead.replaceChildren();
  const hrow = document.createElement("tr");
  for (const col of BENCH_COLS) {
    const th = document.createElement("th");
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = col.label;
    button.addEventListener("click", () => {
      const same = S.benchSort.key === col.key;
      S.benchSort = { key: col.key, dir: same ? -S.benchSort.dir : col.kind === "text" ? 1 : -1 };
      renderBench();
    });
    if (S.benchSort.key === col.key) {
      th.setAttribute("aria-sort", S.benchSort.dir === 1 ? "ascending" : "descending");
    }
    th.append(button);
    hrow.append(th);
  }
  table.tHead.append(hrow);

  const body = table.tBodies[0];
  body.replaceChildren();
  for (const row of benchOrder()) {
    const tr = document.createElement("tr");
    for (const col of BENCH_COLS) {
      const td = document.createElement("td");
      if (col.kind === "text") {
        const swatch = document.createElement("span");
        swatch.className = "swatch";
        swatch.style.background = solid(colorOf.get(row.algorithm));
        td.append(swatch, document.createTextNode(row.label));
      } else if (col.bar) {
        td.className = "cell-bar";
        const bar = document.createElement("span");
        bar.className = "bar";
        bar.style.setProperty("--fill", `${Math.round((row[col.key] / best) * 100)}%`);
        td.append(document.createTextNode(fixed(row[col.key], col.digits)), bar);
      } else {
        td.textContent = fixed(row[col.key], col.digits);
      }
      tr.append(td);
    }
    body.append(tr);
  }

  chart.setRows(ranked);

  const legend = $("legend");
  legend.replaceChildren();
  for (const row of ranked) {
    const li = document.createElement("li");
    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.background = solid(colorOf.get(row.algorithm));
    const name = document.createElement("b");
    name.textContent = row.label;
    const tail = document.createElement("span");
    tail.textContent = `${fixed(row.delivered, 1)} delivered in ${fixed(row.ticks, 0)} ticks`;
    li.append(swatch, name, tail);
    legend.append(li);
  }

  $("benchNote").hidden = true;
  $("benchBody").hidden = false;
}

// -- floor plan key -----------------------------------------------------------

const KEY_ITEMS = [
  ["Wall", (ctx, s, dpr) => paintWall(ctx, s, dpr)],
  ["Pickup station", (ctx, s) => drawStation(ctx, CELL.PICKUP, 0, 0, s)],
  ["Dropoff bay", (ctx, s) => drawStation(ctx, CELL.DROPOFF, 0, 0, s)],
  ["Charging pad", (ctx, s) => drawStation(ctx, CELL.CHARGER, 0, 0, s)],
  ["Package waiting", (ctx, s, dpr) => drawCrate(ctx, 0, 0, s, 1, dpr)],
  ["Bot", (ctx, s) => drawBot(ctx, 0, 0, s, { charge: 0.82, heading: 1, carrying: null, stranded: false })],
  ["Carrying", (ctx, s) => drawBot(ctx, 0, 0, s, { charge: 0.45, heading: 3, carrying: 1, stranded: false })],
  ["Flat battery", (ctx, s) => drawBot(ctx, 0, 0, s, { charge: 0, heading: 1, carrying: null, stranded: true })],
];

function paintWall(ctx, s, dpr) {
  ctx.fillStyle = WALL_FILL;
  ctx.fillRect(0, 0, s, s);
  ctx.strokeStyle = rgba(P.chalk, 0.26);
  ctx.lineWidth = 1 / dpr;
  ctx.beginPath();
  for (let o = -s; o < s * 2; o += 4) {
    ctx.moveTo(o, 0);
    ctx.lineTo(o + s, s);
  }
  ctx.stroke();
  ctx.strokeStyle = rgba(P.chalk, 0.22);
  ctx.strokeRect(0.5, 0.5, s - 1, s - 1);
}

function buildKey() {
  const host = $("key");
  host.replaceChildren();
  const dpr = window.devicePixelRatio || 1;
  const size = 18;
  for (const [label, paint] of KEY_ITEMS) {
    const li = document.createElement("li");
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(size * dpr);
    canvas.height = Math.round(size * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = rgba(P.ink, 0.42);
    ctx.fillRect(0, 0, size, size);
    paint(ctx, size, dpr);
    const text = document.createElement("span");
    text.textContent = label;
    li.append(canvas, text);
    host.append(li);
  }
}

// -- wiring -------------------------------------------------------------------

function fillSelect(select, items, value) {
  select.replaceChildren();
  for (const item of items) {
    const option = document.createElement("option");
    option.value = item.key;
    option.textContent = item.name || item.label;
    if (item.description) option.title = item.description;
    select.append(option);
  }
  if (value !== undefined && items.some((item) => item.key === value)) select.value = value;
}

/** Re-render every canvas when the device pixel ratio changes.
 *
 *  The sheet and the chart each observe their own wrapper, so a window resize is
 *  already covered; the window listener removed from bindControls duplicated that
 *  and additionally called buildKey(), tearing down and rebuilding eight canvases
 *  on every resize event of a drag. What no ResizeObserver can see is
 *  devicePixelRatio changing while the box keeps its size, which is what dragging
 *  the window to a monitor with another scale factor does: every backing store is
 *  then the wrong resolution. A resolution media query fires exactly then, and
 *  only then. */
function watchPixelRatio() {
  const query = matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`);
  query.addEventListener(
    "change",
    () => {
      sheet.resize();
      chart.render();
      for (const trend of [...trendCharts, ...trainCharts]) trend.render();
      buildKey();
      watchPixelRatio(); // that query can never match again; arm one for the new ratio
    },
    { once: true },
  );
}

function bindControls() {
  $("step").addEventListener("click", () => {
    stopPlayback();
    stepTicks(1);
  });
  $("play").addEventListener("click", togglePlayback);
  $("ff").addEventListener("click", () => {
    stopPlayback();
    stepTicks(10);
  });
  $("reset").addEventListener("click", resetEpisode);
  $("layout").addEventListener("change", () => openSession());
  $("algorithm").addEventListener("change", () => {
    renderParams();
    openSession();
  });
  $("seed").addEventListener("change", () => openSession());
  $("bench").addEventListener("click", runBenchmark);
  $("train").addEventListener("click", runTraining);
  // The chip is the shortest route from "this thing is untrained" to the control
  // that fixes it, which is otherwise a scroll away.
  $("modelState").addEventListener("click", () => {
    const panel = $("training");
    if (panel.hidden) return;
    panel.scrollIntoView({ behavior: REDUCE.matches ? "auto" : "smooth", block: "center" });
    // Disabled while a run is in flight, and focus() on a disabled button is a
    // no-op: scrolling to a control that cannot be pressed is enough of a lie
    // without also pretending the focus went somewhere.
    const button = $("train");
    if (!button.disabled) button.focus();
  });

  window.addEventListener("keydown", (event) => {
    const target = event.target;
    let onButton = false;
    if (target instanceof HTMLElement) {
      const tag = target.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || target.isContentEditable) return;
      // Space is how a focused button is pressed, so the shortcut has to yield it:
      // clicking the "untrained" chip -- whose whole job is to hand over the Train
      // control -- and pressing Space started playback of the untrained policy
      // instead of training it. Only Space, though. ArrowRight and R do nothing to
      // a button, so exempting the whole element would cost the step and reset
      // shortcuts for the rest of the run to anyone who reached a button by hand.
      onButton = tag === "BUTTON";
    }
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.code === "Space") {
      if (onButton) return;
      event.preventDefault();
      togglePlayback();
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      stopPlayback();
      stepTicks(1);
    } else if (event.key === "r" || event.key === "R") {
      event.preventDefault();
      resetEpisode();
    }
  });

  REDUCE.addEventListener("change", () => {
    sheet.dirty = true;
  });
  watchPixelRatio();

  // A tab that is closed or navigated away never runs another line of this file,
  // and its session would sit pinned on the server until the TTL sweep. pagehide
  // is the last event a page reliably gets -- unload never fires on iOS -- and a
  // plain fetch is cancelled with the document, hence keepalive. If the page comes
  // back from the bfcache the session is gone and the first request 404s, which
  // withSession already recovers from.
  window.addEventListener("pagehide", () => {
    const id = S.session;
    if (!id) return;
    S.session = null;
    closeSession(id, { unloading: true });
  });
}

async function boot() {
  buildReadouts();
  buildTrends();
  buildTrainCharts();
  buildKey();
  bindControls();
  syncTransport();
  try {
    S.meta = await api("/api/meta");
  } catch (err) {
    // Both bails below have to leave a truthful status line and a coherent
    // transport row: returning while the status still read "Opening a session..."
    // and every button held its boot-time disabled state made the console look
    // like it was still working on it, forever.
    S.fault =
      "Could not reach the simulator, so no session is open. Check that the server is running, then reload this page.";
    notice("Could not reach the simulator. Check that the server is running, then reload this page.");
    console.warn("fleetbot:", err);
    renderStatus();
    syncTransport();
    return;
  }
  // The work budget is the server's, published so the client can compose requests
  // it will accept instead of discovering the 400 after the fact. A server that
  // does not send it leaves the clamps open and that 400 as the only guard.
  const budget = Number(S.meta.max_work_ticks);
  S.workBudget = Number.isFinite(budget) && budget > 0 ? budget : Infinity;
  const layouts = S.meta.layouts || [];
  const algorithms = S.meta.algorithms || [];
  fillSelect($("layout"), layouts, S.meta.spec.layout);
  fillSelect($("algorithm"), algorithms, algorithms.length ? algorithms[0].key : undefined);
  if (!algorithms.length) {
    S.fault = "No session is open: the server has no controllers registered, so there is nothing to run.";
    notice("The server has no controllers registered, so there is nothing to run yet.");
    renderStatus();
    syncTransport();
    return;
  }
  renderParams();
  await openSession();
}

boot();
