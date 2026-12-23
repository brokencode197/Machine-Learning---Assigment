const board = document.querySelector("#board");
const moves = document.querySelector("#moves");
const status = document.querySelector("#status");
const setup = document.querySelector("#setup");
const game = document.querySelector("#game");
const play = document.querySelector("#play");
const setupError = document.querySelector("#setup-error");
const playingAs = document.querySelector("#playing-as");
const noMoves = document.querySelector("#no-moves");
const reset = document.querySelector("#reset");
const undoBtn = document.querySelector("#undo");
const promotion = document.querySelector("#promotion");
const modelBanner = document.querySelector("#model");
const setupCkpt = document.querySelector("#setup-ckpt");
const gameCkpt = document.querySelector("#game-ckpt");
const setupRefresh = document.querySelector("#setup-refresh");
const gameRefresh = document.querySelector("#game-refresh");
const setupCkptHint = document.querySelector("#setup-ckpt-hint");

const evalBox = document.querySelector("#eval-box");
const wdlBar = document.querySelector("#wdl-bar");
const wdlNums = document.querySelector("#wdl-nums");
const wdlWhiteBar = document.querySelector("#wdl-white-bar");
const wdlDrawBar = document.querySelector("#wdl-draw-bar");
const wdlBlackBar = document.querySelector("#wdl-black-bar");
const wdlWhiteText = document.querySelector("#wdl-white");
const wdlDrawText = document.querySelector("#wdl-draw");
const wdlBlackText = document.querySelector("#wdl-black");
const pliesRow = document.querySelector("#plies-row");
const pliesValue = document.querySelector("#plies-value");
const latencyRow = document.querySelector("#latency-row");
const latencyValue = document.querySelector("#latency-value");
const mctsMetaRow = document.querySelector("#mcts-meta-row");
const mctsMetaValue = document.querySelector("#mcts-meta-value");
const mctsTopTable = document.querySelector("#mcts-top-table");
const mctsTopBody = document.querySelector("#mcts-top-body");
const modeButtons = [...document.querySelectorAll(".mode-btn")];
const mctsParamGrids = [...document.querySelectorAll(".mcts-params")];
const mctsInputs = [...document.querySelectorAll("[data-param]")];

const pieces = {k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟"};
const names = {k: "Vua", q: "Hậu", r: "Xe", b: "Tượng", n: "Mã", p: "Tốt"};
const endings = {
  checkmate: "Chiếu hết", stalemate: "Hết nước đi", insufficient_material: "Không đủ quân",
  seventyfive_moves: "Luật 75 nước", fifty_moves: "Luật 50 nước",
  threefold_repetition: "Lặp thế ba lần", fivefold_repetition: "Lặp thế năm lần",
};

let state = null;
let player = "white";
let selected = null;
let busy = false;
let drag = null;
let ignoreClick = false;
let selectedCheckpoint = "";
let checkpointList = [];
let inferMode = "policy";
const mctsConfig = {
  simulations: 100,
  batch_size: 16,
  c_puct: 1.5,
  fpu_reduction: 0.2,
  virtual_loss: 1.0,
};

function syncModeUi() {
  for (const btn of modeButtons) {
    btn.classList.toggle("active", btn.dataset.mode === inferMode);
  }
  for (const grid of mctsParamGrids) {
    grid.hidden = inferMode !== "mcts";
  }
}

for (const btn of modeButtons) {
  btn.addEventListener("click", () => {
    inferMode = btn.dataset.mode;
    syncModeUi();
  });
}

for (const input of mctsInputs) {
  input.addEventListener("input", () => {
    const key = input.dataset.param;
    const raw = input.value;
    const num = Number(raw);
    if (!Number.isFinite(num)) return;
    mctsConfig[key] = (key === "simulations" || key === "batch_size") ? Math.round(num) : num;
    for (const peer of mctsInputs) {
      if (peer !== input && peer.dataset.param === key) {
        peer.value = raw;
      }
    }
  });
}

function formatModelBanner(meta) {
  if (!meta) return "";
  const parts = [meta.id || meta.checkpoint, meta.version, meta.kernel, meta.backend];
  if (meta.size_mb != null) parts.push(`${meta.size_mb} MB`);
  return parts.filter(Boolean).join(" · ");
}

function syncSelects(items) {
  checkpointList = items;
  const prev = selectedCheckpoint;
  const usable = items.filter(item => item.available);
  if (!items.length) {
    selectedCheckpoint = "";
  } else if (usable.some(item => item.id === prev)) {
    selectedCheckpoint = prev;
  } else if (usable.length) {
    selectedCheckpoint = usable[0].id;
  } else {
    selectedCheckpoint = "";
  }

  for (const sel of [setupCkpt, gameCkpt]) {
    sel.replaceChildren();
    if (!items.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "Chưa có checkpoint trong checkpoints/";
      sel.append(opt);
      sel.disabled = true;
      continue;
    }
    sel.disabled = false;
    for (const item of items) {
      const opt = document.createElement("option");
      opt.value = item.id;
      const tag = item.ext === ".onnx" ? "ONNX" : "PT";
      opt.textContent = `${item.name} [${tag} · ${item.size_mb} MB]${item.available ? "" : " (thiếu runtime)"}`;
      opt.disabled = !item.available;
      if (item.id === selectedCheckpoint) opt.selected = true;
      sel.append(opt);
    }
  }

  setupCkptHint.textContent = items.length
    ? `Tìm thấy ${items.length} checkpoint trong checkpoints/.`
    : "Chưa tìm thấy file .onnx hoặc .pt nào trong checkpoints/.";
  updatePlayButton();
}

function updatePlayButton() {
  play.disabled = busy || !selectedCheckpoint || !setup.querySelector("input:checked");
}

async function fetchModelInfo(ckptId) {
  if (!ckptId) {
    modelBanner.textContent = "Chưa chọn checkpoint.";
    return;
  }
  modelBanner.textContent = `Đang nạp ${ckptId}…`;
  try {
    const res = await fetch(`/model?checkpoint=${encodeURIComponent(ckptId)}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Không nạp được model");
    modelBanner.textContent = formatModelBanner(data);
  } catch (err) {
    modelBanner.textContent = `Lỗi nạp model: ${err.message}`;
  }
}

async function refreshCheckpoints({loadInfo = true} = {}) {
  setupRefresh.disabled = gameRefresh.disabled = true;
  try {
    const res = await fetch("/checkpoints");
    const data = await res.json();
    syncSelects(data.checkpoints || []);
    if (loadInfo && selectedCheckpoint) {
      await fetchModelInfo(selectedCheckpoint);
    } else if (!selectedCheckpoint) {
      modelBanner.textContent = "Không có checkpoint khả dụng trong checkpoints/.";
    }
  } catch (err) {
    modelBanner.textContent = `Lỗi quét checkpoints: ${err.message}`;
  } finally {
    setupRefresh.disabled = gameRefresh.disabled = false;
  }
}

function render() {
  if (!state) return;
  const forward = player === "white";
  const files = [...(forward ? "abcdefgh" : "hgfedcba")];
  const ranks = [...(forward ? "87654321" : "12345678")];
  const targets = new Set(state.legal.filter(move => move.startsWith(selected ?? " "))
    .map(move => move.slice(2, 4)));
  const movable = new Set(state.legal.map(move => move.slice(0, 2)));
  const last = state.moves.at(-1);
  const focused = document.activeElement?.dataset.square;
  const squares = [];

  for (const [row, rank] of ranks.entries()) {
    for (const [column, file] of files.entries()) {
      const square = file + rank;
      const piece = state.pieces[square];
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.square = square;
      button.className = `square ${(row + column) % 2 ? "dark" : "light"}`;
      if (movable.has(square)) button.classList.add("movable");
      button.setAttribute("aria-label", piece
        ? `${square}, ${names[piece.toLowerCase()]} ${piece === piece.toUpperCase() ? "Trắng" : "Đen"}`
        : square);
      button.setAttribute("aria-pressed", String(square === selected));
      if (last && [last.slice(0, 2), last.slice(2, 4)].includes(square)) button.classList.add("last");
      if (state.check === square) button.classList.add("checked");
      if (selected === square) button.classList.add("selected");
      if (targets.has(square)) {
        button.classList.add("target");
        if (piece) button.classList.add("capture");
      }

      function addLabel(text, className) {
        const label = document.createElement("span");
        label.className = className;
        label.textContent = text;
        label.setAttribute("aria-hidden", "true");
        button.append(label);
      }

      if (piece) addLabel(pieces[piece.toLowerCase()], `piece ${piece === piece.toUpperCase() ? "white" : "black"}`);
      if (column === 0) addLabel(rank, "coord rank");
      if (row === 7) addLabel(file, "coord file");
      squares.push(button);
    }
  }
  board.replaceChildren(...squares);
  if (focused) board.querySelector(`[data-square="${focused}"]`)?.focus();

  const rows = [];
  for (let index = 0; index < state.san.length; index += 2) {
    const row = document.createElement("tr");
    const number = document.createElement("th");
    number.scope = "row";
    number.textContent = index / 2 + 1;
    row.append(number);
    for (const ply of [index, index + 1]) {
      const cell = document.createElement("td");
      cell.textContent = state.san[ply] ?? "";
      if (ply === state.san.length - 1) cell.classList.add("current");
      row.append(cell);
    }
    rows.push(row);
  }
  moves.replaceChildren(...rows);
  noMoves.hidden = rows.length > 0;
  const scroller = moves.closest(".move-scroll");
  scroller.scrollTop = scroller.scrollHeight;

  if (state.model) modelBanner.textContent = formatModelBanner(state.model);
  playingAs.textContent = player === "white" ? "Bạn cầm Trắng" : "Bạn cầm Đen";
  status.textContent = state.result
    ? `${endings[state.ending] ?? "Kết thúc ván"} · ${state.result}`
    : state.check ? "Đến lượt bạn. Vua đang bị chiếu." : "Đến lượt bạn.";

  const minMovesToUndo = player === "white" ? 2 : 3;
  undoBtn.disabled = busy || state.moves.length < minMovesToUndo;

  const ev = state.eval;
  if (ev && ev.white != null && ev.draw != null && ev.black != null) {
    const wPct = (ev.white * 100).toFixed(1);
    const dPct = (ev.draw * 100).toFixed(1);
    const bPct = (ev.black * 100).toFixed(1);
    evalBox.hidden = false;
    wdlBar.hidden = false;
    wdlNums.hidden = false;
    wdlWhiteBar.style.width = `${wPct}%`;
    wdlDrawBar.style.width = `${dPct}%`;
    wdlBlackBar.style.width = `${bPct}%`;
    wdlWhiteText.textContent = `T ${wPct}%`;
    wdlDrawText.textContent = `H ${dPct}%`;
    wdlBlackText.textContent = `Đ ${bPct}%`;
    if (ev.plies_left != null && ev.moves_left != null) {
      pliesRow.hidden = false;
      pliesValue.textContent = `~${ev.moves_left.toFixed(1)} nước (${Math.round(ev.plies_left)} ply)`;
    } else {
      pliesRow.hidden = true;
    }
    if (state.inference_ms != null) {
      latencyRow.hidden = false;
      latencyValue.textContent = `${state.inference_ms.toFixed(1)} ms`;
    } else {
      latencyRow.hidden = true;
    }
    if (state.mcts) {
      const m = state.mcts;
      mctsMetaRow.hidden = false;
      mctsMetaValue.textContent = `${m.nn_evals} eval / ${m.batches} batch (B=${m.batch_size})`;
      const top = m.top_moves || [];
      if (top.length) {
        mctsTopTable.hidden = false;
        mctsTopBody.replaceChildren(
          ...top.map(item => {
            const tr = document.createElement("tr");
            const vals = [
              item.san,
              String(item.visits),
              `${(item.prior * 100).toFixed(1)}%`,
              item.q.toFixed(2),
            ];
            for (const text of vals) {
              const td = document.createElement("td");
              td.textContent = text;
              tr.append(td);
            }
            return tr;
          }),
        );
      } else {
        mctsTopTable.hidden = true;
      }
    } else {
      mctsMetaRow.hidden = true;
      mctsTopTable.hidden = true;
    }
  } else {
    evalBox.hidden = true;
  }
}

async function submit(history, nextPlayer = player) {
  if (busy || !selectedCheckpoint) return;
  const starting = !state;
  busy = reset.disabled = undoBtn.disabled = gameCkpt.disabled = true;
  updatePlayButton();
  setupError.hidden = true;
  if (starting) play.textContent = "Đang nạp model…";
  board.setAttribute("aria-busy", "true");
  status.textContent = "ChessNet đang xem thế cờ…";
  try {
    const response = await fetch("/turn", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        moves: history,
        color: nextPlayer,
        checkpoint: selectedCheckpoint,
        mode: inferMode,
        mcts: inferMode === "mcts" ? mctsConfig : undefined,
      }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Lỗi máy chủ");
    state = result;
    player = nextPlayer;
    selected = null;
    setup.hidden = true;
    game.hidden = false;
    render();
    if (starting) board.querySelector(".movable")?.focus({preventScroll: true});
  } catch (error) {
    const feedback = starting ? setupError : status;
    feedback.textContent = `Lỗi: ${error.message}`;
    feedback.hidden = false;
  } finally {
    busy = reset.disabled = gameCkpt.disabled = false;
    play.textContent = "Chơi";
    updatePlayButton();
    if (state) {
      const minMovesToUndo = player === "white" ? 2 : 3;
      undoBtn.disabled = state.moves.length < minMovesToUndo;
    }
    board.removeAttribute("aria-busy");
  }
}

async function moveTo(from, to) {
  const candidates = state.legal.filter(move => move.startsWith(from + to));
  if (!candidates.length) return;
  let move = candidates[0];
  if (candidates.length > 1) {
    promotion.returnValue = "";
    promotion.showModal();
    await new Promise(resolve => promotion.addEventListener("close", resolve, {once: true}));
    move = candidates.find(candidate => candidate[4] === promotion.returnValue);
  }
  if (move) await submit([...state.moves, move]);
}

board.addEventListener("click", async event => {
  const square = event.target.closest(".square")?.dataset.square;
  if (ignoreClick && event.detail > 0) {
    ignoreClick = false;
    return;
  }
  if (!square || busy || !state || state.result) return;
  if (selected && state.legal.some(move => move.startsWith(selected + square))) {
    await moveTo(selected, square);
    return;
  }
  selected = selected !== square && state.legal.some(move => move.startsWith(square)) ? square : null;
  render();
});

board.addEventListener("pointerdown", event => {
  if (drag || !event.isPrimary || event.button !== 0) return;
  ignoreClick = false;
  const source = event.target.closest(".movable");
  if (busy || !source) return;
  drag = {id: event.pointerId, square: source.dataset.square, x: event.clientX, y: event.clientY, ghost: null};
});

window.addEventListener("pointermove", event => {
  if (drag?.id !== event.pointerId) return;
  if (!drag.ghost) {
    if (Math.hypot(event.clientX - drag.x, event.clientY - drag.y) < 6) return;
    selected = drag.square;
    render();
    const source = board.querySelector('[data-square="' + drag.square + '"]');
    drag.ghost = source.querySelector(".piece").cloneNode(true);
    drag.ghost.classList.add("drag-ghost");
    drag.ghost.style.font = getComputedStyle(source).font;
    document.body.append(drag.ghost);
    source.classList.add("drag-source");
    board.setPointerCapture(drag.id);
  }
  drag.ghost.style.left = `${event.clientX}px`;
  drag.ghost.style.top = `${event.clientY}px`;
});

function finishDrag(event) {
  if (drag?.id !== event.pointerId) return;
  const {square, ghost} = drag;
  drag = null;
  if (!ghost) return;

  const target = event.type === "pointerup"
    ? document.elementFromPoint(event.clientX, event.clientY)?.closest(".square")
    : null;
  const destination = target && board.contains(target) ? target.dataset.square : null;
  ghost.remove();
  ignoreClick = true;
  if (board.hasPointerCapture(event.pointerId)) board.releasePointerCapture(event.pointerId);
  render();
  if (destination) moveTo(square, destination);
}

window.addEventListener("pointerup", finishDrag);
window.addEventListener("pointercancel", finishDrag);
board.addEventListener("lostpointercapture", finishDrag);

setupCkpt.addEventListener("change", () => {
  selectedCheckpoint = setupCkpt.value;
  gameCkpt.value = selectedCheckpoint;
  updatePlayButton();
  fetchModelInfo(selectedCheckpoint);
});

gameCkpt.addEventListener("change", () => {
  selectedCheckpoint = gameCkpt.value;
  setupCkpt.value = selectedCheckpoint;
  fetchModelInfo(selectedCheckpoint);
  if (state && !state.result) {
    submit([...state.moves], player);
  }
});

setupRefresh.addEventListener("click", () => refreshCheckpoints({loadInfo: true}));
gameRefresh.addEventListener("click", () => refreshCheckpoints({loadInfo: false}));

setup.addEventListener("change", updatePlayButton);
setup.addEventListener("submit", event => {
  event.preventDefault();
  submit([], new FormData(setup).get("color"));
});

undoBtn.addEventListener("click", () => {
  if (!state || busy) return;
  // Pop last 2 plies (AI reply + player's previous move)
  const targetLen = Math.max(player === "white" ? 0 : 1, state.moves.length - 2);
  submit(state.moves.slice(0, targetLen), player);
});

reset.addEventListener("click", () => {
  state = null;
  selected = null;
  game.hidden = true;
  setup.hidden = false;
  refreshCheckpoints({loadInfo: true});
});

refreshCheckpoints({loadInfo: true});
