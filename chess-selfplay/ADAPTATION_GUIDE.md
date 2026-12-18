# Adaptation Guide: Plugging In Your Supervised Chess Model

This framework isolates all board/move encoding and neural network architecture behind **exactly two files**:
1. [`cpp/codec.hpp`](cpp/codec.hpp)
2. [`python/model_adapter.py`](python/model_adapter.py)

You do **not** need to modify `cpp/mcts_engine.cpp`, `python/self_play.py`, `python/replay_buffer.py`, or `python/train.py`.

> **Note:** Out of the box, `cpp/codec.hpp` already matches `src/chessnet/encoding/` (`version="v2"`, 51 `float32` input planes, 4672 AlphaZero actions, 8-ply move history, canonical perspective flip). If your teammate's supervised model uses that exact encoding, you can skip Step 1!

---

## Step 1: Update `cpp/codec.hpp` (Only If Input/Action Encoding Differs)
1. Set the compile-time metadata constants in `namespace codec`:
   - `InputScalar` (`float` or `std::uint8_t`) and `INPUT_DTYPE` (`"float32"` or `"uint8"`).
   - `NUM_PLANES` (channel count `C` of `(C, 8, 8)`).
   - `ACTION_SIZE` (policy head output dimension).
   - `HISTORY_LEN` (how many recent plies `mcts_engine.cpp` passes via `BoardHistory`).
   - `USE_PERSPECTIVE_FLIP` (`true` if boards are mirrored for Black to move).
2. Update `encode_board_into(board, history, out, legal_moves_opt)` to fill `out[0 .. NUM_PLANES*64 - 1]`.
   - Use `standard_move_squares(move, from_sq, to_sq)` when reading castling moves from `history.moves` (`chess.hpp` represents castling internally as king-captures-rook).
3. Update `encode_move(move, turn)` and `decode_move(action_id, board)` to map `chess::Move <-> [0, ACTION_SIZE)`.
4. Recompile the extension:
   ```bash
   python setup.py build_ext --inplace
   ```

---

## Step 2: Implement `CustomModelAdapter` in `python/model_adapter.py`
Subclass `BaseModelAdapter` in `python/model_adapter.py`:
```python
class CustomModelAdapter(BaseModelAdapter):
    def __init__(self, cfg: dict, device: torch.device | str = "cuda") -> None:
        super().__init__(device)
        # 1. Instantiate your teammate's nn.Module using self.num_planes & self.action_size
        self.model = YourTeammateNet(in_planes=self.num_planes, action_size=self.action_size).to(self.device)
        # 2. Optionally load supervised pretrained weights on startup:
        # pretrained = cfg.get("model", {}).get("pretrained_weights")
        # if pretrained: ...

    @torch.inference_mode()
    def infer(self, batch_gpu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.model.eval()
        # Normalize uint8 -> float32 if needed, run forward pass, and return:
        #   policy_logits: float32 (B, self.action_size)
        #   scalar_value:  float32 (B,) in [-1, 1] (e.g. WDL: P(Win) - P(Loss), or tanh(v))
        ...

    def compute_loss(self, batch_dict: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        # Use batch_dict["states"], batch_dict["pi"], batch_dict["wdl_target"] (or outcome_z),
        # batch_dict["next_pi"], batch_dict["has_next_pi"]
        ...

    def save_checkpoint(self, path, extra=None): ...
    def load_checkpoint(self, path): ...
```
Then register `"custom"` inside `build_adapter(name, cfg, device)` in `python/model_adapter.py`.

---

## Step 3: Verify 1-to-1 Parity with `tests/test_parity.py`
Run the 50-FEN parity & 1-visit MCTS sanity suite before launching RL:
```bash
pytest tests/test_parity.py -v
pytest tests/test_engine.py -v
```
If you changed `codec.hpp` to a new plane/action spec, update the Python reference encoder import inside `tests/test_parity.py` to point to your teammate's Python encoder and confirm `np.allclose` passes across all 50 FENs.

---

## Step 4: Start RL Fine-Tuning from Supervised Weights
1. Update `python/config.yaml` (e.g., `model.adapter: "custom"`, lower `training.lr` such as `2.0e-4` when fine-tuning from supervised weights, and adjust `engine.n_full` / `engine.num_games` to fit your GPU).
2. Benchmark Ping-Pong throughput first:
   ```bash
   python scripts/benchmark_nps.py --adapter dummy_resnet --games 64
   ```
3. Launch training (with automatic checkpointing & resume):
   ```bash
   python python/train.py --config python/config.yaml --adapter custom --checkpoint-dir checkpoints --resume
   ```
