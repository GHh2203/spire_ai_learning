"""Windows H100 export profiles. Keep the router out of SpireNet discovery."""
from __future__ import annotations

import argparse
import copy
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADVISOR = ROOT / "learning/github_projects/spire-advisor"
sys.path[:0] = [str(ADVISOR / "server"), str(ROOT)]

import numpy as np
import torch

from advisor_server import AdvisorTCPServer
from infer import AdvisorEngine
from spire import schema as S
from spire.model import batch_fast_flags_from_encoded
from spire.proto import parse_frame
from spire.tokenize import Ent
from training_project.coop_trainer.coop_router_moe import (
    CHAR_TO_IDX, CoopRouterMoE, EpisodeCoopTracker, ego_canonicalize_frame_for_seat,
    extract_coop_step_features, mask_non_ego_tokens_in_batch,
)


def verify(root: Path, profile: str):
    groups = {"coop", "router"} if profile == "coop" else {"solo"}
    wanted = {}
    for line in Path(__file__).with_suffix(".sha256").read_text().splitlines():
        digest, name = line.split()
        path = root / name
        if path.parent.name in groups:
            wanted[path] = digest
    if len(wanted) != (6 if profile == "coop" else 5):
        raise ValueError("Incomplete H100 manifest")
    if set((root / profile).glob("*.pt")) != {p for p in wanted if p.parent.name == profile}:
        raise ValueError(f"Expected exactly the five {profile} specialists from windows/h100.sha256")
    for path, digest in wanted.items():
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Weight checksum mismatch: {path.name}")
    return {p.name.split("-")[0]: p for p in wanted if p.parent.name == profile}


class CoopRuntime:
    """Single-actor Mod frames, with the same canonicalization and features as the trainer."""
    alpha = 0.22  # recommended_action_alpha in the selected checkpoint's handoff

    def __init__(self, path, model, specialists):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.net = CoopRouterMoE(d_model=model.net.config.d_model)
        self.net.load_state_dict(ck["router_ema_state"], strict=True)
        self.net.eval().requires_grad_(False)
        self.specialists = specialists
        self.ids = {model.vocab.id("character", k): CHAR_TO_IDX[k] for k in specialists}
        self.mend = model.vocab["rest_option"].index.get("MEND", -1)

    def prepare(self, frame, model, seat, history):
        seats = frame.tables[int(S.Table.SEATS)]
        acts = frame.tables[int(S.Table.ACTIONS)]
        if (seat is None or not 2 <= frame.n_seats <= 4 or seats is None or
                len(seats) != frame.n_seats or seat >= len(seats) or
                int(frame.gvals[S.G.VIEW_SEAT]) != seat or
                int(frame.gvals[S.G.ACTING_SEAT]) not in (-1, seat) or
                not np.all(acts[:, S.ActionCol.SEAT] == seat)):
            raise ValueError("CoopRouter requires one consistent seat per Mod request")
        ids = tuple(int(x) for x in seats[:, S.SeatCol.CHARACTER_ID])
        if any(i not in self.ids for i in ids):
            raise ValueError("Unknown character in team")
        name = model.effective_character
        if (self.specialists.get(name) != model.ckpt_path.resolve() or
                model.vocab.id("character", name) != ids[seat]):
            raise ValueError("CoopRouter requires the matching base specialist")
        ego = ego_canonicalize_frame_for_seat(frame, seat, self.mend, S)
        enc = model.tok.encode_batch([ego], sort=False)
        enc.cond[0, 1:6] = (1, ids[seat], 0, 0, 0)
        enc.history[0] = history
        flags = batch_fast_flags_from_encoded(enc, 0, 1, model.tok.layout)
        batch = model.tok.collate(enc.samples())
        mask_non_ego_tokens_in_batch(batch, model.tok.layout, Ent, S)
        return batch, flags, ids

    @torch.inference_mode()
    def residual(self, frame, model, seat, ids, hidden, legal, previous):
        key = (frame.episode_id, seat, ids)
        floor = int(frame.gvals[S.G.TOTAL_FLOOR])
        if previous and previous[0] == key and previous[1] <= floor:
            tracker, macro, micro = copy.deepcopy(previous[2]), previous[3], previous[4]
        else:
            tracker = EpisodeCoopTracker(len(ids))
            macro, micro = self.net.init_memories(1, model.device)
        # The Mod supplies only this seat's actions. Do not invent teammates' choices
        # or reuse another player's private state. Team features use the public board.
        sf, sm, tf, af, actors, targets = extract_coop_step_features(frame, model.vocab, S, tracker)
        ctx = torch.zeros((1, 4, hidden.size(-1)), device=model.device)
        ctx[0, seat] = hidden[0, 0]
        cids = torch.zeros((1, 4), dtype=torch.long, device=model.device)
        cids[0, :len(ids)] = torch.tensor([self.ids[c] for c in ids], device=model.device)
        def batch(x):
            return torch.as_tensor(x, device=model.device).unsqueeze(0)
        out = self.net(ctx, cids, batch(sf), batch(sm), batch(tf), batch(af),
                       batch(actors), batch(targets), batch(legal), macro, micro,
                       torch.tensor([bool(frame.gvals[S.G.IN_COMBAT])], device=model.device))
        delta = out["delta_logits"][0].float().cpu().numpy() * self.alpha
        if delta.shape != legal.shape or not np.isfinite(delta[legal]).all():
            raise ValueError("Invalid CoopRouter scores")
        # Subtracting a per-seat anchor is a constant for all actions in this request.
        return np.where(legal, delta, 0.0), (key, floor, tracker, out["next_h_macro"], out["next_h_micro"])


def load_profile(root, profile):
    root = root.resolve()
    models = verify(root, profile)
    engine = AdvisorEngine(models["DEFECT"], device="cpu", vocab_dir=ADVISOR / "vocab",
                           models_dir=root / profile, char_ckpts=models, dread_char_ckpts={},
                           allow_auto_switch=True)
    if profile == "coop":
        engine.coop_runtime = CoopRuntime(root / "router/coop_router_best_val.pt", engine.model, models)
    return engine


class AutoProfile:
    """One port and one game protocol. Keep specialist caches and trackers independent."""
    def __init__(self, root):
        self.solo = load_profile(root, "solo")
        self.coop = load_profile(root, "coop")
        self._party_models = dict(self.coop.char_ckpts)
        if (self.solo.model.reset_flags, self.solo.model.vocab.hash) != (
                self.coop.model.reset_flags, self.coop.model.vocab.hash):
            raise ValueError("Incompatible solo/coop handshake")
        self.model = self.solo.model
        # One public companion context, including observations from the multiplayer engine.
        for attr in ("spiremate_brief", "spiremate_companion", "spiremate_voice"):
            setattr(self.coop, attr, getattr(self.solo, attr))

    def _prepare_party(self, party):
        """Warm verified co-op specialists only. Do not touch active model or advance a seat."""
        if (not isinstance(party, list) or not 2 <= len(party) <= 4
                or any(not isinstance(c, str) or c not in self._party_models for c in party)):
            return {"ok": False, "error": "Expected 2-4 known characters"}
        engine = self.coop
        for char in dict.fromkeys(party):
            path = self._party_models[char].resolve()
            with engine.lock:
                if any(m.ckpt_path.resolve() == path for m in engine._hot_models.values()):
                    continue
                model = engine._load_model_with_auto_fallback(
                    path, weights=engine.model.weights, rules_mode=engine.model.requested_rules_mode)
                engine._cache_hot_model(model)
        return {"ok": True}

    def handle_request(self, header, frame_bytes):
        op = header.get("op")
        if op == "spmt_team_profile":
            companion = self.solo.spiremate_companion
            if frame_bytes:
                return {"ok": False, "error": "Unexpected profile attachment"}
            with companion._lock:
                cid = companion.library.save_team_profile(header.get("profile"))
            return {"ok": True, "card_id": cid}
        if op == "spmt_list_cards" and header.get("names_only") is True and header.get("team_previews") is True:
            companion = self.solo.spiremate_companion
            with companion._lock:
                lib = companion.library
                rows = lib.identities()
                for row in rows:
                    c = lib.get(row["card_id"])
                    if c.public_avatar:
                        row.update(avatar=c.public_avatar, style=c.public_style())
            return {"ok": True, "cards": rows, "team_previews": True}
        if op == "prepare_party":
            return self._prepare_party(header.get("party"))
        if op == "infer":
            count = parse_frame(frame_bytes).n_seats
            if not 1 <= count <= 4:
                raise ValueError("Expected 1-4 seats")
            engine = self.solo if count == 1 else self.coop
            result = engine.handle_request(header, frame_bytes)
            return dict(result, h100_profile="solo" if count == 1 else "coop")
        if op == "reset":
            a = self.solo.handle_request(header, frame_bytes)
            b = self.coop.handle_request(header, frame_bytes)
            return dict(a, cleared=a["cleared"] or b["cleared"])
        if op == "reload" or (op == "select_model" and header.get("model") != "auto"):
            return {"ok": False, "error": "H100 Auto requires automatic character selection"}
        result = self.solo.handle_request(header, frame_bytes)
        if op in ("hello", "list_models", "select_model"):
            return dict(result, h100_profile="auto", coop_router_available=True, prepare_party=True,
                        available_models=[], available_character_models={})
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=["solo", "coop", "auto"])
    parser.add_argument("--models", type=Path, required=True)
    args = parser.parse_args()
    engine = AutoProfile(args.models) if args.profile == "auto" else load_profile(args.models, args.profile)
    port = {"auto": 47810, "solo": 47811, "coop": 47812}[args.profile]
    with AdvisorTCPServer(("127.0.0.1", port), engine) as server:
        print(f"SpireMate {args.profile} | 127.0.0.1:{port} | CPU | SHA-256 verified", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
