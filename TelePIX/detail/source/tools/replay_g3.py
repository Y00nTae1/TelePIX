"""Replay measured G3 camera frames and synchronized expert logs."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import struct
import sys
from zipfile import BadZipFile, ZipFile
import zlib

from PIL import Image
from sim.g3_raw import CAMERAS, attempt_status, attempts_for, ledger, open_image
from sim.g3_split import COLLECT_BLOCKS, load_placements, read_json


class StoredPrefix:
    """Open complete, CRC-verified PNG members from an interrupted stored ZIP."""

    HEADER = struct.Struct("<IHHHHHIIIHH")

    def __init__(self, path):
        self.path = path
        self.index = {}
        size = path.stat().st_size
        with path.open("rb") as stream:
            while len(header := stream.read(self.HEADER.size)) == self.HEADER.size:
                signature, _, flags, method, _, _, crc, compressed, uncompressed, name_len, extra_len = (
                    self.HEADER.unpack(header))
                if signature != 0x04034B50 or method != 0 or flags & 8 or compressed != uncompressed:
                    break
                name = stream.read(name_len).decode("ascii")
                stream.seek(extra_len, 1)
                offset = stream.tell()
                if offset + compressed > size:
                    break
                if name in self.index:
                    raise ValueError(f"Duplicate stored PNG in interrupted recording: {name}")
                self.index[name] = offset, compressed, crc
                stream.seek(compressed, 1)

    def read(self, name):
        offset, size, crc = self.index[name]
        with self.path.open("rb") as stream:
            stream.seek(offset)
            data = stream.read(size)
        if len(data) != size or zlib.crc32(data) != crc:
            raise ValueError(f"Interrupted PNG failed its original CRC: {name}")
        return data

    def close(self):
        pass


class Episode:
    def __init__(self, path):
        self.path = path
        self.meta = read_json(path / "result.json")
        self.outcome = attempt_status(path)
        self.observations = ledger(path, "observations")
        self.actions = {action["frame_id"]: action for action in ledger(path, "actions")}
        self.controls = {row["action_id"]: row for row in ledger(path, "physics_ctrl")}
        self.transitions = {row["action_id"]: row for row in ledger(path, "transitions")}
        self.events = ledger(path, "events")
        self.captures = ledger(path, "captures")
        self.commands = ledger(path, "command")
        self.observations_by_id = {row["frame_id"]: row for row in self.observations}
        if not self.observations:
            raise ValueError("Attempt has no recorded observations")
        image_path = path / "frames.zip"
        try:
            self.archive = ZipFile(image_path)
        except BadZipFile:
            if self.outcome not in ("INCOMPLETE", "INTERRUPTED"):
                raise
            self.archive = StoredPrefix(image_path)

    def position(self, step):
        if step is None:
            return 0
        for index, observation in enumerate(self.observations):
            if observation["step"] == step:
                return index
        raise ValueError(f"Step {step} has no recorded observation")

    def frame(self, index):
        observation = self.observations[index]
        step = observation["step"]
        action = self.actions.get(observation["frame_id"])
        action_id = action["action_id"] if action else None
        images = [open_image(self.archive, observation[camera]) for camera in CAMERAS]
        captures = [row for row in self.captures if row["step"] <= step]
        commands = [row for row in self.commands if row["step"] <= step]
        capture_masks = [
            any(row["face"] == face and self.observations_by_id.get(row["frame_id"], {}).get("inspect")
                for row in captures)
            for face in (1, 2)
        ]
        for row in captures:
            photo = self.observations_by_id[row["frame_id"]]["inspect"]
            self.archive.read(photo)
        return {
            "observation": observation, "action": action,
            "control": self.controls.get(action_id), "transition": self.transitions.get(action_id),
            "images": images, "captures": captures, "mask": capture_masks, "command": commands[-1] if commands else None,
            "events": [row for row in self.events if row["step"] <= step],
        }


def paths(root):
    for kind in ("raw", "staging"):
        for record in sorted((root / kind).glob("*/*/result.json")):
            yield record.parent


def list_episodes(root):
    for path in paths(root):
        meta = read_json(path / "result.json")
        placement = meta["placement_record"]
        print(f"{path.name}\t{placement['split']}\t{placement['variant']}\t"
              f"{attempt_status(path)}\t{meta.get('ticks', '-') }\t{path.relative_to(root)}")


def format_vector(numbers):
    return "  ".join(f"{number:+.4f}" for number in numbers)


def native_tk():
    import tkinter as tk
    from PIL import ImageTk

    if sys.platform == "win32":
        libraries = Path(sys.base_prefix) / "Library" / "lib"
        for env, name, version, entry in (
            ("TCL_LIBRARY", "tcl", tk.TclVersion, "init.tcl"),
            ("TK_LIBRARY", "tk", tk.TkVersion, "tk.tcl"),
        ):
            candidate = libraries / f"{name}{version}"
            if (candidate / entry).is_file():
                os.environ.setdefault(env, candidate.as_posix())
    return tk, ImageTk


class Player:
    def __init__(self, tk, image_tk, root, episode, start):
        self.tk = tk
        self.image_tk = image_tk
        self.dataset_root = root
        self.episode = episode
        self.index = start
        self.playing = False
        self.timer = None
        self.root = tk.Tk()
        self.root.title("TelePIX G3 | Episode Replay")
        self.root.configure(bg="#101820")
        self.root.minsize(1050, 650)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<KeyPress>", self.key)
        self.foreground = "#e7eef4"
        self.background = "#101820"
        self.heading = "#9ddcf2"
        self.detail_font = ("Consolas", 10)
        header = tk.Frame(self.root, bg=self.background, padx=16, pady=8)
        header.pack(fill="x")
        self.summary = self.label(header, "", size=14, bold=True)
        self.summary.pack(anchor="w")
        self.ids = self.label(header, "", monospace=True)
        self.ids.pack(anchor="w")
        bar = tk.Frame(self.root, bg=self.background, padx=16, pady=8)
        bar.pack(fill="x")
        for text, command in (("P  Play / pause", self.pause), ("N  Next frame", self.next),
                              ("R  Restart replay", self.reset), ("X  Close", self.close),
                              ("Placement distribution", self.plot)):
            tk.Button(bar, text=text, command=command, relief="flat", padx=10,
                      bg="#294052", fg=self.foreground, activebackground="#396078",
                      activeforeground="white").pack(side="left", padx=(0, 8))
        main = tk.Frame(self.root, bg=self.background, padx=16, pady=4)
        main.pack(fill="both", expand=True)
        self.photos = []
        for i, camera in enumerate(("Work camera", "Inspection camera")):
            block = tk.Frame(main, bg="#19252f", padx=8, pady=8)
            block.grid(row=0, column=i, padx=(0, 12), sticky="n")
            self.label(block, camera, bold=True, background="#19252f").pack(anchor="w")
            photo = self.label(block, "", background="#19252f")
            photo.pack()
            self.photos.append(photo)
        detail = tk.Frame(main, bg=self.background)
        detail.grid(row=0, column=2, sticky="nw")
        self.input_text = self.label(detail, "", monospace=True)
        self.input_text.pack(anchor="w")
        self.eval_text = self.label(detail, "", monospace=True)
        self.eval_text.pack(anchor="w", pady=(12, 0))
        self.event_text = self.label(main, "", monospace=True)
        self.event_text.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(12, 0))
        self.draw()

    def label(self, parent, text, *, size=11, monospace=False, bold=False, background=None):
        font = self.detail_font if monospace else ("Segoe UI", size, "bold" if bold else "normal")
        return self.tk.Label(parent, text=text, justify="left", anchor="w", font=font,
                             foreground=self.heading if bold else self.foreground,
                             background=background or self.background)

    def draw(self):
        try:
            self.render(self.episode.frame(self.index))
        except (KeyError, OSError, ValueError, BadZipFile) as error:
            self.playing = False
            self.summary.configure(text="EXPERT  ·  REPLAY  ·  ERROR")
            for photo in self.photos:
                photo.configure(image="")
                photo.image = None
            self.input_text.configure(text=str(error))
            self.eval_text.configure(text="")
            self.event_text.configure(text="")
            print(f"Replay error: {error}", flush=True)

    def render(self, current):
        obs = current["observation"]
        meta = self.episode.meta
        final = self.index == len(self.episode.observations) - 1
        activity = "END" if final else ("PLAYING" if self.playing else "PAUSED")
        fixture = "  ·  TEST_ONLY" if any(part.startswith("TEST_ONLY") for part in self.episode.path.parts) else ""
        self.summary.configure(text=f"EXPERT  ·  REPLAY  ·  {activity}{fixture}    "
                                    f"{obs['phase']}    step {obs['step']}    t={obs['sim_time']:.3f} s")
        self.ids.configure(text=f"Run {meta['run_id']}  |  Episode {meta['episode']}\n"
                                f"Attempt {meta['attempt']}\nFrame {obs['frame_id']}")
        for widget, rgb in zip(self.photos, current["images"], strict=True):
            widget.image = self.image_tk.PhotoImage(Image.fromarray(rgb))
            widget.configure(image=widget.image)
        lines = ["Recorded observation (rad, rad/s, m)", "q    " + format_vector(obs["q"]),
                 "q̇    " + format_vector(obs["velocity"]), f"gap {obs['gap']:.5f} m", ""]
        action = current["action"]
        if action is None:
            lines += ["Terminal observation", "No action recorded at this step"]
        else:
            lines += ["Applied expert command", action["action_id"],
                      "q*   " + format_vector(action["action"][:6]),
                      f"closure {action['action'][6]:.4f}",
                      "ctrl before " + format_vector(action["ctrl_before"][:6]),
                      f"gripper ctrl before {action['ctrl_before'][-1]:.3f}"]
            control = current["control"]
            if control and control["controls"]:
                after = control["controls"][-1]
                lines += ["ctrl after  " + format_vector(after[:6]),
                          f"gripper ctrl after {after[-1]:.3f}"]
            transition = current["transition"]
            if transition:
                lines.append(f"Physics substeps {transition['applied_steps']}/25"
                             + ("  INCOMPLETE" if transition.get("incomplete") else ""))
        lines += ["", f"B capture mask {current['mask']}", "B model status NOT_IMPLEMENTED"]
        lines += [capture["capture_id"] for capture in current["captures"]]
        command = current["command"]
        if command:
            lines.append(f"Sort goal {command['goal']} requested at step {command['step']}")
        else:
            lines.append("Sort goal pending handoff")
        self.input_text.configure(text="\n".join(lines))
        variant = meta["placement_record"]["variant"]
        target = f"D{variant}" if variant else "Normal"
        self.eval_text.configure(text=f"Evaluation only\nPart {target}"
                                 + (f"\nOutcome {self.episode.outcome}\n{meta.get('error', '')}" if final else ""))
        events = [f"{row['step']:>5}  {row['phase']:<10}  {row['event']}" for row in current["events"][-8:]]
        self.event_text.configure(text="Recorded events\n" + "\n".join(events))

    def cancel(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None

    def tick(self):
        self.timer = None
        if not self.playing:
            return
        self.next(manual=False)
        if self.playing:
            self.timer = self.root.after(50, self.tick)

    def pause(self):
        self.cancel()
        if self.index < len(self.episode.observations) - 1:
            self.playing = not self.playing
        self.draw()
        if self.playing:
            self.timer = self.root.after(50, self.tick)

    def next(self, manual=True):
        if manual:
            self.cancel()
            self.playing = False
        self.index = min(self.index + 1, len(self.episode.observations) - 1)
        if self.index == len(self.episode.observations) - 1:
            self.playing = False
        self.draw()

    def reset(self):
        self.cancel()
        self.playing = False
        self.index = 0
        self.draw()

    def key(self, event):
        command = {"p": self.pause, "n": self.next, "r": self.reset, "x": self.close}.get(event.keysym.lower())
        if command:
            command()
            return "break"
        return None

    def close(self):
        self.cancel()
        self.episode.archive.close()
        self.root.destroy()

    def plot(self):
        tk = self.tk
        window = tk.Toplevel(self.root)
        window.title("G3 | Development placement coverage")
        window.configure(bg=self.background)
        canvas = tk.Canvas(window, width=500, height=440, bg="#19252f", highlightthickness=0)
        canvas.grid(row=0, column=0, padx=12, pady=12)
        label = self.label(window, "", monospace=True)
        label.grid(row=0, column=1, sticky="nw", padx=12, pady=12)
        try:
            rows = [row for block in COLLECT_BLOCKS for row in load_placements(self.dataset_root, block)]
        except (FileNotFoundError, ValueError) as error:
            label.configure(text=f"Development placement index unavailable\n{error}")
            return
        canvas.create_rectangle(46, 30, 469, 398, outline="#81919e")
        canvas.create_text(250, 425, text="Initial X (450 to 650 mm)", fill=self.foreground)
        canvas.create_text(12, 220, text="Y (mm)", angle=90, fill=self.foreground)
        canvas.create_text(25, 32, text="120", fill=self.foreground)
        canvas.create_text(23, 396, text="-120", fill=self.foreground)
        colors = {"pilot": "#c2a8fc", "train": "#64c9e8", "val": "#f9c97a"}
        failures = Counter()
        counts = Counter()
        for row in rows:
            x = 46 + (row["x_mm"] - 450) * 423 / 200
            y = 398 - (row["y_mm"] + 120) * 368 / 240
            attempts = attempts_for(self.dataset_root, row)
            status = attempt_status(attempts[-1]) if attempts else "NOT_RUN"
            color = colors[row["split"]] if status == "DONE" else (
                "#f98d82" if status == "FAIL" else "#8796a4")
            canvas.create_oval(x - 2, y - 2, x + 2, y + 2, fill=color, outline="")
            cell = row["split"], row["yaw_bin"]
            counts[cell] += 1
            failures[cell] += int(status == "FAIL")
        text = ["Pilot: violet   Train: cyan   Validation: gold",
                "Physical failure: red    Unfinished: grey", "",
                "Yaw magnitude       planned     physical fails"]
        for split in ("pilot", "train", "val"):
            for yaw, caption in (("low", "0 to 5°"), ("middle", ">5 to 10°"), ("high", ">10°")):
                key = split, yaw
                text.append(f"{split:>5}  {caption:>10}  {counts[key]:>7}  {failures[key]:>13}")
        label.configure(text="\n".join(text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--list", action="store_true")
    operation.add_argument("--attempt")
    parser.add_argument("--step", type=int)
    parser.add_argument("--probe", action="store_true", help="Print verified stored frame and timing data")
    parser.add_argument("--smoke", action="store_true", help="Open, render and close the native replay window")
    args = parser.parse_args()
    try:
        if args.list:
            list_episodes(args.root)
            return 0
        indices = [path for path in paths(args.root) if path.name == args.attempt]
        if len(indices) != 1:
            raise ValueError("Attempt ID is absent or ambiguous for this data root")
        episode = Episode(indices[0])
        start = episode.position(args.step)
        if args.probe:
            try:
                state = episode.frame(start)
                images = state.pop("images")
                import hashlib

                print(json.dumps({"policy_mode": "EXPERT", "source": "REPLAY", "outcome": episode.outcome,
                                  "frame_shapes": [list(image.shape) for image in images],
                                  "pixel_sha256": [hashlib.sha256(image.tobytes()).hexdigest() for image in images],
                                  **state}))
            finally:
                episode.archive.close()
        else:
            tk, ImageTk = native_tk()
            player = Player(tk, ImageTk, args.root, episode, start)
            if args.smoke:
                try:
                    player.root.update()
                    if not all(photo.image is not None for photo in player.photos):
                        raise ValueError("Native replay did not display both recorded frames")
                    print(json.dumps({"tcl_library": player.root.tk.eval("info library"),
                                      "tk_library": player.root.tk.eval("set tk_library"),
                                      "visible": bool(player.root.winfo_viewable()),
                                      "images": len(player.photos),
                                      "frame": episode.observations[start]["frame_id"]}))
                finally:
                    player.close()
            else:
                player.root.mainloop()
        return 0
    except (OSError, KeyError, ValueError, BadZipFile) as error:
        parser.exit(1, f"REPLAY ERROR: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
