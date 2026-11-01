import argparse
import math
from datetime import datetime
from pathlib import Path

import run_experiment
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1280, 720
MAP_WIDTH = 922
BACKGROUND = "#F3F7F8"
INK = "#18353C"
TEAL = "#007F73"
MUTED = "#587078"
ROBOT_COLORS = (
    "#007F73",
    "#D0603C",
    "#7858B5",
    "#247EB0",
    "#BC4170",
    "#697C20",
    "#92552D",
    "#397264",
    "#5B64AF",
    "#AA681B",
)


def font(size):
    for name in ("C:/Windows/Fonts/segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


class DemoRecorder:
    def __init__(self, output_dir, label, seed, sample_every, fps):
        self.output_dir = output_dir
        self.label = label
        self.seed = seed
        self.sample_every = sample_every
        self.fps = fps
        self.steps = 0
        self.frames = []
        self.base: Image.Image | None = None
        self.points = {}
        self.last_env = None
        self.last_metrics = None
        self.fonts = {size: font(size) for size in (11, 13, 15, 18, 25, 38)}

    def prepare_map(self, env) -> Image.Image:
        base = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
        draw = ImageDraw.Draw(base)
        draw.text(
            (24, 16), "CareRobotics | seeded policy evaluation", font=self.fonts[25], fill=INK
        )
        draw.text((24, 51), self.label, font=self.fonts[15], fill=MUTED)
        floors = sorted({node.floor for node in env.graph_state.nodes})
        columns = min(5, len(floors))
        rows = math.ceil(len(floors) / columns)
        card_width = (MAP_WIDTH - 36) / columns
        card_height = 550 / rows
        for index, floor in enumerate(floors):
            left = 18 + index % columns * card_width
            top = 91 + index // columns * card_height
            right, bottom = left + card_width - 10, top + card_height - 10
            draw.rounded_rectangle((left, top, right, bottom), radius=9, fill="white")
            draw.text((left + 10, top + 7), f"Floor {floor:02d}", font=self.fonts[13], fill=INK)
            nodes = [node for node in env.graph_state.nodes if node.floor == floor]
            min_x, max_x = min(n.center_x for n in nodes), max(n.center_x for n in nodes)
            min_y, max_y = min(n.center_y for n in nodes), max(n.center_y for n in nodes)
            for node in nodes:
                x = left + 15 + (node.center_x - min_x) / max(max_x - min_x, 1) * (card_width - 50)
                y = (
                    bottom
                    - 18
                    - (node.center_y - min_y) / max(max_y - min_y, 1) * (card_height - 66)
                )
                self.points[node.node_id] = (x, y)
        by_id = {node.node_id: node for node in env.graph_state.nodes}
        for edge in env.graph_state.edges:
            if by_id[edge.from_node].floor == by_id[edge.to_node].floor:
                draw.line((self.points[edge.from_node], self.points[edge.to_node]), fill="#CEDCDF")
        for node in env.graph_state.nodes:
            x, y = self.points[node.node_id]
            color = {"storage": "#247EB0", "hub": "#65AC80", "recovery": "#DEAF57"}.get(
                node.node_type, "#BCCBD0"
            )
            radius = 4 if node.node_type in ("storage", "hub", "recovery") else 2
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
        draw.text(
            (24, 652),
            "Gold: supply points   Blue: stores   Green: hubs   Numbered circles: robots",
            font=self.fonts[13],
            fill=MUTED,
        )
        draw.text(
            (24, 677),
            "Floor schematic; cross-floor links use lifts. Synthetic hospital simulation.",
            font=self.fonts[13],
            fill=MUTED,
        )
        return base

    def robot_position(self, env, robot):
        telemetry = robot.telemetry
        if telemetry is None:
            return None
        if telemetry.current_edge_index is not None:
            edge = env.graph_state.edges[telemetry.current_edge_index]
            start, end = self.points[edge.from_node], self.points[edge.to_node]
            progress = max(0.0, min(float(telemetry.edge_progress), 1.0))
            if edge.is_lift():
                return start if progress < 0.5 else end
            return tuple(a + (b - a) * progress for a, b in zip(start, end))
        if telemetry.current_node_index is not None:
            node = env.graph_state.nodes[telemetry.current_node_index]
            return self.points[node.node_id]
        return None

    def draw_frame(self, env, metrics):
        if self.base is None:
            self.base = self.prepare_map(env)
        frame = self.base.copy()
        draw = ImageDraw.Draw(frame)
        summary = metrics.summary(env)
        draw.rounded_rectangle((MAP_WIDTH, 16, WIDTH - 18, HEIGHT - 18), radius=12, fill="white")
        x = MAP_WIDTH + 18
        draw.text(
            (x, 32),
            f"Seed {self.seed}  |  {env.current_time / 3600:.2f} simulated hours",
            font=self.fonts[15],
            fill=MUTED,
        )
        for y, key, title, color in (
            (72, "completed", "Completed deliveries", INK),
            (155, "completed_on_time", "On time (original deadline)", TEAL),
            (238, "completed_late", "Completed late", "#B14B3C"),
        ):
            draw.text((x, y), str(summary[key]), font=self.fonts[38], fill=color)
            draw.text((x, y + 47), title, font=self.fonts[15], fill=MUTED)
        rate = summary["on_time_rate"]
        rate_text = f"{rate:.0%}" if rate is not None else "N/A"
        draw.text((x, 329), f"On time among completed: {rate_text}", font=self.fonts[15], fill=INK)
        draw.text(
            (x, 358),
            f"Unfinished: {summary['total_unfinished']}  |  Overdue: {summary['overdue_unfinished']}",
            font=self.fonts[15],
            fill=INK,
        )
        draw.text(
            (x, 388),
            f"Deliveries/hour: {summary['throughput_per_hour']:.2f}",
            font=self.fonts[15],
            fill=INK,
        )
        draw.text(
            (x, 422), "Robot / current leg / queue / battery", font=self.fonts[13], fill=MUTED
        )
        for index, robot in enumerate(env.robots):
            color = ROBOT_COLORS[index % len(ROBOT_COLORS)]
            position = self.robot_position(env, robot)
            if position is not None:
                px, py = position
                draw.ellipse((px - 9, py - 9, px + 9, py + 9), fill=color, outline="white", width=2)
                draw.text(
                    (px, py), str(robot.robot_id), anchor="mm", font=self.fonts[11], fill="white"
                )
            task = robot.current_task
            leg = task.leg_type if task is not None else "idle"
            queued = len(robot.task_queue) + len(robot.overflow_queue)
            battery = robot.telemetry.battery_level if robot.telemetry is not None else 0
            text = f"R{robot.robot_id}   {leg:<7}   Q{queued}   {battery:.0%}"
            draw.text((x, 449 + index * 20), text, font=self.fonts[13], fill=color)
        return frame

    def record(self, env, metrics):
        self.last_env, self.last_metrics = env, metrics
        self.steps += 1
        if self.steps == 1 or self.steps % self.sample_every == 0:
            self.frames.append(self.draw_frame(env, metrics).quantize(colors=128))

    def save(self):
        if not self.frames:
            return
        final = self.draw_frame(self.last_env, self.last_metrics)
        final.save(self.output_dir / "demo_final.png")
        if self.steps % self.sample_every:
            self.frames.append(final.quantize(colors=128))
        self.frames[0].save(
            self.output_dir / "demo.gif",
            save_all=True,
            append_images=self.frames[1:],
            duration=round(1000 / self.fps),
            loop=0,
            disposal=2,
        )
        print(f"Recorded {len(self.frames)} frames: {self.output_dir / 'demo.gif'}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Record a seeded evaluation as a GIF, with delivery metrics and a floor schematic."
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/royal_london_inspired_large.json")
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--baseline", action="store_true", help="Record FIFO + nearest robot instead"
    )
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--eval-steps", type=int, default=512, help="Each step is 10 simulated seconds"
    )
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--sample-every", type=int, default=2)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/demos") / datetime.now().strftime("%Y%m%d_%H%M%S"),
    )
    args = parser.parse_args()
    if args.eval_steps <= 0 or args.sample_every <= 0 or not 1 <= args.fps <= 50:
        parser.error("Steps and sampling interval must be positive; FPS must be between 1 and 50")
    if not args.baseline and args.checkpoint is None:
        parser.error("Pass --checkpoint for a policy demo, or --baseline")
    if args.baseline and args.checkpoint is not None:
        parser.error("A baseline demo does not take a policy checkpoint")
    if math.ceil(args.eval_steps / args.sample_every) > 600:
        parser.error("Increase --sample-every to keep the recording below 600 frames")
    mode = "baseline" if args.baseline else "policy"
    label = "FIFO + nearest robot" if args.baseline else f"Saved controller: {args.checkpoint.name}"
    recorder = DemoRecorder(args.output_dir, label, args.seed, args.sample_every, args.fps)
    arguments = [
        mode,
        "--config",
        str(args.config),
        "--output-dir",
        str(args.output_dir),
        "--seed",
        str(args.seed),
        "--eval-steps",
        str(args.eval_steps),
        "--hidden-dim",
        str(args.hidden_dim),
        "--device",
        "cpu",
        "--cpu-threads",
        "1",
        "--disable-optional-transformers",
    ]
    if args.checkpoint is not None:
        arguments += ["--checkpoint", str(args.checkpoint)]
    run_experiment.main(arguments, on_step=recorder.record)
    recorder.save()


if __name__ == "__main__":
    main()
