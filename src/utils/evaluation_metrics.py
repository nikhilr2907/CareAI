import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np


def unfinished_tasks(env):
    """Deduplicate pickup/dropoff legs into delivery requests."""
    pending = {task.task_id for task in env.pending_tasks}
    queued = {
        task.task_id for robot in env.robots for task in robot.task_queue + robot.overflow_queue
    }
    manual = {task.task_id for task in env.emergency_tasks}
    completed = {task.task_id for task in env.completed_tasks}
    return pending - completed, queued - completed, (pending | queued | manual) - completed


class EvaluationMetrics:
    """Collect delivery outcomes independently of the shaped training reward."""

    def __init__(self, env, output_dir=None):
        self.tasks = {}
        self.completed = set()
        self.assigned = set()
        self.assignment_count = 0
        self.robot_seconds: Counter[str] = Counter()
        self.stockout_sku_hours = 0.0
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.robot_file = None
        self.robot_writer = None
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.robot_file = (self.output_dir / "robot_states.csv").open("w", newline="")
            fields = ("sim_time_s", "dt_s", "robot_id", "state", "battery_fraction", "node", "edge")
            self.robot_writer = csv.DictWriter(self.robot_file, fieldnames=fields)
            self.robot_writer.writeheader()
        self.observe(env)

    def observe(self, env):
        tasks = list(env.pending_tasks) + list(env.completed_tasks) + list(env.emergency_tasks)
        for robot in env.robots:
            tasks.extend(robot.task_queue + robot.overflow_queue)
        for task in tasks:
            self.tasks.setdefault(
                task.task_id,
                {
                    "task_id": task.task_id,
                    "arrival_time_s": task.arrival_time,
                    "deadline_s": task.original_deadline,
                    "sku_id": task.sku_id,
                    "destination": task.demand_location_index,
                    "completed_time_s": None,
                    "latency_s": None,
                    "on_time": None,
                },
            )

    def record_assignment(self, task):
        self.assignment_count += 1
        self.assigned.add(task.task_id)

    def record_step(self, env, dt):
        self.observe(env)
        self.stockout_sku_hours += env.episode_stockouts * dt / 3600.0
        for task in env.completed_tasks:
            if task.task_id in self.completed:
                continue
            self.completed.add(task.task_id)
            row = self.tasks[task.task_id]
            row["completed_time_s"] = env.current_time
            row["latency_s"] = env.current_time - row["arrival_time_s"]
            deadline = row["deadline_s"]
            row["on_time"] = env.current_time <= deadline if deadline is not None else None
        for robot, simulator in zip(env.robots, env.robot_simulators):
            if robot.robot_id in env._offline_robots:
                state = "offline"
            elif simulator.is_charging:
                state = "charging"
            elif (
                simulator.current_edge_index is not None
                and env.graph_state.edges[simulator.current_edge_index].is_lift()
            ):
                state = "lift"
            elif simulator.velocity_ms > 0.01:
                state = "moving"
            elif robot.task_queue or robot.overflow_queue:
                state = "waiting"
            else:
                state = "idle"
            self.robot_seconds[state] += dt
            if self.robot_writer:
                self.robot_writer.writerow(
                    dict(
                        sim_time_s=env.current_time,
                        dt_s=dt,
                        robot_id=robot.robot_id,
                        state=state,
                        battery_fraction=simulator.battery_level,
                        node=simulator.current_node_index,
                        edge=simulator.current_edge_index,
                    )
                )

    def summary(self, env):
        self.observe(env)
        delivered = [self.tasks[index] for index in self.completed]
        latencies = [row["latency_s"] for row in delivered]
        on_time = sum(row["on_time"] is True for row in delivered)
        late = sum(row["on_time"] is False for row in delivered)
        pending, queued, unfinished = unfinished_tasks(env)
        hours = env.current_time / 3600.0
        robot_time = sum(self.robot_seconds.values())
        overdue = sum(
            index in unfinished
            and row["deadline_s"] is not None
            and row["deadline_s"] < env.current_time
            for index, row in self.tasks.items()
        )
        return {
            "assignments": self.assignment_count,
            "assigned_total": self.assignment_count,
            "unique_assigned_tasks": len(self.assigned),
            "generated_tasks": len(self.tasks),
            "completed": len(delivered),
            "completed_on_time": on_time,
            "completed_late": late,
            "on_time_rate": on_time / (on_time + late) if on_time + late else None,
            "completion_rate": len(delivered) / len(self.tasks) if self.tasks else None,
            "throughput_per_hour": len(delivered) / hours if hours else None,
            "latency_mean_min": float(np.mean(latencies)) / 60 if latencies else None,
            "latency_p90_min": float(np.percentile(latencies, 90)) / 60 if latencies else None,
            "pending": len(pending),
            "unassigned_tasks": len(pending),
            "queued_tasks": len(queued),
            "total_unfinished": len(unfinished),
            "overdue_unfinished": overdue,
            "stockout_sku_hours": self.stockout_sku_hours,
            "rescues": env.episode_rescues,
            "sim_hours": hours,
            **{
                f"{state}_fraction": self.robot_seconds[state] / robot_time if robot_time else None
                for state in ("idle", "moving", "waiting", "lift", "charging", "offline")
            },
        }

    def close(self):
        if self.robot_file:
            self.robot_file.close()
        if self.output_dir:
            fields = (
                "task_id",
                "arrival_time_s",
                "deadline_s",
                "sku_id",
                "destination",
                "completed_time_s",
                "latency_s",
                "on_time",
            )
            with (self.output_dir / "tasks.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(self.tasks.values())


def append_training_metrics(path, row):
    """Write finite per-iteration values without recycling stale optimizer losses."""
    path = Path(path)
    new = not path.exists()
    clean = {
        key: value if not isinstance(value, float) or math.isfinite(value) else None
        for key, value in row.items()
    }
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=clean)
        if new:
            writer.writeheader()
        writer.writerow(clean)
