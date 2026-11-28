import heapq
from typing import List, Optional, Tuple

import numpy as np


def _is_valid_edge_index(edge_idx: Optional[int], graph_state) -> bool:
    """Check if edge index is valid (not None and within bounds)."""
    return edge_idx is not None and 0 <= edge_idx < len(graph_state.edges)


def build_robot_adjacency(graph_state) -> dict[int, set[int]]:
    """Directed adjacency using the same rules dijkstra_shortest_path routes robots with."""
    node_id_to_idx = {node.node_id: idx for idx, node in enumerate(graph_state.nodes)}
    adjacency: dict[int, set[int]] = {i: set() for i in range(len(graph_state.nodes))}
    for edge in graph_state.edges:
        if not edge.is_robot_accessible():
            continue
        from_idx = node_id_to_idx.get(edge.from_node)
        to_idx = node_id_to_idx.get(edge.to_node)
        if from_idx is None or to_idx is None:
            continue
        adjacency[from_idx].add(to_idx)
        if edge.bidirectional:
            adjacency[to_idx].add(from_idx)
    return adjacency


def find_unreachable_pairs(graph_state) -> list[tuple[int, int]]:
    """Every (i, j) where a robot-accessible directed path from i to j does not exist."""
    adjacency = build_robot_adjacency(graph_state)
    num_nodes = len(graph_state.nodes)
    unreachable = []
    for start in range(num_nodes):
        seen = {start}
        frontier = [start]
        while frontier:
            node = frontier.pop()
            for neighbor in adjacency[node]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    frontier.append(neighbor)
        for goal in range(num_nodes):
            if goal not in seen:
                unreachable.append((start, goal))
    return unreachable


def validate_connectivity(graph_state) -> None:
    """Raise if any node can't reach any other under the robot-accessible, directed graph."""
    unreachable = find_unreachable_pairs(graph_state)
    if unreachable:
        raise ValueError(
            f"Graph has {len(unreachable)} unreachable (start, goal) node pairs: {unreachable[:10]}"
        )


def _build_weighted_adjacency(graph_state, num_nodes, edge_cost_manager=None, all_robots=None):
    """Build current directed robot-accessible edge weights."""
    learned_costs = None
    if edge_cost_manager is not None:
        features = edge_cost_manager.build_edge_features(graph_state, all_robots)
        learned_costs = edge_cost_manager.predict_edge_costs(features)
    node_indices = {node.node_id: index for index, node in enumerate(graph_state.nodes)}
    adjacency: dict[int, list[tuple[int, float]]] = {i: [] for i in range(num_nodes)}
    for edge_idx, edge in enumerate(graph_state.edges):
        if not edge.is_robot_accessible():
            continue
        from_idx = node_indices.get(edge.from_node)
        to_idx = node_indices.get(edge.to_node)
        if from_idx is not None and to_idx is not None:
            weight = (
                float(learned_costs[edge_idx]) if learned_costs is not None else edge.current_weight
            )
            adjacency[from_idx].append((to_idx, weight))
            if edge.bidirectional:
                adjacency[to_idx].append((from_idx, weight))
    return adjacency


def dijkstra_shortest_path(
    start_node_idx: int,
    goal_node_idx: int,
    graph_state,
    num_nodes: int = 10,
    edge_cost_manager=None,
    all_robots=None,
) -> Tuple[List[int], float]:
    """Find shortest path using Dijkstra's algorithm."""
    if start_node_idx == goal_node_idx:
        return [start_node_idx], 0.0

    # Callers often rely on the default; never size the tables below the actual graph.
    num_nodes = max(num_nodes, len(graph_state.nodes))

    adjacency = _build_weighted_adjacency(graph_state, num_nodes, edge_cost_manager, all_robots)

    distances = {i: float("inf") for i in range(num_nodes)}
    distances[start_node_idx] = 0.0
    previous: dict[int, int | None] = {i: None for i in range(num_nodes)}

    pq = [(0.0, start_node_idx)]

    while pq:
        current_dist, current_node = heapq.heappop(pq)

        if current_node == goal_node_idx:
            break

        if current_dist > distances[current_node]:
            continue

        for neighbor, weight in adjacency[current_node]:
            distance = current_dist + weight

            if distance < distances[neighbor]:
                distances[neighbor] = distance
                previous[neighbor] = current_node
                heapq.heappush(pq, (distance, neighbor))

    # Reconstruct path
    if distances[goal_node_idx] == float("inf"):
        # No path found, return direct estimate
        from_node = graph_state.nodes[start_node_idx]
        to_node = graph_state.nodes[goal_node_idx]
        euclidean_dist = np.sqrt((from_node.x - to_node.x) ** 2 + (from_node.y - to_node.y) ** 2)
        return [start_node_idx, goal_node_idx], euclidean_dist

    path = []
    current: int | None = goal_node_idx
    while current is not None:
        path.append(current)
        current = previous[current]
    path.reverse()

    return path, distances[goal_node_idx]


# REGION-BASED POSITION MAPPING
# These functions map continuous (x, y) positions to graph nodes/edges


def get_current_node_index(robot_x: float, robot_y: float, graph_state) -> Optional[int]:
    """Determine which node region contains the robot."""
    for idx, node in enumerate(graph_state.nodes):
        if node.contains_point(robot_x, robot_y):
            return idx
    return None  # Robot is in corridor (between regions)


def get_current_edge_index(
    robot_x: float, robot_y: float, graph_state, tolerance: float = 1.0
) -> Optional[int]:
    """Find which edge (corridor) the robot is on (if not in a node)."""
    for idx, edge in enumerate(graph_state.edges):
        if edge.is_point_on_corridor(robot_x, robot_y, tolerance):
            return idx
    return None  # Robot is in unmapped space


def compute_edge_progress(robot_x: float, robot_y: float, graph_state, edge_index: int) -> float:
    """Calculate how far along an edge the robot is (0.0 = entry, 1.0 = exit)."""
    if edge_index is None or edge_index < 0 or edge_index >= len(graph_state.edges):
        return 0.0

    edge = graph_state.edges[edge_index]
    return edge.compute_progress(robot_x, robot_y)


def estimate_travel_distance(robot, target_node_idx: int, graph_state) -> float:
    """Estimate distance robot must travel to reach target node."""
    if robot.current_node_index is not None:
        # Robot is in a node - use graph shortest path
        path, distance = dijkstra_shortest_path(
            robot.current_node_index, target_node_idx, graph_state
        )
        return distance

    elif robot.telemetry and _is_valid_edge_index(robot.telemetry.current_edge_index, graph_state):
        # Robot is on edge - compute remaining distance on current edge + path from edge end
        edge_idx = robot.telemetry.current_edge_index
        edge = graph_state.edges[edge_idx]

        # Remaining distance on current edge
        remaining_on_edge = (1.0 - robot.telemetry.edge_progress) * edge.distance_m

        # Find which node this edge leads to (closer to target)
        from_node_idx = get_node_index_by_id(edge.from_node, graph_state)
        to_node_idx = get_node_index_by_id(edge.to_node, graph_state)

        if from_node_idx is None or to_node_idx is None:
            raise ValueError("Corridor endpoints are not present in the graph")

        # Get distances from both ends of edge to target
        _, dist_from_end = dijkstra_shortest_path(to_node_idx, target_node_idx, graph_state)
        _, dist_from_start = dijkstra_shortest_path(from_node_idx, target_node_idx, graph_state)

        # Choose the direction that gets closer to target
        if dist_from_end < dist_from_start:
            # Continue forward on edge
            return remaining_on_edge + dist_from_end
        else:
            # Turn back
            distance_back = robot.telemetry.edge_progress * edge.distance_m
            return distance_back + dist_from_start

    else:
        # Robot position unknown - use Euclidean as fallback
        robot_x, robot_y = robot.current_position
        target_node = graph_state.nodes[target_node_idx]
        return np.sqrt(
            (target_node.center_x - robot_x) ** 2 + (target_node.center_y - robot_y) ** 2
        )


def estimate_energy_distances(
    robot, target_node_indices: List[int], graph_state, *, current_target_node=None
) -> List[float]:
    """Shortest directed propulsion metres, using the simulator target for mid-edge travel."""
    if not target_node_indices:
        return []
    node_indices = {node.node_id: idx for idx, node in enumerate(graph_state.nodes)}
    adjacency: dict[int, list[tuple[int, float]]] = {idx: [] for idx in node_indices.values()}
    for edge in graph_state.edges:
        if not edge.is_robot_accessible():
            continue
        start = node_indices.get(edge.from_node)
        end = node_indices.get(edge.to_node)
        if start is None or end is None:
            continue
        distance = 0.0 if edge.is_lift() else edge.distance_m
        adjacency[start].append((end, distance))
        if edge.bidirectional:
            adjacency[end].append((start, distance))

    start = robot.current_node_index
    remaining = 0.0
    telemetry = robot.telemetry
    if telemetry and _is_valid_edge_index(telemetry.current_edge_index, graph_state):
        edge = graph_state.edges[telemetry.current_edge_index]
        from_idx = node_indices.get(edge.from_node)
        to_idx = node_indices.get(edge.to_node)
        if from_idx is None or to_idx is None:
            raise ValueError("Corridor endpoints are not present in the graph")
        target = current_target_node
        if target is None:
            path = getattr(robot, "planned_path", []) or []
            remaining_path = getattr(telemetry, "remaining_path", []) or []
            # Match the queued suffix to locate the immediate target in the full path.
            if remaining_path and len(path) > len(remaining_path):
                if path[-len(remaining_path) :] == remaining_path:
                    target = path[-len(remaining_path) - 1]
            if target is None and not remaining_path:
                target = getattr(robot, "target_node_index", None)
            if target not in (from_idx, to_idx):
                directions = [
                    end
                    for begin, end in zip(path, path[1:])
                    if (begin, end) in ((from_idx, to_idx), (to_idx, from_idx))
                ]
                target = directions[0] if len(directions) == 1 else None
        if not edge.bidirectional:
            target = to_idx
        if target not in (from_idx, to_idx):
            return [float("inf")] * len(target_node_indices)
        start = target
        remaining = (
            0.0
            if edge.is_lift()
            else (1.0 - min(1.0, max(0.0, telemetry.edge_progress))) * edge.distance_m
        )
    if start is None:
        return [float("inf")] * len(target_node_indices)

    distances = {idx: float("inf") for idx in adjacency}
    distances[start] = remaining
    queue = [(remaining, start)]
    while queue:
        distance, node = heapq.heappop(queue)
        if distance > distances[node]:
            continue
        for neighbor, length in adjacency[node]:
            candidate = distance + length
            if candidate < distances[neighbor]:
                distances[neighbor] = candidate
                heapq.heappush(queue, (candidate, neighbor))
    return [distances[target] for target in target_node_indices]


def get_node_index_by_id(node_id: str, graph_state) -> Optional[int]:
    """Get node index from node ID."""
    for idx, node in enumerate(graph_state.nodes):
        if node.node_id == node_id:
            return idx
    return None
