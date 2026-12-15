from time import perf_counter

def run_planner(planner, grid, start_coords, goal_coords):
    start_time = perf_counter()

    result = planner.plan(
        grid, start_coords, goal_coords
    )

    end_time = perf_counter()

    runtime_ms = (end_time - start_time) * 1000

    return result, runtime_ms

"""
- Success: Whether the goal was reached
- Path length: Number of movements required
- Path cost: Total cost of traversing the path
- Path efficiency: Returned path length relative to the optimal path
- Nodes discovered: Unique nodes admitted to the search tree
- Nodes expanded: Nodes whose neighbors were examined
- Frontier insertions: Total number of entries added to the stack or queue
- Peak frontier size: Maximum number of pending frontier entries
- Execution time: Time taken to calculate the result
"""
def calculate_metrics(
    result,
    runtime_ms,
    optimal_steps=None,
    edge_cost=None
):
    success = bool(result.path)

    path_length = (
        len(result.path) - 1 if success else None
    )

    path_cost = None
    path_efficiency = None

    if success:
        if edge_cost is None:
            path_cost = path_length
        else:
            path_cost = sum(
                edge_cost(a, b)
                for a, b in zip(
                    result.path[:-1],
                    result.path[1:]
                )
            )

        if optimal_steps is not None:
            if path_length == 0:
                path_efficiency = 100.0
            else:
                path_efficiency = (
                    optimal_steps / path_length
                ) * 100

    return {
        "success": success,
        "path_length": path_length,
        "path_cost": path_cost,
        "path_efficiency": path_efficiency,
        "nodes_discovered": len(result.discovered),
        "nodes_expanded": len(result.expanded),
        "frontier_insertions": result.frontier_insertions,
        "peak_frontier_size": result.peak_frontier_size,
        "runtime_ms": runtime_ms
    }