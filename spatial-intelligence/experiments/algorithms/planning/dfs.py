from algorithms.planning.planner import Planner
from algorithms.planning.search_result import SearchResult

class DFS(Planner):

    def plan(self, grid, start_coords, goal_coords):
        stack = [(start_coords, None)]
        visited = set()
        came_from = {}

        # Search instrumentation
        expanded = []
        frontier_insertions = 1
        peak_frontier_size = 1
        path = []

        while stack:
            current_coords, parent = stack.pop()

            if current_coords in visited:
                continue

            visited.add(current_coords)
            came_from[current_coords] = parent

            if current_coords == goal_coords:
                path = self._reconstruct_path(
                    came_from, goal_coords
                )
                break

            expanded.append(current_coords)

            for neighbor in reversed(
                list(grid.get_neighbors(current_coords))
            ):
                if neighbor not in visited:
                    stack.append((neighbor, current_coords))

                    frontier_insertions += 1

            peak_frontier_size = max(
                peak_frontier_size, len(stack)
            )

        return SearchResult(
            path=path,
            discovered=visited,
            expanded=expanded,
            frontier_insertions=frontier_insertions,
            peak_frontier_size=peak_frontier_size
        )