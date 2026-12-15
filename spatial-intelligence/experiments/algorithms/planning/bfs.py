from collections import deque

from algorithms.planning.planner import Planner
from algorithms.planning.search_result import SearchResult

class BFS(Planner):

    def plan(self, grid, start_coords, goal_coords):
        queue = deque([start_coords])
        visited = {start_coords}
        came_from = {start_coords: None}

        # Search instrumentation
        expanded = []
        frontier_insertions = 1
        peak_frontier_size = 1
        path = []
        
        while queue:
            current_coords = queue.popleft()
            
            if current_coords == goal_coords:
                path = self._reconstruct_path(came_from, goal_coords)
                break
            
            expanded.append(current_coords)

            for neighbor in grid.get_neighbors(current_coords):
                if neighbor not in visited:
                    visited.add(neighbor)
                    came_from[neighbor] = current_coords
                    queue.append(neighbor)

                    frontier_insertions += 1

            peak_frontier_size = max(peak_frontier_size, len(queue))

        return SearchResult(
            path=path,
            discovered=visited,
            expanded=expanded,
            frontier_insertions=frontier_insertions,
            peak_frontier_size=peak_frontier_size
        )
    