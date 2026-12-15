from abc import ABC, abstractmethod

class Planner(ABC):
    @staticmethod
    def actions(action):
        return {
            0: (0, 1),   # Up
            1: (0, -1),  # Down
            2: (-1, 0),  # Left
            3: (1, 0)    # Right
        }[action]

    @abstractmethod
    def plan(self, grid, start_coords, goal_coords):
        pass

    def _reconstruct_path(self, came_from, current_coords):
        path = []
        while current_coords is not None:
            path.append(current_coords)
            current_coords = came_from[current_coords]

        path.reverse()
        return path