from dataclasses import dataclass
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

@dataclass
class Cell:
    x: int
    y: int
    is_obstacle: bool = False
    cost: float = 1.0 #for weighted pathfinding

    def __str__(self):
        return f"Cell ({self.x}, {self.y}), Obstacle: {self.is_obstacle}, Cost: {self.cost}"

class Grid:
    DIRECTIONS = {
        0: (0, 1),   # Up
        1: (0, -1),  # Down
        2: (-1, 0),  # Left
        3: (1, 0)    # Right
    }
    
    def __init__(self, width, height, obstacles=(), costs=None, default_cost=1.0):
        if default_cost <= 0:
            raise ValueError("Default cost must be positive")
    
        self.width = width
        self.height = height
        
        self.cells = {
            (x,y): Cell(x, y, cost=default_cost) 
            for x in range(width) 
            for y in range(height)
        }
        
        for obstacle_coords in obstacles:
            self.cells[obstacle_coords].is_obstacle = True

        if costs is not None:
            for coords, cost in costs.items():
                self.set_cost(coords, cost)

    def in_bounds(self, coords):
        return coords in self.cells

    def is_traversable(self, coords):
        return (
            self.in_bounds(coords) 
            and not self.cells[coords].is_obstacle
        )

    def set_cost(self, coords, cost):
        if not self.is_traversable(coords):
            raise ValueError(f"Invalid terrain cell")

        if cost <= 0:
            raise ValueError("Cost must be positive")

        self.cells[coords].cost = cost

    
    def get_neighbors(self, coords):
        x, y = coords
        
        neighbors = []

        for dx, dy in self.DIRECTIONS.values():
            neighbor = (x + dx, y + dy)

            if self.is_traversable(neighbor):
                neighbors.append(neighbor)

        return neighbors

    def get_cell(self, coords):
        return self.cells[coords]
        
    def get_cost(self, coords):
        return self.cells[coords].cost