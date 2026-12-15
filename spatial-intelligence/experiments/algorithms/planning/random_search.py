from algorithms.planning.planner import Planner
import random

class RandomSearch(Planner):
    
    def __init__(self, seed=None):
        self.seed = seed
        if seed is not None:
            random.seed(seed)

    def plan(self, grid, start_coords, goal_coords, max_steps=1000):
        current_x, current_y = start_coords
        
        path = [(current_x, current_y)]
        
        for _ in range(max_steps):
            action_x, action_y = Planner.actions(random.choice([0,1,2,3]))
            next_x, next_y = (current_x + action_x, current_y + action_y)

            if (grid.is_traversable((next_x, next_y))):
                current_x, current_y = next_x, next_y
                path.append((current_x, current_y))
                
            if (current_x, current_y) == goal_coords:
                print("Reached Goal")
                break
        
        return path