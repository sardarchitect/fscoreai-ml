from environments.grid import Grid

class GridWorld:
    ACTIONS = {
        0: (0, 1),   # Up
        1: (0, -1),  # Down
        2: (-1, 0),  # Left
        3: (1, 0)    # Right
    }
    
    def __init__(self, grid: Grid, start_state, goal_state):
        self.grid = grid
        self.start_state = start_state
        self.goal_state = goal_state
        self.state = start_state

    def reset(self):
        self.state = self.start_state
        return self.state

    def transition(self, state, action):
        x, y = state
        dx, dy = self.ACTIONS[action]

        next_state = (x + dx, y + dy)

        if self.grid.is_traversable(next_state):
            return next_state

        return state
    
    def step(self, action):
        previous_state = self.state
        
        self.state = self.transition(self.state, action)
        
        reward = self.get_reward(previous_state, action, self.state)

        done = self.state == self.goal_state

        return self.state, reward, done

    def get_reward(self, state, action, next_state):
        if state == next_state:
            return -1.0

        return -self.grid.get_cost(next_state)