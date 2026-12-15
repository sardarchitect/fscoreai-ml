import random
from algorithms.rl.agent import Agent

class RandomAgent(Agent):

    def __init__(self, actions=(0, 1, 2, 3)):
        self.actions = actions

    def choose_action(self, state):
        return random.choice(self.actions)