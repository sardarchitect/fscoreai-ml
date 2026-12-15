from abc import ABC, abstractmethod

class Agent(ABC):

    @abstractmethod
    def choose_action(self, state):
        pass

    def learn(self, state, action, reward, next_state, done):
        pass