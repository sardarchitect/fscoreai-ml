"""Interactive Dijkstra grid visualizer using Python's built-in tkinter.

Run:
    python dijkstra_grid_visualizer.py

Controls:
    Left click / drag: add or remove walls
    Shift + left click: move start (S)
    Right click: move goal (G)
    Ctrl + left click: toggle expensive terrain (5)
    Run/Pause: animate exploration
    Step: run one Dijkstra iteration
    Reset search: keep walls and terrain, clear algorithm state
    Clear grid: remove all walls and expensive terrain

Each open grid cell is a graph node, connected to its four neighbors.
Because the graph is undirected, each edge has the maximum of its two
endpoint terrain costs (1 for ordinary floor and 5 for expensive terrain).
"""

import math
import tkinter as tk

ROWS = 17
COLS = 27
CELL = 32

COLORS = {
    "empty": "#f5f7fb",
    "wall": "#293241",
    "costly": "#ead5a0",
    "frontier": "#fee28a",
    "visited": "#9ed8f0",
    "current": "#f29e69",
    "path": "#79cfa8",
    "start": "#3e9a79",
    "goal": "#e06c75",
    "line": "#d8dde5",
    "text": "#253242",
}


class Edge:
    def __init__(self, node1, node2, weight):
        self.node1 = node1
        self.node2 = node2
        self.weight = weight


class Graph:
    def __init__(self):
        self.nodes = []
        self.adjacency_list = {}

    def add_node(self, node_id):
        if node_id not in self.adjacency_list:
            self.nodes.append(node_id)
            self.adjacency_list[node_id] = []

    def add_edge(self, edge):
        self.add_node(edge.node1)
        self.add_node(edge.node2)
        self.adjacency_list[edge.node1].append((edge.node2, edge.weight))
        self.adjacency_list[edge.node2].append((edge.node1, edge.weight))

    def get_neighbors(self, node):
        return self.adjacency_list.get(node, [])


def build_grid_graph(walls, terrain_costs):
    """Convert the visible 2D grid into the user's graph structure."""
    graph = Graph()

    for r in range(ROWS):
        for c in range(COLS):
            if (r, c) not in walls:
                graph.add_node((r, c))

    for r, c in graph.nodes:
        # Only add right/down edges; Graph.add_edge makes them bidirectional.
        for dr, dc in ((0, 1), (1, 0)):
            neighbor = (r + dr, c + dc)
            if neighbor in graph.adjacency_list:
                weight = max(terrain_costs.get((r, c), 1),
                             terrain_costs.get(neighbor, 1))
                graph.add_edge(Edge((r, c), neighbor, weight))

    return graph


def dijkstra_steps(graph, start, goal):
    """Yield (current, visited, distances) after each settled node.

    The return value is the shortest path, or [] if the goal is unreachable.
    This deliberately uses linear minimum selection to mirror the original
    implementation instead of introducing a priority queue yet.
    """
    distances = {node: math.inf for node in graph.nodes}
    previous = {node: None for node in graph.nodes}
    distances[start] = 0
    unvisited = set(graph.nodes)
    visited = set()

    while unvisited:
        current = min(unvisited, key=lambda node: distances[node])
        if distances[current] == math.inf:
            break

        unvisited.remove(current)
        visited.add(current)

        if current != goal:
            for neighbor, edge_weight in graph.get_neighbors(current):
                if neighbor in unvisited:
                    candidate = distances[current] + edge_weight
                    if candidate < distances[neighbor]:
                        distances[neighbor] = candidate
                        previous[neighbor] = current

        # Yield *after* relaxation so yellow cells reflect updated distances.
        yield current, visited.copy(), distances.copy()

        if current == goal:
            path = []
            node = goal
            while node is not None:
                path.append(node)
                node = previous[node]
            path.reverse()
            return path

    return []


def example_map():
    """A few barriers with gaps, plus costly terrain to route around."""
    walls = set()
    walls.update((r, 7) for r in range(1, 15) if r not in (5, 12))
    walls.update((r, 13) for r in range(2, 17) if r not in (3, 10, 14))
    walls.update((r, 19) for r in range(0, 15) if r not in (4, 9))
    walls.update((8, c) for c in range(2, 12) if c not in (4, 10))
    walls.update((12, c) for c in range(14, 25) if c not in (18, 22))
    terrain = {(r, c): 5 for r in range(5, 8) for c in range(9, 13)}
    terrain.update({(r, c): 5 for r in range(9, 12) for c in range(20, 25)})
    terrain = {cell: cost for cell, cost in terrain.items() if cell not in walls}
    return walls, terrain


class Visualizer:
    def __init__(self, root):
        self.root = root
        root.title("Dijkstra — Interactive Grid Visualizer")
        root.configure(bg="#ffffff")

        self.start = (2, 2)
        self.goal = (ROWS - 3, COLS - 3)
        self.walls, self.terrain_costs = example_map()
        self.drag_action = None

        self.iterator = None
        self.after_id = None
        self.running = False
        self.current = None
        self.visited = set()
        self.distances = {}
        self.path = []

        controls = tk.Frame(root, bg="#ffffff")
        controls.pack(fill="x", padx=10, pady=(10, 5))
        tk.Button(controls, text="Run", width=9, command=self.run).pack(side="left", padx=3)
        tk.Button(controls, text="Pause", width=9, command=self.pause).pack(side="left", padx=3)
        tk.Button(controls, text="Step", width=9, command=self.step).pack(side="left", padx=3)
        tk.Button(controls, text="Reset search", command=self.reset_search).pack(side="left", padx=3)
        tk.Button(controls, text="Clear grid", command=self.clear_grid).pack(side="left", padx=3)
        tk.Label(controls, text="Delay (ms)", bg="#ffffff").pack(side="left", padx=(15, 0))
        self.delay = tk.IntVar(value=45)
        tk.Scale(controls, variable=self.delay, from_=10, to=300,
                 orient="horizontal", bg="#ffffff", showvalue=True,
                 highlightthickness=0, length=130).pack(side="left")

        self.canvas = tk.Canvas(root, width=COLS * CELL, height=ROWS * CELL,
                                bg=COLORS["empty"], highlightthickness=0)
        self.canvas.pack(padx=10, pady=6)
        self.canvas.bind("<Button-1>", self.left_click)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<Button-3>", self.right_click)

        self.status = tk.StringVar(value="Left: walls | Shift+left: start | Right: goal | Ctrl+left: cost 5")
        tk.Label(root, textvariable=self.status, bg="#ffffff", fg=COLORS["text"],
                 anchor="w", font=("Arial", 10)).pack(fill="x", padx=14, pady=(2, 10))
        self.draw()

    def cell_at(self, event):
        r, c = event.y // CELL, event.x // CELL
        if 0 <= r < ROWS and 0 <= c < COLS:
            return (r, c)
        return None

    def left_click(self, event):
        cell = self.cell_at(event)
        if cell is None:
            return
        if event.state & 0x0001:  # Shift: move start
            if cell != self.goal:
                self.reset_search()
                self.walls.discard(cell)
                self.start = cell
                self.draw()
            self.drag_action = None
        elif event.state & 0x0004:  # Control: paint/remove expensive terrain
            if cell != self.start and cell != self.goal:
                self.reset_search()
                self.walls.discard(cell)
                if cell in self.terrain_costs:
                    del self.terrain_costs[cell]
                else:
                    self.terrain_costs[cell] = 5
                self.draw()
            self.drag_action = None
        else:
            self.drag_action = "remove" if cell in self.walls else "add"
            self.paint_wall(cell)

    def drag(self, event):
        if self.drag_action:
            cell = self.cell_at(event)
            if cell is not None:
                self.paint_wall(cell)

    def paint_wall(self, cell):
        if cell in (self.start, self.goal):
            return
        self.reset_search()
        if self.drag_action == "add":
            self.walls.add(cell)
            self.terrain_costs.pop(cell, None)
        else:
            self.walls.discard(cell)
        self.draw()

    def right_click(self, event):
        cell = self.cell_at(event)
        if cell is not None and cell != self.start:
            self.reset_search()
            self.walls.discard(cell)
            self.goal = cell
            self.draw()

    def pause(self):
        self.running = False
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None

    def reset_search(self):
        self.pause()
        self.iterator = None
        self.current = None
        self.visited.clear()
        self.distances.clear()
        self.path = []
        self.status.set("Left: walls | Shift+left: start | Right: goal | Ctrl+left: cost 5")
        self.draw()

    def clear_grid(self):
        self.reset_search()
        self.walls.clear()
        self.terrain_costs.clear()
        self.draw()

    def initialize_search(self):
        self.visited = set()
        self.distances = {}
        self.current = None
        self.path = []
        graph = build_grid_graph(self.walls, self.terrain_costs)
        self.iterator = dijkstra_steps(graph, self.start, self.goal)

    def advance_one(self):
        try:
            self.current, self.visited, self.distances = next(self.iterator)
            tentative = self.distances[self.current]
            self.status.set(f"Current: {self.current}  |  Settled: {len(self.visited)}"
                            f"  |  Current shortest distance: {tentative}")
            self.draw()
            return True
        except StopIteration as done:
            self.path = done.value or []
            self.iterator = None
            self.current = None
            self.running = False
            if self.path:
                self.status.set(f"Shortest path cost: {self.distances[self.goal]}"
                                f"  |  Path length: {len(self.path) - 1} steps"
                                f"  |  Explored: {len(self.visited)} cells")
            else:
                self.status.set("No path exists: the goal cannot be reached from the start.")
            self.draw()
            return False

    def step(self):
        self.pause()
        if self.iterator is None:
            self.initialize_search()
        self.advance_one()

    def run(self):
        if self.running:
            return
        if self.iterator is None:
            self.initialize_search()
        self.running = True
        self.tick()

    def tick(self):
        self.after_id = None
        if self.running and self.advance_one():
            self.after_id = self.root.after(self.delay.get(), self.tick)

    def draw(self):
        self.canvas.delete("all")
        path_cells = set(self.path)
        for r in range(ROWS):
            for c in range(COLS):
                cell = (r, c)
                color = COLORS["empty"]
                if cell in self.terrain_costs:
                    color = COLORS["costly"]
                if cell in self.distances and math.isfinite(self.distances[cell]):
                    color = COLORS["frontier"]
                if cell in self.visited:
                    color = COLORS["visited"]
                if cell in path_cells:
                    color = COLORS["path"]
                if cell == self.current:
                    color = COLORS["current"]
                if cell in self.walls:
                    color = COLORS["wall"]
                if cell == self.start:
                    color = COLORS["start"]
                if cell == self.goal:
                    color = COLORS["goal"]

                x1, y1 = c * CELL, r * CELL
                self.canvas.create_rectangle(x1, y1, x1 + CELL, y1 + CELL,
                                             fill=color, outline=COLORS["line"])
                if cell == self.start or cell == self.goal:
                    self.canvas.create_text(x1 + CELL / 2, y1 + CELL / 2,
                                            text="S" if cell == self.start else "G",
                                            fill="white", font=("Arial", 12, "bold"))
                elif cell not in self.walls:
                    label = None
                    if cell in self.distances and math.isfinite(self.distances[cell]):
                        label = str(int(self.distances[cell]))
                    elif cell in self.terrain_costs:
                        label = "5"
                    if label is not None:
                        self.canvas.create_text(x1 + CELL / 2, y1 + CELL / 2,
                                                text=label, fill=COLORS["text"],
                                                font=("Arial", 9))


def main():
    root = tk.Tk()
    Visualizer(root)
    root.mainloop()


if __name__ == "__main__":
    main()
