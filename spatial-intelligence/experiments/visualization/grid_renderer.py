import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

def draw_grid(grid, start_coords=None, goal_coords=None, path=None, explored_states=None):
        fig, ax = plt.subplots(figsize=(6, 4))
        
        for coords, cell in grid.cells.items():
            if coords == start_coords:
                color = "lightgreen"
            elif coords == goal_coords:
                color = "salmon"
            elif cell.is_obstacle:
                color = "black"
            else:
                color = "lightblue"
            
            rect = Rectangle(
                (cell.x - 0.5, cell.y - 0.5),  # Bottom-left corner
                1, 1,                          # Width = 1, Height = 1 (connects seamlessly)
                facecolor=color,
                edgecolor="white",
                linewidth=1.5
            )
            ax.add_patch(rect)
        
            if coords == start_coords:
                ax.text(cell.x, cell.y, "START", ha="center", va="center", fontweight="bold")
            elif coords == goal_coords:
                ax.text(cell.x, cell.y, "GOAL", ha="center", va="center", fontweight="bold")
        
        if path and len(path) > 1:
                path_x, path_y = zip(*path)
                ax.plot(
                    path_x, path_y,
                    color="darkred",
                    linewidth=2.5,
                    linestyle="-",
                    marker="o",
                    markersize=5,
                    alpha=0.1,
                    zorder=4
                )
            
                ax_x, ax_y = path_x[-1], path_y[-1]
                agent_marker = Circle(
                    (ax_x, ax_y),
                    radius=0.28,
                    facecolor="gold",
                    edgecolor="black",
                    linewidth=2,
                    zorder=5 
                )
                ax.add_patch(agent_marker)
        
        xs = [cell.x for cell in grid.cells.values()]
        ys = [cell.y for cell in grid.cells.values()]
        
        ax.set_xlim(min(xs) - 0.5, max(xs) + 0.5)
        ax.set_ylim(min(ys) - 0.5, max(ys) + 0.5)
        ax.set_xticks(range(min(xs), max(xs) + 1))
        ax.set_yticks(range(min(ys), max(ys) + 1))
        ax.set_aspect("equal")
        
        plt.show()