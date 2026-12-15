from dataclasses import dataclass

@dataclass
class SearchResult:
    path: list
    discovered: set
    expanded: list
    frontier_insertions: int
    peak_frontier_size: int