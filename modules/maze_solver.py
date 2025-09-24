"""
Maze Solver Module

This module provides functionality for solving mazes using various algorithms
including Depth-First Search (DFS) and Breadth-First Search (BFS).
"""

from collections import deque
from typing import List, Tuple, Optional, Set, Dict
import copy


class MazeSolver:
    """
    A class for solving mazes using different search algorithms.
    
    Supports both DFS (Depth-First Search) and BFS (Breadth-First Search) algorithms
    to find paths from start to finish in a maze.
    """
    
    def __init__(self, maze: List[List[str]]):
        """
        Initialize the maze solver with a maze grid.
        
        Args:
            maze (List[List[str]]): 2D grid representing the maze
        """
        self.maze = copy.deepcopy(maze)
        self.height = len(maze)
        self.width = len(maze[0]) if maze else 0
        self.start_pos = None
        self.end_pos = None
        self._find_start_end_positions()
    
    def _find_start_end_positions(self):
        """
        Find the start (S) and end (F) positions in the maze.
        """
        for y in range(self.height):
            for x in range(self.width):
                if self.maze[y][x] == 'S':
                    self.start_pos = (x, y)
                elif self.maze[y][x] == 'F':
                    self.end_pos = (x, y)
    
    def _get_neighbors(self, pos: Tuple[int, int]) -> List[Tuple[int, int]]:
        """
        Get valid neighboring positions (up, down, left, right).
        
        Args:
            pos (Tuple[int, int]): Current position (x, y)
            
        Returns:
            List[Tuple[int, int]]: List of valid neighboring positions
        """
        x, y = pos
        neighbors = []
        
        # Check all four directions: up, down, left, right
        for dx, dy in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
            new_x, new_y = x + dx, y + dy
            
            # Check bounds and if the cell is not a wall
            if (0 <= new_x < self.width and 
                0 <= new_y < self.height and 
                self.maze[new_y][new_x] != '#'):
                neighbors.append((new_x, new_y))
        
        return neighbors
    
    def solve_dfs(self) -> Tuple[bool, List[Tuple[int, int]], Set[Tuple[int, int]]]:
        """
        Solve the maze using Depth-First Search (DFS) algorithm.
        
        DFS explores as far as possible along each branch before backtracking.
        It uses a stack (implemented via recursion) to keep track of the path.
        
        Returns:
            Tuple containing:
            - bool: True if solution found, False otherwise
            - List[Tuple[int, int]]: Path from start to finish (empty if no solution)
            - Set[Tuple[int, int]]: All visited cells during search
        """
        if not self.start_pos or not self.end_pos:
            return False, [], set()
        
        visited = set()
        path = []
        all_visited = set()
        
        def dfs_recursive(pos: Tuple[int, int]) -> bool:
            """
            Recursive DFS helper function.
            
            Args:
                pos (Tuple[int, int]): Current position
                
            Returns:
                bool: True if path to finish is found from this position
            """
            x, y = pos
            
            # Mark current position as visited
            visited.add(pos)
            all_visited.add(pos)
            path.append(pos)
            
            # Check if we reached the end
            if pos == self.end_pos:
                return True
            
            # Explore neighbors
            for neighbor in self._get_neighbors(pos):
                if neighbor not in visited:
                    if dfs_recursive(neighbor):
                        return True
            
            # Backtrack if no solution found through this path
            path.pop()
            return False
        
        success = dfs_recursive(self.start_pos)
        return success, path if success else [], all_visited
    
    def solve_bfs(self) -> Tuple[bool, List[Tuple[int, int]], Set[Tuple[int, int]]]:
        """
        Solve the maze using Breadth-First Search (BFS) algorithm.
        
        BFS explores all positions at the current depth before moving to positions
        at the next depth. It guarantees finding the shortest path if one exists.
        
        Returns:
            Tuple containing:
            - bool: True if solution found, False otherwise
            - List[Tuple[int, int]]: Shortest path from start to finish (empty if no solution)
            - Set[Tuple[int, int]]: All visited cells during search
        """
        if not self.start_pos or not self.end_pos:
            return False, [], set()
        
        queue = deque([(self.start_pos, [self.start_pos])])
        visited = {self.start_pos}
        all_visited = set()
        
        while queue:
            current_pos, current_path = queue.popleft()
            all_visited.add(current_pos)
            
            # Check if we reached the end
            if current_pos == self.end_pos:
                return True, current_path, all_visited
            
            # Explore neighbors
            for neighbor in self._get_neighbors(current_pos):
                if neighbor not in visited:
                    visited.add(neighbor)
                    new_path = current_path + [neighbor]
                    queue.append((neighbor, new_path))
        
        return False, [], all_visited
    
    def visualize_solution(self, path: List[Tuple[int, int]], 
                          visited: Set[Tuple[int, int]] = None) -> List[List[str]]:
        """
        Create a visual representation of the maze with the solution path.
        
        Args:
            path (List[Tuple[int, int]]): Solution path coordinates
            visited (Set[Tuple[int, int]], optional): All visited cells during search
            
        Returns:
            List[List[str]]: Maze with solution path marked
        """
        # Create a copy of the original maze
        visual_maze = copy.deepcopy(self.maze)
        
        # Mark visited cells (if provided) with '.'
        if visited:
            for x, y in visited:
                if visual_maze[y][x] not in ['S', 'F', '#']:
                    visual_maze[y][x] = '.'
        
        # Mark the solution path with '*'
        for x, y in path:
            if visual_maze[y][x] not in ['S', 'F']:
                visual_maze[y][x] = '*'
        
        return visual_maze
    
    def get_solution_info(self, algorithm: str) -> Dict[str, any]:
        """
        Get comprehensive solution information for a given algorithm.
        
        Args:
            algorithm (str): Algorithm to use ('dfs' or 'bfs')
            
        Returns:
            Dict containing solution information
        """
        if algorithm.lower() == 'dfs':
            success, path, visited = self.solve_dfs()
            algo_name = "Depth-First Search (DFS)"
            description = ("DFS explores as far as possible along each branch before "
                         "backtracking. It may not find the shortest path but uses less memory.")
        elif algorithm.lower() == 'bfs':
            success, path, visited = self.solve_bfs()
            algo_name = "Breadth-First Search (BFS)"
            description = ("BFS explores all positions at the current depth before moving "
                         "to the next depth. It guarantees the shortest path if one exists.")
        else:
            raise ValueError("Algorithm must be 'dfs' or 'bfs'")
        
        visual_maze = self.visualize_solution(path, visited) if success else None
        
        return {
            'algorithm': algo_name,
            'description': description,
            'success': success,
            'path': path,
            'path_length': len(path) if success else 0,
            'cells_visited': len(visited),
            'visual_maze': visual_maze,
            'start_pos': self.start_pos,
            'end_pos': self.end_pos
        }
    
    def compare_algorithms(self) -> Dict[str, any]:
        """
        Compare DFS and BFS algorithms on the same maze.
        
        Returns:
            Dict containing comparison information for both algorithms
        """
        dfs_info = self.get_solution_info('dfs')
        bfs_info = self.get_solution_info('bfs')
        
        return {
            'dfs': dfs_info,
            'bfs': bfs_info,
            'comparison': {
                'both_found_solution': dfs_info['success'] and bfs_info['success'],
                'path_length_difference': (bfs_info['path_length'] - dfs_info['path_length'] 
                                         if dfs_info['success'] and bfs_info['success'] else None),
                'cells_visited_difference': bfs_info['cells_visited'] - dfs_info['cells_visited'],
                'bfs_is_shorter': (bfs_info['path_length'] <= dfs_info['path_length'] 
                                 if dfs_info['success'] and bfs_info['success'] else None)
            }
        }
    
    def print_maze_with_solution(self, path: List[Tuple[int, int]], 
                               visited: Set[Tuple[int, int]] = None):
        """
        Print the maze with solution to console for debugging.
        
        Args:
            path (List[Tuple[int, int]]): Solution path
            visited (Set[Tuple[int, int]], optional): All visited cells
        """
        visual_maze = self.visualize_solution(path, visited)
        for row in visual_maze:
            print(''.join(row))
        print()  # Empty line for readability