"""
Maze Generator Module

This module provides functionality for generating mazes using various algorithms.
The mazes are represented as grids with walls (#), empty cells ( ), start (S), and finish (F).
"""

import random
import numpy as np
from typing import List, Tuple, Optional


class MazeGenerator:
    """
    A class for generating mazes using different algorithms.
    
    The maze is represented as a 2D grid where:
    - '#' represents walls
    - ' ' represents empty cells/paths
    - 'S' represents the start point
    - 'F' represents the finish point
    """
    
    def __init__(self, width: int, height: int):
        """
        Initialize the maze generator.
        
        Args:
            width (int): Width of the maze (should be odd for proper generation)
            height (int): Height of the maze (should be odd for proper generation)
        """
        self.width = width if width % 2 == 1 else width + 1  # Ensure odd dimensions
        self.height = height if height % 2 == 1 else height + 1
        self.maze = None
        self.start_pos = None
        self.end_pos = None
    
    def generate_random_maze(self, seed: Optional[int] = None) -> List[List[str]]:
        """
        Generate a random maze using a modified recursive backtracking algorithm.
        
        Args:
            seed (Optional[int]): Random seed for reproducible mazes
            
        Returns:
            List[List[str]]: 2D grid representing the maze
        """
        if seed is not None:
            random.seed(seed)
        
        # Initialize maze with all walls
        self.maze = [['#' for _ in range(self.width)] for _ in range(self.height)]
        
        # Start carving from position (1, 1)
        start_x, start_y = 1, 1
        self.maze[start_y][start_x] = ' '
        
        # Use recursive backtracking to carve paths
        self._carve_paths(start_x, start_y)
        
        # Place start and finish points
        self._place_start_finish()
        
        return self.maze
    
    def _carve_paths(self, x: int, y: int):
        """
        Recursively carve paths through the maze using backtracking.
        
        Args:
            x (int): Current x position
            y (int): Current y position
        """
        directions = [(0, 2), (2, 0), (0, -2), (-2, 0)]  # Move 2 cells at a time
        random.shuffle(directions)
        
        for dx, dy in directions:
            new_x, new_y = x + dx, y + dy
            
            # Check if the new position is valid and unvisited
            if (0 < new_x < self.width - 1 and 
                0 < new_y < self.height - 1 and 
                self.maze[new_y][new_x] == '#'):
                
                # Carve the path and the wall between
                self.maze[new_y][new_x] = ' '
                self.maze[y + dy // 2][x + dx // 2] = ' '
                
                # Recursively carve from the new position
                self._carve_paths(new_x, new_y)
    
    def _place_start_finish(self):
        """
        Place start (S) and finish (F) points in the maze.
        Start is placed at top-left area, finish at bottom-right area.
        """
        # Find all empty cells in the top-left quadrant for start
        start_candidates = []
        for y in range(1, self.height // 2):
            for x in range(1, self.width // 2):
                if self.maze[y][x] == ' ':
                    start_candidates.append((x, y))
        
        # Find all empty cells in the bottom-right quadrant for finish
        finish_candidates = []
        for y in range(self.height // 2, self.height - 1):
            for x in range(self.width // 2, self.width - 1):
                if self.maze[y][x] == ' ':
                    finish_candidates.append((x, y))
        
        # Place start and finish points
        if start_candidates:
            self.start_pos = random.choice(start_candidates)
            self.maze[self.start_pos[1]][self.start_pos[0]] = 'S'
        
        if finish_candidates:
            self.end_pos = random.choice(finish_candidates)
            self.maze[self.end_pos[1]][self.end_pos[0]] = 'F'
    
    def create_predefined_maze(self) -> List[List[str]]:
        """
        Create a predefined maze similar to the one shown in the problem description.
        
        Returns:
            List[List[str]]: 2D grid representing the predefined maze
        """
        # Create a sample maze pattern
        maze_pattern = [
            "#####################",
            "#S                  #",
            "# ################# #",
            "#                 # #",
            "################# # #",
            "#               # # #",
            "# ############# # # #",
            "# #           # # # #",
            "# # ######### # # # #",
            "# #         # # # # #",
            "# ######### # # # # #",
            "#         # # # # # #",
            "######### # # # # # #",
            "#       # # # # # # #",
            "# ##### # # # # # # #",
            "# #   # # # # # # # #",
            "# # # # # # # # # # #",
            "# # # #   # # # #   #",
            "# # ##### # # ##### #",
            "#       # # #       #",
            "####### # # ####### #",
            "#       #   #      F#",
            "#####################"
        ]
        
        self.height = len(maze_pattern)
        self.width = len(maze_pattern[0])
        self.maze = []
        
        for row in maze_pattern:
            self.maze.append(list(row))
        
        # Find start and finish positions
        for y, row in enumerate(self.maze):
            for x, cell in enumerate(row):
                if cell == 'S':
                    self.start_pos = (x, y)
                elif cell == 'F':
                    self.end_pos = (x, y)
        
        return self.maze
    
    def get_maze(self) -> List[List[str]]:
        """
        Get the current maze grid.
        
        Returns:
            List[List[str]]: Current maze grid or None if no maze generated
        """
        return self.maze
    
    def get_start_position(self) -> Tuple[int, int]:
        """
        Get the start position of the maze.
        
        Returns:
            Tuple[int, int]: (x, y) coordinates of start position
        """
        return self.start_pos
    
    def get_end_position(self) -> Tuple[int, int]:
        """
        Get the end position of the maze.
        
        Returns:
            Tuple[int, int]: (x, y) coordinates of end position
        """
        return self.end_pos
    
    def print_maze(self):
        """
        Print the maze to console for debugging purposes.
        """
        if self.maze:
            for row in self.maze:
                print(''.join(row))
        else:
            print("No maze generated yet.")