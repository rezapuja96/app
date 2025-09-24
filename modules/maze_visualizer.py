"""
Maze Visualization Module

This module provides functionality for visualizing mazes and their solutions
using matplotlib for creating visual representations of the maze grid.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from typing import List, Tuple, Set, Optional, Dict
import streamlit as st


class MazeVisualizer:
    """
    A class for creating visual representations of mazes and their solutions.
    """
    
    @staticmethod
    def plot_maze(maze: List[List[str]], 
                  title: str = "Maze", 
                  figsize: Tuple[int, int] = (12, 12),
                  path: List[Tuple[int, int]] = None,
                  visited: Set[Tuple[int, int]] = None) -> plt.Figure:
        """
        Create a matplotlib visualization of the maze.
        
        Args:
            maze (List[List[str]]): 2D grid representing the maze
            title (str): Title for the plot
            figsize (Tuple[int, int]): Figure size (width, height)
            path (List[Tuple[int, int]], optional): Solution path to highlight
            visited (Set[Tuple[int, int]], optional): Visited cells to show
            
        Returns:
            plt.Figure: Matplotlib figure object
        """
        if not maze:
            return None
        
        height = len(maze)
        width = len(maze[0])
        
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.set_aspect('equal')
        
        # Define colors for different elements
        colors = {
            '#': 'black',      # Walls
            ' ': 'white',      # Empty cells
            'S': 'green',      # Start
            'F': 'red',        # Finish
            '*': 'blue',       # Solution path
            '.': 'lightgray'   # Visited cells
        }
        
        # Draw the maze grid
        for y in range(height):
            for x in range(width):
                cell = maze[y][x]
                
                # Determine color based on cell type
                if cell in colors:
                    color = colors[cell]
                else:
                    color = 'white'
                
                # Create rectangle for cell
                rect = patches.Rectangle((x, height - y - 1), 1, 1, 
                                       linewidth=0.5, edgecolor='gray',
                                       facecolor=color, alpha=0.8)
                ax.add_patch(rect)
                
                # Add text labels for special cells
                if cell == 'S':
                    ax.text(x + 0.5, height - y - 0.5, 'S', 
                           ha='center', va='center', fontsize=12, 
                           fontweight='bold', color='white')
                elif cell == 'F':
                    ax.text(x + 0.5, height - y - 0.5, 'F', 
                           ha='center', va='center', fontsize=12, 
                           fontweight='bold', color='white')
        
        # Highlight solution path if provided
        if path:
            for i, (x, y) in enumerate(path[1:-1], 1):  # Skip start and end
                circle = patches.Circle((x + 0.5, height - y - 0.5), 0.2,
                                      facecolor='yellow', edgecolor='orange',
                                      linewidth=2, alpha=0.8)
                ax.add_patch(circle)
                
                # Add path order numbers for small paths
                if len(path) <= 50:
                    ax.text(x + 0.5, height - y - 0.5, str(i), 
                           ha='center', va='center', fontsize=8, 
                           fontweight='bold')
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        
        # Add legend
        legend_elements = [
            patches.Rectangle((0, 0), 1, 1, facecolor='black', label='Wall'),
            patches.Rectangle((0, 0), 1, 1, facecolor='white', edgecolor='gray', label='Path'),
            patches.Rectangle((0, 0), 1, 1, facecolor='green', label='Start (S)'),
            patches.Rectangle((0, 0), 1, 1, facecolor='red', label='Finish (F)')
        ]
        
        if path:
            legend_elements.append(
                patches.Circle((0, 0), 0.1, facecolor='yellow', edgecolor='orange', label='Solution Path')
            )
        
        if visited and not path:  # Only show visited if no path is shown
            legend_elements.append(
                patches.Rectangle((0, 0), 1, 1, facecolor='lightgray', label='Visited Cells')
            )
        
        ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.05, 1))
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_algorithm_comparison(maze: List[List[str]], 
                                dfs_result: Dict, 
                                bfs_result: Dict,
                                figsize: Tuple[int, int] = (20, 10)) -> plt.Figure:
        """
        Create a side-by-side comparison of DFS and BFS solutions.
        
        Args:
            maze (List[List[str]]): Original maze grid
            dfs_result (Dict): DFS solution information
            bfs_result (Dict): BFS solution information
            figsize (Tuple[int, int]): Figure size
            
        Returns:
            plt.Figure: Matplotlib figure with comparison
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        height = len(maze)
        width = len(maze[0])
        
        # Colors for different elements
        colors = {
            '#': 'black',
            ' ': 'white',
            'S': 'green',
            'F': 'red',
            '.': 'lightblue',  # Visited cells
            '*': 'yellow'      # Solution path
        }
        
        # Plot DFS result
        dfs_maze = dfs_result.get('visual_maze', maze)
        MazeVisualizer._plot_single_maze(ax1, dfs_maze, height, width, colors,
                                       f"DFS Solution\nPath Length: {dfs_result.get('path_length', 0)}\n"
                                       f"Cells Visited: {dfs_result.get('cells_visited', 0)}")
        
        # Plot BFS result
        bfs_maze = bfs_result.get('visual_maze', maze)
        MazeVisualizer._plot_single_maze(ax2, bfs_maze, height, width, colors,
                                       f"BFS Solution\nPath Length: {bfs_result.get('path_length', 0)}\n"
                                       f"Cells Visited: {bfs_result.get('cells_visited', 0)}")
        
        # Add overall title
        fig.suptitle('Algorithm Comparison: DFS vs BFS', fontsize=16, fontweight='bold')
        
        # Add legend
        legend_elements = [
            patches.Rectangle((0, 0), 1, 1, facecolor='black', label='Wall'),
            patches.Rectangle((0, 0), 1, 1, facecolor='white', edgecolor='gray', label='Empty Path'),
            patches.Rectangle((0, 0), 1, 1, facecolor='green', label='Start (S)'),
            patches.Rectangle((0, 0), 1, 1, facecolor='red', label='Finish (F)'),
            patches.Rectangle((0, 0), 1, 1, facecolor='lightblue', label='Visited Cells'),
            patches.Rectangle((0, 0), 1, 1, facecolor='yellow', label='Solution Path')
        ]
        
        fig.legend(handles=legend_elements, loc='lower center', ncol=6, 
                  bbox_to_anchor=(0.5, -0.02))
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def _plot_single_maze(ax: plt.Axes, maze: List[List[str]], height: int, width: int, 
                         colors: Dict[str, str], title: str):
        """
        Helper method to plot a single maze on a given axes.
        
        Args:
            ax (plt.Axes): Matplotlib axes to plot on
            maze (List[List[str]]): Maze grid
            height (int): Maze height
            width (int): Maze width
            colors (Dict[str, str]): Color mapping for cells
            title (str): Title for the subplot
        """
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.set_aspect('equal')
        
        for y in range(height):
            for x in range(width):
                cell = maze[y][x]
                color = colors.get(cell, 'white')
                
                rect = patches.Rectangle((x, height - y - 1), 1, 1, 
                                       linewidth=0.5, edgecolor='gray',
                                       facecolor=color, alpha=0.8)
                ax.add_patch(rect)
                
                # Add text labels for special cells
                if cell in ['S', 'F']:
                    text_color = 'white' if cell in ['S', 'F'] else 'black'
                    ax.text(x + 0.5, height - y - 0.5, cell, 
                           ha='center', va='center', fontsize=10, 
                           fontweight='bold', color=text_color)
        
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    
    @staticmethod
    def create_statistics_plot(comparison_data: Dict) -> plt.Figure:
        """
        Create a bar chart comparing algorithm statistics.
        
        Args:
            comparison_data (Dict): Comparison data from MazeSolver
            
        Returns:
            plt.Figure: Statistics comparison chart
        """
        dfs_data = comparison_data['dfs']
        bfs_data = comparison_data['bfs']
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Path length comparison
        algorithms = ['DFS', 'BFS']
        path_lengths = [dfs_data['path_length'], bfs_data['path_length']]
        colors_bar = ['lightcoral', 'lightblue']
        
        bars1 = ax1.bar(algorithms, path_lengths, color=colors_bar, alpha=0.7)
        ax1.set_ylabel('Path Length (cells)')
        ax1.set_title('Solution Path Length Comparison')
        ax1.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars1, path_lengths):
            if value > 0:
                ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                        str(value), ha='center', va='bottom', fontweight='bold')
        
        # Cells visited comparison
        cells_visited = [dfs_data['cells_visited'], bfs_data['cells_visited']]
        bars2 = ax2.bar(algorithms, cells_visited, color=colors_bar, alpha=0.7)
        ax2.set_ylabel('Cells Visited')
        ax2.set_title('Search Efficiency Comparison')
        ax2.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars2, cells_visited):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    str(value), ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def display_maze_info(maze_data: Dict, algorithm: str = None):
        """
        Display maze information in Streamlit format.
        
        Args:
            maze_data (Dict): Maze solution data
            algorithm (str, optional): Algorithm name for display
        """
        if algorithm:
            st.subheader(f"🔍 {algorithm} Results")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            success_icon = "✅" if maze_data['success'] else "❌"
            st.metric("Solution Found", f"{success_icon}")
        
        with col2:
            if maze_data['success']:
                st.metric("Path Length", f"{maze_data['path_length']} cells")
            else:
                st.metric("Path Length", "No solution")
        
        with col3:
            st.metric("Cells Visited", f"{maze_data['cells_visited']} cells")
        
        if maze_data['success'] and algorithm:
            st.info(f"**{maze_data['algorithm']}**: {maze_data['description']}")