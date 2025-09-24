"""
Main Maze Program

This module provides the main interface for the maze generator and solver functionality.
It integrates with the existing Streamlit application to provide maze generation,
solving, and visualization capabilities.
"""

import streamlit as st
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
import time

from .maze_generator import MazeGenerator
from .maze_solver import MazeSolver
from .maze_visualizer import MazeVisualizer


class MazeProgram:
    """
    Main program class that orchestrates maze generation, solving, and visualization.
    """
    
    def __init__(self):
        """Initialize the maze program."""
        self.generator = None
        self.solver = None
        self.current_maze = None
        
        # Initialize session state for maze functionality
        if 'maze_data' not in st.session_state:
            st.session_state.maze_data = {
                'maze': None,
                'generator': None,
                'solver': None,
                'dfs_result': None,
                'bfs_result': None,
                'comparison_data': None
            }
    
    def create_maze_interface(self):
        """
        Create the main Streamlit interface for maze functionality.
        """
        st.header("🧩 Maze Generator and Solver")
        st.write("""
        This tool allows you to generate mazes and solve them using different algorithms.
        You can create random mazes or use a predefined maze, then solve them using
        Depth-First Search (DFS) or Breadth-First Search (BFS) algorithms.
        """)
        
        # Maze generation section
        self._create_generation_section()
        
        # Maze solving section
        if st.session_state.maze_data['maze'] is not None:
            self._create_solving_section()
    
    def _create_generation_section(self):
        """
        Create the maze generation interface section.
        """
        st.subheader("🏗️ Maze Generation")
        
        # Generation options
        col1, col2 = st.columns(2)
        
        with col1:
            maze_type = st.selectbox(
                "Choose maze type:",
                ["Predefined Maze", "Random Maze"],
                help="Select whether to use a predefined maze or generate a random one"
            )
        
        with col2:
            if maze_type == "Random Maze":
                size_option = st.selectbox(
                    "Choose maze size:",
                    ["Small (15x15)", "Medium (21x21)", "Large (31x31)"],
                    help="Larger mazes take more time to generate and solve"
                )
                
                # Extract dimensions from selection
                if "Small" in size_option:
                    width, height = 15, 15
                elif "Medium" in size_option:
                    width, height = 21, 21
                else:
                    width, height = 31, 31
            else:
                width, height = None, None
        
        # Generation controls
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("🎲 Generate Maze", type="primary"):
                self._generate_maze(maze_type, width, height)
        
        with col2:
            if maze_type == "Random Maze":
                seed = st.number_input(
                    "Random Seed (optional):",
                    min_value=0,
                    max_value=9999,
                    value=42,
                    help="Use same seed for reproducible mazes"
                )
                if st.button("🎯 Generate with Seed"):
                    self._generate_maze(maze_type, width, height, seed)
        
        with col3:
            if st.session_state.maze_data['maze'] is not None:
                if st.button("🔄 Clear Maze"):
                    self._clear_maze_data()
        
        # Display current maze
        if st.session_state.maze_data['maze'] is not None:
            self._display_current_maze()
    
    def _create_solving_section(self):
        """
        Create the maze solving interface section.
        """
        st.subheader("🔍 Maze Solving")
        
        # Algorithm selection and solving
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("🌊 Solve with BFS", help="Breadth-First Search - guarantees shortest path"):
                self._solve_maze('bfs')
        
        with col2:
            if st.button("🕳️ Solve with DFS", help="Depth-First Search - explores deeply first"):
                self._solve_maze('dfs')
        
        with col3:
            if st.button("⚖️ Compare Both Algorithms"):
                self._solve_and_compare()
        
        # Display solving results
        self._display_solving_results()
    
    def _generate_maze(self, maze_type: str, width: int = None, height: int = None, seed: int = None):
        """
        Generate a maze based on the specified parameters.
        
        Args:
            maze_type (str): Type of maze to generate
            width (int, optional): Maze width
            height (int, optional): Maze height
            seed (int, optional): Random seed
        """
        with st.spinner("🏗️ Generating maze..."):
            try:
                if maze_type == "Predefined Maze":
                    generator = MazeGenerator(21, 23)  # Default size for predefined
                    maze = generator.create_predefined_maze()
                else:
                    generator = MazeGenerator(width, height)
                    maze = generator.generate_random_maze(seed)
                
                # Store in session state
                st.session_state.maze_data.update({
                    'maze': maze,
                    'generator': generator,
                    'solver': None,
                    'dfs_result': None,
                    'bfs_result': None,
                    'comparison_data': None
                })
                
                st.success(f"✅ Maze generated successfully! Size: {len(maze[0])}×{len(maze)}")
                
            except Exception as e:
                st.error(f"❌ Error generating maze: {str(e)}")
    
    def _solve_maze(self, algorithm: str):
        """
        Solve the current maze using the specified algorithm.
        
        Args:
            algorithm (str): Algorithm to use ('dfs' or 'bfs')
        """
        maze = st.session_state.maze_data['maze']
        if maze is None:
            st.warning("⚠️ Please generate a maze first!")
            return
        
        with st.spinner(f"🔍 Solving maze with {algorithm.upper()}..."):
            try:
                solver = MazeSolver(maze)
                result = solver.get_solution_info(algorithm)
                
                # Store results in session state
                st.session_state.maze_data['solver'] = solver
                st.session_state.maze_data[f'{algorithm}_result'] = result
                
                if result['success']:
                    st.success(f"✅ Solution found using {result['algorithm']}!")
                else:
                    st.warning(f"⚠️ No solution found using {algorithm.upper()}")
                
            except Exception as e:
                st.error(f"❌ Error solving maze: {str(e)}")
    
    def _solve_and_compare(self):
        """
        Solve the maze with both algorithms and provide comparison.
        """
        maze = st.session_state.maze_data['maze']
        if maze is None:
            st.warning("⚠️ Please generate a maze first!")
            return
        
        with st.spinner("🔍 Solving with both algorithms..."):
            try:
                solver = MazeSolver(maze)
                comparison_data = solver.compare_algorithms()
                
                # Store results in session state
                st.session_state.maze_data.update({
                    'solver': solver,
                    'dfs_result': comparison_data['dfs'],
                    'bfs_result': comparison_data['bfs'],
                    'comparison_data': comparison_data
                })
                
                st.success("✅ Both algorithms completed!")
                
            except Exception as e:
                st.error(f"❌ Error comparing algorithms: {str(e)}")
    
    def _display_current_maze(self):
        """
        Display the current maze.
        """
        st.subheader("🗺️ Current Maze")
        
        maze = st.session_state.maze_data['maze']
        generator = st.session_state.maze_data['generator']
        
        if maze and generator:
            # Create visualization
            fig = MazeVisualizer.plot_maze(maze, "Generated Maze")
            st.pyplot(fig)
            plt.close(fig)
            
            # Display maze information
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Width", len(maze[0]))
            
            with col2:
                st.metric("Height", len(maze))
            
            with col3:
                start_pos = generator.get_start_position()
                st.metric("Start Position", f"({start_pos[0]}, {start_pos[1]})")
            
            with col4:
                end_pos = generator.get_end_position()
                st.metric("End Position", f"({end_pos[0]}, {end_pos[1]})")
    
    def _display_solving_results(self):
        """
        Display maze solving results and visualizations.
        """
        dfs_result = st.session_state.maze_data.get('dfs_result')
        bfs_result = st.session_state.maze_data.get('bfs_result')
        comparison_data = st.session_state.maze_data.get('comparison_data')
        
        # Display individual algorithm results
        if dfs_result:
            self._display_single_algorithm_result(dfs_result, "DFS")
        
        if bfs_result:
            self._display_single_algorithm_result(bfs_result, "BFS")
        
        # Display comparison if both algorithms were run
        if comparison_data:
            self._display_algorithm_comparison(comparison_data)
    
    def _display_single_algorithm_result(self, result: Dict, algorithm: str):
        """
        Display results for a single algorithm.
        
        Args:
            result (Dict): Algorithm result data
            algorithm (str): Algorithm name
        """
        st.subheader(f"🔍 {algorithm} Results")
        
        # Display metrics
        MazeVisualizer.display_maze_info(result, algorithm)
        
        # Display algorithm explanation
        with st.expander(f"ℹ️ About {result['algorithm']}"):
            st.write(result['description'])
            
            if algorithm == "DFS":
                st.write("""
                **How DFS Works:**
                1. Start at the initial position
                2. Explore as far as possible along each branch before backtracking
                3. Use a stack (or recursion) to keep track of the path
                4. Mark cells as visited to avoid cycles
                5. Backtrack when no unvisited neighbors are available
                
                **Characteristics:**
                - May not find the shortest path
                - Uses less memory than BFS
                - Can get trapped in long paths before finding the solution
                """)
            else:  # BFS
                st.write("""
                **How BFS Works:**
                1. Start at the initial position
                2. Explore all positions at the current distance before moving further
                3. Use a queue to keep track of positions to visit
                4. Guarantees finding the shortest path if one exists
                
                **Characteristics:**
                - Always finds the shortest path
                - Uses more memory than DFS
                - Explores positions systematically by distance
                """)
        
        # Display visualization if solution found
        if result['success'] and result['visual_maze']:
            fig = MazeVisualizer.plot_maze(
                result['visual_maze'], 
                f"{algorithm} Solution (Path Length: {result['path_length']})"
            )
            st.pyplot(fig)
            plt.close(fig)
    
    def _display_algorithm_comparison(self, comparison_data: Dict):
        """
        Display comparison between DFS and BFS algorithms.
        
        Args:
            comparison_data (Dict): Comparison data from solver
        """
        st.subheader("⚖️ Algorithm Comparison")
        
        dfs_data = comparison_data['dfs']
        bfs_data = comparison_data['bfs']
        comp_info = comparison_data['comparison']
        
        # Side-by-side visualization
        if dfs_data['success'] or bfs_data['success']:
            maze = st.session_state.maze_data['maze']
            fig = MazeVisualizer.plot_algorithm_comparison(maze, dfs_data, bfs_data)
            st.pyplot(fig)
            plt.close(fig)
        
        # Statistics comparison
        if dfs_data['success'] and bfs_data['success']:
            fig_stats = MazeVisualizer.create_statistics_plot(comparison_data)
            st.pyplot(fig_stats)
            plt.close(fig_stats)
        
        # Comparison insights
        with st.expander("📊 Comparison Insights"):
            if comp_info['both_found_solution']:
                st.write("**Both algorithms found a solution!**")
                
                if comp_info['bfs_is_shorter']:
                    if comp_info['path_length_difference'] == 0:
                        st.info("🎯 Both algorithms found paths of equal length!")
                    else:
                        st.info(f"🎯 BFS found a shorter path by {comp_info['path_length_difference']} cells.")
                else:
                    st.warning("⚠️ DFS happened to find a shorter path (this is not guaranteed).")
                
                cells_diff = comp_info['cells_visited_difference']
                if cells_diff > 0:
                    st.info(f"🔍 BFS visited {cells_diff} more cells than DFS.")
                elif cells_diff < 0:
                    st.info(f"🔍 DFS visited {abs(cells_diff)} more cells than BFS.")
                else:
                    st.info("🔍 Both algorithms visited the same number of cells.")
            
            elif dfs_data['success']:
                st.warning("Only DFS found a solution.")
            elif bfs_data['success']:
                st.warning("Only BFS found a solution.")
            else:
                st.error("Neither algorithm found a solution (maze might be unsolvable).")
    
    def _clear_maze_data(self):
        """
        Clear all maze-related data from session state.
        """
        st.session_state.maze_data = {
            'maze': None,
            'generator': None,
            'solver': None,
            'dfs_result': None,
            'bfs_result': None,
            'comparison_data': None
        }
        st.success("🧹 Maze data cleared!")
    
    @staticmethod
    def create_algorithm_explanation():
        """
        Create an educational section explaining the algorithms.
        """
        st.subheader("📚 Algorithm Explanations")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            ### 🌊 Breadth-First Search (BFS)
            
            **Concept**: BFS explores all positions at the current distance from the start 
            before moving to positions that are further away.
            
            **Data Structure**: Uses a queue (FIFO - First In, First Out)
            
            **Guarantees**: Always finds the shortest path if one exists
            
            **Space Complexity**: O(V) where V is the number of vertices
            
            **Time Complexity**: O(V + E) where E is the number of edges
            
            **Best Used When**: You need the shortest path and have enough memory
            """)
        
        with col2:
            st.markdown("""
            ### 🕳️ Depth-First Search (DFS)
            
            **Concept**: DFS explores as far as possible along each branch before 
            backtracking to explore other branches.
            
            **Data Structure**: Uses a stack (LIFO - Last In, First Out) or recursion
            
            **Guarantees**: Finds a solution if one exists, but not necessarily the shortest
            
            **Space Complexity**: O(h) where h is the maximum depth
            
            **Time Complexity**: O(V + E) where V is vertices and E is edges
            
            **Best Used When**: Memory is limited or you don't need the optimal solution
            """)
        
        st.markdown("""
        ---
        ### 🎯 Key Differences
        
        | Aspect | BFS | DFS |
        |--------|-----|-----|
        | **Path Quality** | Always shortest | May not be shortest |
        | **Memory Usage** | Higher (stores all frontier) | Lower (stores only current path) |
        | **Exploration Pattern** | Level by level | Deep first, then backtrack |
        | **Implementation** | Queue | Stack or Recursion |
        | **Completeness** | Complete (finds solution if exists) | Complete (finds solution if exists) |
        | **Optimality** | Optimal (shortest path) | Not optimal |
        """)


def create_maze_tab():
    """
    Create the maze functionality tab for the Streamlit application.
    """
    maze_program = MazeProgram()
    maze_program.create_maze_interface()
    
    # Add educational content
    with st.expander("📚 Learn About the Algorithms"):
        MazeProgram.create_algorithm_explanation()