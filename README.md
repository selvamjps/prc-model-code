# Predicting the Ripple Effect: Refactored System

This project is a modularized version of the `Predicting_The_Ripple_Effect_V10.ipynb` notebook. It provides a system to predict the ripple effect of code changes in microservice architectures using Knowledge Graphs and Neural Ranking.

## Features
- **AST Parsing**: Extract service topology from Java (Spring Boot) and JavaScript (React) codebases.
- **Knowledge Graph**: Build a unified graph representation of services, files, types, and functions.
- **Neural Ripple Prediction**: A deep learning model that ranks functions based on their likelihood of being impacted by a given change query.
- **Enhanced Negative Sampling**: Graph-aware negative mining to improve model robustness.
- **Dynamic Filtering**: Metadata-based post-filtering to refine prediction results.

## Project Structure
- `core/`: Core modules for parsing, embedding, training, and inference.
- `main.py`: Main entry point for the entire pipeline.
- `requirements.txt`: Python dependencies.

## Setup
1. Clone your target repository into the project directory.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the analysis:
   ```bash
   python main.py
   ```

## Usage
The `main.py` script performs the following steps:
1. Parses the source code to build a structural topology.
2. Constructs a Knowledge Graph from the topology.
3. Generates synthetic training queries based on the graph structure.
4. Computes semantic (CodeBERT) and structural (GAT) embeddings.
5. Trains the `RipplePredictor` model.
6. Performs a sample inference to demonstrate the results.
