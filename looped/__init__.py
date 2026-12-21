"""A looped transformer that learns to solve mazes and keeps solving them at sizes it never saw.

One small block of local attention is applied over and over. Each pass can only move
information a cell or two, like one step of breadth-first search, and nothing in the model
depends on the grid size, so a bigger maze just needs more passes.
"""
