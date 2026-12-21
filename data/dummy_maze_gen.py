"""Render one random maze to test_maze.png and print its optimal first action."""

from data.generator import ACTION_NAMES, MazeTransitionGenerator
from data.renderer import MazeRenderer

if __name__ == "__main__":
    gen = MazeTransitionGenerator(grid_size=11, seed=0)
    renderer = MazeRenderer(grid_size=11, image_size=(132, 132))
    samples = gen.generate_policy_samples()
    first = samples[0]
    renderer.render(first["maze"], first["start"], first["exit"]).save("test_maze.png")
    print(f"{len(samples)} samples | start {first['start']} | exit {first['exit']} | action {ACTION_NAMES[first['label']]}")
