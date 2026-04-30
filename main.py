from brain.pseudo_brain import PseudoBrain
from environment.pattern_env import PatternEnvironment
from trainer.trainer import Trainer
from evolution.evolution import evolve

population_size = 50

population = [PseudoBrain() for _ in range(population_size)]

env = PatternEnvironment()

trainer = Trainer(population, env)

for generation in range(100):
    scores = trainer.run_generation()
    population = evolve(population, scores)

    print(f"Generation {generation} best score: {max(scores)}")