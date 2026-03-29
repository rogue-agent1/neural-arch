#!/usr/bin/env python3
"""Neural Architecture Search — evolve network topologies."""
import sys, random, math

class Layer:
    def __init__(self, ltype, units, activation="relu"):
        self.type,self.units,self.activation = ltype,units,activation
    def __repr__(self): return f"{self.type}({self.units},{self.activation})"
    def param_count(self, input_size):
        if self.type == "dense": return input_size * self.units + self.units
        if self.type == "conv": return 9 * input_size * self.units + self.units
        return 0

class Architecture:
    def __init__(self, layers=None): self.layers = layers or []; self.fitness = 0
    def total_params(self):
        total = 0; prev = 784
        for l in self.layers: total += l.param_count(prev); prev = l.units
        return total
    def mutate(self):
        arch = Architecture([Layer(l.type, l.units, l.activation) for l in self.layers])
        r = random.random()
        if r < 0.3 and len(arch.layers) < 8:
            arch.layers.insert(random.randint(0, len(arch.layers)),
                Layer(random.choice(["dense","conv"]), random.choice([32,64,128,256]), random.choice(["relu","tanh","gelu"])))
        elif r < 0.6 and arch.layers:
            i = random.randint(0, len(arch.layers)-1)
            arch.layers[i].units = random.choice([32,64,128,256,512])
        elif r < 0.8 and len(arch.layers) > 1:
            arch.layers.pop(random.randint(0, len(arch.layers)-1))
        else:
            if arch.layers:
                i = random.randint(0, len(arch.layers)-1)
                arch.layers[i].activation = random.choice(["relu","tanh","gelu","swish"])
        return arch
    def evaluate(self):
        depth_score = min(len(self.layers)/5, 1.0) * 0.3
        param_score = min(self.total_params()/100000, 1.0) * 0.3
        variety = len(set(l.type for l in self.layers)) / 2 * 0.2
        act_variety = len(set(l.activation for l in self.layers)) / 4 * 0.2
        self.fitness = depth_score + param_score + variety + act_variety + random.uniform(-0.1, 0.1)
        return self.fitness

class NAS:
    def __init__(self, pop_size=20): self.pop_size = pop_size
    def search(self, generations=10):
        pop = [Architecture([Layer("dense", random.choice([64,128,256])) for _ in range(random.randint(1,4))]) for _ in range(self.pop_size)]
        for gen in range(generations):
            for arch in pop: arch.evaluate()
            pop.sort(key=lambda a: a.fitness, reverse=True)
            top = pop[:self.pop_size//2]
            children = [a.mutate() for a in top]
            pop = top + children
        pop.sort(key=lambda a: a.fitness, reverse=True)
        return pop[0]

def main():
    random.seed(42); nas = NAS(20)
    best = nas.search(15)
    print(f"Best architecture (fitness={best.fitness:.3f}):")
    for i, l in enumerate(best.layers): print(f"  Layer {i}: {l}")
    print(f"  Total params: {best.total_params():,}")

if __name__ == "__main__": main()
