# k-NEAT

Minimizing active sensors for *k*-coverage and connectivity using NeuroEvolution of Augmenting Topologies (NEAT).

![The best network from each generation of a 150-generation k-NEAT run, growing hidden nodes and connections](docs/k-neat.gif)

This was an early experiment from my NSF REU in July 2024, before I built [MAGIk](https://github.com/Kellen10/MAGIk). The problem is the same: you have a field full of randomly placed wireless sensors, and you want as few of them switched on as possible while every point is still covered by at least *k* sensors and the active ones can still reach each other.

The difference is the approach. MAGIk searches for a good on/off pattern directly. k-NEAT instead evolves a small neural network that every sensor runs on its own. Each sensor looks at its surroundings and decides for itself whether to move and whether to stay on. NEAT starts with the simplest possible network and adds nodes and connections over the generations, which is what the GIF shows.

## The network

For each sensor, the network gets 6 inputs:

| Input | What it is |
|---|---|
| `x`, `y` | where the sensor is |
| local coverage | how covered the area around it already is (capped at *k*) |
| gap x, gap y | the nearest spot in its range that isn't *k*-covered yet |
| neighbors | how many other sensors it can talk to |

And it gives 3 outputs: how far to move in x, how far to move in y, and whether to stay on.

## Scoring

Every network is tried on a 50 × 50 field with 100 sensors (sensing range 10, communication range 20, *k* = 2). Its score mixes connectivity (0.33), *k*-coverage (0.35), plain coverage (0.31), and the share of sensors it switched off (1.0). Hitting full connectivity or full coverage multiplies that term by 100, so a network that keeps the field covered always beats one that doesn't, no matter how many sensors the other one turned off.

Each generation gets a freshly generated random field, so a network can't just memorize one layout. That's also why the fitness line in the GIF jumps around instead of climbing smoothly.

## Where it stands

Honestly, this turned out to be a little out of scope for a 10-week REU. The early results weren't beating existing methods, so I shelved it and put my time into MAGIk instead. I still think there's something here, and I plan to come back to it with more time (and more compute).

## Running it

```bash
pip install neat-python numpy matplotlib
python k-NEAT.py
```

It runs 300 generations with a population of 100 (`config-feedforward.txt` has all the NEAT settings), prints every network's score as it goes, and plots average and best fitness at the end. It's slow, about 10 seconds a generation on my laptop.

## Files

| File | What it is |
|---|---|
| `k-NEAT.py` | Sensor model, the network's inputs, fitness function, and the NEAT loop |
| `config-feedforward.txt` | NEAT settings: population, mutation rates, network size |
| `docs/k-neat.gif` | The best network from each of 150 generations of an actual run |
