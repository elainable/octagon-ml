# octagon-ml

What if you trained a training recipe the way a UFC gym trains a fighter?

octagon-ml searches for a better way to train a small neural network: its
optimizer, its learning-rate game plan and its activation function. The
search runs like a fight gym. A champion defends its title against
challengers, coaches correct the fighters, sparring partners change every
round, and a fighter who wins by KO gets bolder.

On a 1D fluid (Burgers' equation) the gym finds a recipe that cuts the
prediction error of the network about **4× below Adam with a tuned learning
rate**, measured on starts it never trained on. Across 20 independent
searches it keeps finding the same kind of activation function and the same
game plan.

Everything is written in [elc](https://github.com/elainable/elc), a C-like
language that compiles to C99: the fluid simulator, the networks and their
hand-derived backprop, the search, and the windows below.

![the gym, live: every way of searching, round after round](docs/watch.png)

## The gym

| UFC | here |
|---|---|
| fighter | a training recipe: Adam plus a small learned correction, a learning-rate plan, A's activation |
| the fight | train the network A with the recipe; the lower its loss, the better |
| champion vs challenger | the champion's clone, changed by a coach, fights the champion; the winner keeps the title |
| coach | ES (evolution strategies): try small changes, move toward what scored better |
| several coaches | one for the optimizer, one for A's activation `tanh(gain·z) + leak·z` |
| game plan | the learning rate goes from a start value to an end value over the run |
| sparring partners | the network's random starts; new ones every round, so nobody wins by memorizing a few |
| hard sparring | of 8 new partners, fight the 2 the champion struggles with most |
| KO vs decision | any win takes the title; a KO (a big margin) makes the next challenger's step 1.5× bolder, a loss calms it back down |

The network A is the "student": a tiny net (385 weights) that sees a cell of
the fluid and its 2 neighbors on each side and predicts how the cell changes in
0.1 s. The same net runs at every cell, like a learned finite-difference
scheme. It learns from a Burgers simulator (finite volumes, Rusanov flux) that
forms shocks.

![the simulator (white) and three predictors on a start none of them saw](docs/race.png)

## Results

Scores are the mean log10 of A's loss (lower is better), on starts no search
ever used. Every search starts from Adam with its learning rate tuned for this
task (x8 of 0.001, the best of x1 to x16). A difference counts only beyond 2
standard errors, seed by seed.

**20 searches each, 40 generations, A trained for 200 steps** (`octagon bold 20 40 200`):

| | unseen score | vs tuned Adam |
|---|---|---|
| Adam, lr tuned | -3.807 | |
| gym: new partners, hard sparring, game plan, activation coach | -4.251 ± 0.027 | -0.444 (≈ 2.8× lower error) |
| same, and a KO makes the fighter bolder | **-4.403 ± 0.038** | **-0.597 (≈ 4× lower error)** |

- Bold beats the same gym without it by -0.152 ± 0.035, in 16 of 20 searches.
- It is not only the activation. Adam with the champion's own activation and
  its learning rate tuned again for it scores -4.274 ± 0.017; the bold
  champion still beats it by -0.130 ± 0.031.
- The searches agree. Most champions end with an activation
  `tanh(g·z) - l·z` whose `l` is most of `g` (`l` ≥ 0.8 in 15 of 20 searches
  without boldness and 18 of 20 with it; `g` from 1.2 to 3.3): tanh with most
  of its straight part taken out. And most end their learning rate lower than
  they start it (15 of 20 without boldness, 14 of 20 with it).

### What did not work

The first idea was a ladder: a beaten champion is not thrown away but
becomes the coach of the next challengers (and, in `ladder-down`, a coach
whose fighter loses steps back down). Against throwing them away, with the
meta learning rate tuned fairly, it made no difference (`octagon duel`). The
likely reason: being good at training the fluid net (385 weights, exact
gradients) is a different sport from training an optimizer (25 weights, noisy
ES estimates), so nothing carries over.

A "second" (a coach that gets a first-order meta-gradient instead of ES, at
a quarter of the cost) points the wrong way at the tuned learning rate
(cosine -0.77 with ES, `octagon gradcheck`). Letting the fighter overrule it,
by sparring with the advice and with its opposite, makes it as good as ES on
the searched starts, but it never found the activation.

Wins by decision that need a rematch (`octagon judged`) made champions more
solid but slowed down big changes of style; overall the same.

## Build

Needs [elc](https://github.com/elainable/elc) (`elcc` in `PATH`), gcc,
[raylib](https://www.raylib.com/) for the windows, and glibc's libmvec. The
Makefile builds with `-march=native`; the network's tanh runs four at a time
with AVX2.

```
make
build/octagon
```

## Commands

```
build/octagon watch [full|ladder] [generations] [horizon]   a bench drawn as it runs, round after round
build/octagon bold [seeds] [generations] [horizon]          the headline result
build/octagon baseline [seeds] [generations] [horizon]      against Adam re-tuned for the found activation
build/octagon full [seeds] [generations] [horizon]          old way vs everything, and the ladders
build/octagon flow [steps]                                   train the predictors once and save them
build/octagon race [seed]                                    the simulator and every predictor, side by side
build/octagon view [seed]                                    the fluid simulator alone
```

`build/octagon` with no command lists the rest (the ladder, coach, partner and
judging benches, and a spring PINN where it all started).

## Files

| | |
|---|---|
| `src/octagon_search.elc` | the gym: champion, challenger, coaches, ladders, sparring, KO and decision |
| `src/octagon_opt.elc` | a fighter: the optimizer, its game plan and A's activation |
| `src/octagon_trial.elc` | scoring a fighter by training A with it |
| `src/octagon_bench.elc` | every bench and its statistics |
| `src/octagon_burgers.elc` | the fluid simulator |
| `src/octagon_flow_local.elc` | A, the local net, with its backprop |
| `src/octagon_watch.elc`, `octagon_race.elc`, `octagon_view.elc` | the windows |

## Limits

One small problem, a tiny network and short training runs. Whether the found
activation and plan help on larger grids, other equations or longer training
is not tested yet.

## How it was made

Made by yaeju and Claude (Anthropic) together, in one long day.

The ideas and every rule of the gym (champions, the ladder, seconds,
sparring, hard partners, KO and decision) are yaeju's, mostly worked out by
thinking about how UFC fighters train. Claude wrote most of the code and
worked out how to turn each rule into something that runs: the Burgers
simulator, the networks' hand-derived backprop, the ES coach and the second's
gradient, the benches and their statistics, the windows and the SIMD speedup.
yaeju decided what to test next by watching the benches run.

## License

MIT
