# octagon-ml

What if you trained a training recipe the way a UFC gym trains a fighter?

octagon-ml searches for a better way to train a small neural network: its
optimizer, its learning-rate game plan and its activation function. The
search runs like a fight gym. A champion defends its title against
challengers, coaches correct the fighters, sparring partners change every
round, a fighter who wins by KO gets bolder, and before every fight the
fighter goes through its counters in its head.

On a 1D fluid (Burgers' equation) the gym finds a recipe that cuts the
prediction error of the network about **4× below Adam with a tuned learning
rate**, measured on starts it never trained on (20 searches), and about 4.4×
with image training in a first short run (5 searches). Across independent
searches, and on a second equation (KdV), it keeps finding the same kind of
activation function.

The honest catch: plain random search over the same knobs, with the same
budget, does as well (about 6.7× below tuned Adam), and so far no way of
running the gym beats it. What holds up is the shape the searches find, not
the gym's way of finding it ([against random search](#against-random-search)).

Everything is written in [elc](https://github.com/elainable/elc), a C-like
language that compiles to C99: the fluid simulator, the networks and their
hand-derived backprop, the search, and the windows below.

![three gym fighters against random search, live, round after round](docs/watch.gif)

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
| image training | before the fight, five counters to the coach's advice (all of it, all of it harder, only the game plan, only the activation, only the optimizer) are fought in the fighter's head, in half-length fights against tonight's partners |
| trusting your head | the best imagined counter fights for real beside the coach's plain challenger, never instead of it, so imagining wrong costs nothing; what imagined fights turned out to mean in real ones is learned as the search goes |
| chances and fight night | a camp tries several challengers on the sparring partners; its best then fights the champion for the title on partners neither has met, so a lucky camp does not take it |
| The Shapeshifter | some of the camp's tries keep the skills and draw a whole new body (A's activation) |
| Back Spin | some of the camp's tries keep everything and swing to a whole new game plan; a KO makes it bolder by how big the KO was |

The network A is the "student": a tiny net (385 weights) that sees a cell of
the fluid and its 2 neighbors on each side and predicts how the cell changes in
0.1 s. The same net runs at every cell, like a learned finite-difference
scheme. It learns from a fluid simulator: Burgers (finite volumes, Rusanov flux),
where waves steepen into shocks, or KdV (the Zabusky–Kruskal setup), where
they break up into solitons.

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

### Image training

**5 searches each, 40 generations** (`octagon calibrate`), a first look:

| | unseen score | vs tuned Adam |
|---|---|---|
| bold gym | -4.314 ± 0.058 | -0.508 |
| bold gym with image training | **-4.454 ± 0.052** | **-0.648 (≈ 4.4× lower error)** |

It won 4 of 5 searches (-0.140 ± 0.089, not yet beyond 2 standard errors) and
its searches spread far less (± 0.019 on the searched starts against
± 0.078). Its champions beat Adam re-tuned for their own activation by
-0.180 ± 0.061. The learned imagination predicts a real fight's score from an
imagined one about 9× better than guessing, and it learned to weigh the late
half of an imagined fight over the early one.

### A second equation: KdV

**20 searches each, 40 generations** (`octagon bold 20 40 200 kdv`). KdV is
harder: the plain predictors fall apart after a few seconds.

![KdV: smooth waves break up into solitons that pass through each other](docs/kdv.png)

| | unseen score | vs tuned Adam |
|---|---|---|
| Adam, lr tuned | -2.854 | |
| gym | -3.114 ± 0.009 | -0.260 (≈ 1.8× lower error) |
| bold gym | -3.117 ± 0.010 | -0.263 |

On KdV boldness makes no difference (11 of 20). The champions again beat Adam
re-tuned for their own activation (-0.033 ± 0.006), and they find the same
kind of activation as on Burgers: `l` ≥ 0.8 in all 20 searches.

### Against random search

**5 searches each, 40 generations, the same knobs and the same number of
fights** (`octagon random`, `scout`, `talent`, `leaps`). Random search
draws a whole recipe (game plan and activation) at random every time and
keeps the best.

| | unseen score | vs tuned Adam |
|---|---|---|
| Adam, lr tuned | -3.807 | |
| bold gym | -4.314 ± 0.058 | -0.508 |
| talent: random bodies, skills trained in the gym | -4.533 ± 0.031 | -0.726 |
| The Shapeshifter: body leaps | -4.487 ± 0.041 | -0.681 |
| Back Spin: game-plan leaps | -4.590 ± 0.025 | -0.783 |
| **random search** | **-4.635 ± 0.016** | **-0.828 (≈ 6.7× lower error)** |
| scout half with random search, train the best in the gym | -4.663 ± 0.022 | -0.857 |

- Random search beats the bold gym (-0.321 ± 0.055) and The Shapeshifter
  (-0.148 ± 0.040). Back Spin and scout + gym are the same as it, within
  2 standard errors.
- The knobs carry most of the gain: the game plan and the activation. They
  are few, and with few knobs drawing at random is hard to beat. Every
  champion still beats Adam re-tuned for its own activation (Back Spin by
  -0.242 ± 0.061), so the game plan matters, not only the activation.
- Random search lands on the same shape as the gym: an activation with
  most of its straight part taken out, and a learning rate that starts high
  and ends low. That shape is the finding.
- Recording every leap (`octagon jumps`) showed why The Shapeshifter stalls: most
  big leaps were game-plan changes, which its body leaps never make. Back
  Spin's leaps go after exactly those, and close most of the gap.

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

Rankings (contenders under the champion, a league among the top, monsters
skipping the line), scoring fights round by round with stoppages, and
composure (a step that shortens when the loss suddenly jumps) did not make
the champion any stronger, and were taken out. So were a zombie's walk
forward (a loss only halves the boldness) together with pushing on the way
the last win went: in a run cut short, they did worse than Back Spin in 3 of
4 searches. So was the first image
training: short imagined fights only see who starts fast, and letting the
imagined pick replace the plain challenger made a wrong guess costly.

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
build/octagon watch [full|ladder|scout|ko|legends] [generations] [horizon] [eq]
                                                                 a bench drawn as it runs, round after round
build/octagon bold [seeds] [generations] [horizon] [eq]          the headline result
build/octagon calibrate [seeds] [generations] [horizon] [eq]     image training against the bold gym (about 2 minutes)
build/octagon baseline [seeds] [generations] [horizon] [eq]      against Adam re-tuned for the found activation
build/octagon random [seeds] [generations] [horizon] [eq]        the bold gym against random search
build/octagon leaps [seeds] [generations] [horizon] [eq]         The Shapeshifter and Back Spin against random search
build/octagon jumps [seeds] [generations] [horizon] [eq]         every leap a champion makes, and what changed
build/octagon full [seeds] [generations] [horizon] [eq]          old way vs everything, and the ladders
build/octagon flow [steps] [eq]                                   train the predictors once and save them
build/octagon race [seed] [eq]                                    the simulator and every predictor, side by side
build/octagon view [seed] [eq]                                    the fluid simulator alone
```

`eq` is `burgers` (the default) or `kdv`. `build/octagon` with no command
lists the rest (the ladder, coach, partner, judging, scouting and KO benches,
and a spring PINN where it all started).

## Files

| | |
|---|---|
| `src/octagon_search.elc` | the gym: champion, challenger, coaches, ladders, sparring, KO and decision, image training, chances and leaps, random search |
| `src/octagon_opt.elc` | a fighter: the optimizer, its game plan and A's activation |
| `src/octagon_trial.elc` | scoring a fighter by training A with it |
| `src/octagon_bench.elc` | every bench and its statistics |
| `src/octagon_fluid.elc` | the fluid simulator: Burgers and KdV |
| `src/octagon_flow_local.elc` | A, the local net, with its backprop |
| `src/octagon_watch.elc`, `octagon_race.elc`, `octagon_view.elc` | the windows |

## Limits

Two small 1D problems, a tiny network and short training runs. Whether the
found activation and plan help on larger grids, in 2D or 3D, or over longer
training is not tested yet. The image training and random search numbers come
from 5 searches. With more knobs (a freer activation, more of the optimizer)
random search should get weaker and a coach that knows which way to go
stronger; that is not tested yet either.

## How it was made

Made by yaeju and Claude (Anthropic) together.

The ideas and every rule of the gym (champions, the ladder, seconds,
sparring, hard partners, KO and decision, image training that only ever adds
a chance and is about counters, chances to grow, body and game-plan
leaps) are yaeju's, mostly worked out by
thinking about how UFC fighters train. Claude wrote most of the code and
worked out how to turn each rule into something that runs: the Burgers and
KdV simulators, the networks' hand-derived backprop, the ES coach and the second's
gradient, the benches and their statistics, the windows and the SIMD speedup.
yaeju decided what to test next by watching the benches run.

## License

MIT
