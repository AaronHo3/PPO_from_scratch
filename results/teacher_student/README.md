# Can the privileged agent teach a visual agent?

**Yes, mostly by making it learn faster.** With a teacher, a new visual agent reached the level of the
original visual agent after about 1M steps instead of 10M. It did not overtake its teacher.

![How the process works](../../assets/teacher-student-diagram.png)

## Setup

| Agent | Training | Annealing |
|---|---|:---:|
| Teacher | 10M steps of self-play, reading exact positions (finished earlier, never changed here) | no |
| Student | 2M steps copying the teacher, then 8M steps of PPO self-play | no |
| No teacher | 10M steps of PPO self-play | no |
| Original visual agent | 10M steps of PPO self-play (finished earlier) | yes |

The last three use the same network and see only pixels. While copying, the student plays both sides and the
teacher scores every position it reaches, so it is corrected on its own mistakes (this is known as DAgger).

## Results

60 games per match (20 against random moves). Margins are the average points difference with a 95% range.
Games that hit the 5,000-decision limit are counted by the score at that point.

| Against | Student after copying (2M) | Student after PPO (10M) | No teacher (10M) |
|---|:---:|:---:|:---:|
| Random moves | 60 of 60, +20.0 | 20 of 20, +20.1 | 20 of 20, +20.2 |
| Original visual agent | 42 of 60, +2.4 [+0.9, +3.9] | 51 of 60, +5.2 [+3.6, +6.7] | 8 of 60, -5.7 [-7.0, -4.3] |
| Teacher | 12 of 60, -5.0 [-6.7, -3.2] | 17 of 60, -3.9 [-5.4, -2.3] | 2 of 60, -11.5 [-12.6, -10.3] |
| Student after copying | | 42 of 60, +3.3 [+1.8, +4.8] | 17 of 60, -4.1 [-5.9, -2.3] |
| No teacher | | 52 of 60, +6.8 [+5.2, +8.4] | |

![Learning curves](learning_curve.png)

## What we learned

1. **The teacher helped.** With the same network, steps and settings, the student beat the no-teacher agent in
   52 of 60 games. Even the 2M-step student beat the 10M-step no-teacher agent in 43 of 60.
2. **PPO added a smaller improvement.** The final student beat its own 2M-step version in 42 of 60 games.

## What did not work

- **The student did not overtake its teacher.** PPO moved the margin from -5.0 to -3.9, but the ranges overlap,
  so this may not be a real gain.
- **PPO seemed to make the student worse at first.** In the 20-game checks its margin fell from about +1 to -3
  in the first 1M steps of PPO, and it was not clearly ahead again until about 7M steps of PPO.
- **Turning annealing off did not help the visual agent.** The no-teacher agent lost to the original, which is
  the same setup with annealing, in 52 of 60 games. It had helped the privileged agent in our 2M-step tests.

## Limits

Each agent here was trained once. The ranges cover luck in the games, not luck in training, so the annealing
result especially needs more seeds. The teacher was one of three trained agents.

## Evidence

- Scores: `copy.json`, `improve.json`, `scratch.json`. Settings, logs and weights: `experiments/teacher_student/`
- Videos in `assets/`: `student-before-teaching.mp4` (2-21 vs teacher), `student-after-copying.mp4` (14-21 vs
  teacher), `student-vs-visual.mp4` (2M student, 21-14), `student-final-vs-visual.mp4` (20-21, one of its rarer
  losses), `student-final-vs-teacher.mp4` (15-21), `student-final-vs-no-teacher.mp4` (21-18)

## Reproduce

```bash
uv run teach.py copy
uv run teach.py improve --start experiments/teacher_student/copy/seed_0/agent.pt --steps 8000000
uv run teach.py scratch --steps 10000000
uv run python -m diagnostics.teaching improve
```
