# Orbit Wars solution write-up

I placed 290th of 4,729 teams in Kaggle's [Orbit Wars](https://www.kaggle.com/competitions/orbit-wars) competition, earning a bronze medal. This write-up covers the parameter-tuned agent that was one of my two final submissions. My other submission supplied the team's leaderboard score of 1121.3.

## Submitted agents

The planner builds on Slawek Biel’s [Producer agent](https://www.kaggle.com/code/slawekbiel/the-producer-agent) and [Orbit Wars utilities](https://www.kaggle.com/datasets/slawekbiel/producer-orbit-wars-utils). My contributions include the player-count tuning described below and, in the higher-scoring entry, additional scoring for static targets and opportunities created when fleets leave their source. See [NOTICE.md](NOTICE.md) for attribution.

| Kaggle submission | Final score | Python files |
| --- | ---: | --- |
| `53993960` | 1121.3 | [Team’s scoring agent](submissions/53993960) |
| `53889714` | 1086.2 | [Parameter-tuned agent evaluated below](submissions/53889714) |

Each directory contains the original Python entry point and all 13 submitted planner modules. Keep the `main.py` and `orbit_lite/` directory together. The Python code uses NumPy and PyTorch. The code has optional Rust library loaders. Neither Kaggle submission archive included those native libraries, so the public copies use the shipped Python fallback.

The [official Kaggle Solution Writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-parameter-tuning) appears on the team’s leaderboard row.

## Approach

I tuned separate settings for two-player and four-player games on a ProducerLite-based planner. The two-player settings cover search breadth, attack thresholds, and defensive timing. The four-player variant narrows the source search, shortens the early expansion phase, and enables a timing score. I kept the three-player settings from the baseline.

[configuration.py](configuration.py) contains the two sets of keyword overrides from the submitted entry point. They can be passed to `dataclasses.replace` with a compatible ProducerLite configuration.

## Local evaluation

I compared the candidate with two baselines on scattered seeds. The two-player comparison counts each draw as half a win.

| Baseline | Two-player wins, draws, losses | Draw-adjusted result | Four-player wins, draws, losses |
| --- | --- | ---: | --- |
| Earlier tuned baseline | 54, 5, 41 | 56.5% | 8, 27, 15 |
| Prior submitted version | 56, 3, 41 | 57.5% | 8, 27, 15 |

The local evaluation recorded no errors. The other final submission scored higher on Kaggle.

## Submission and attribution

Kaggle submission ID `53889714` recorded a score of 1086.2. Original archive SHA-256: `bf0307013bc3de4272c2ff109dbb7053a6086a22ec31aa4c10b323c7108a6486`.

The planner lineage uses Slawek Biel's [Producer agent](https://www.kaggle.com/code/slawekbiel/the-producer-agent) and [producer-orbit-wars-utils](https://www.kaggle.com/datasets/slawekbiel/producer-orbit-wars-utils). The settings in this repository require the compatible planner to run games. The original archive also contained the agent and its planner modules.

## License and notebook

See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md) for terms and upstream attribution. The write-up and settings are also available in the [Kaggle notebook](https://www.kaggle.com/code/nkforwork/orbit-wars-parameter-tuning).
