"""E11 step 1b: how much do the first months of the lockdown depend on luck (E11 design 3.2)? Exploration group only.

Glasgow GD1501_A, 01/03 to 30/05/2020, after 104 recorded days: on 58% of these days the last week was quieter than every
week the network has learned. Twelve seeds for each of four ways to treat the mean of the last 7 days, "the level":
the network reads it (against the usual level, as a logarithm) or only has its inputs divided by it, and the inputs are
kept between their smallest and largest learned value or not. Everything else is the code of the system, which now
does the last of the four.
Usage: e11_step1b_seeds.py [--workers 4]
Output: outputs/e11/step1b_seeds.csv
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np
import pandas as pd

import e11_common as e11
from e11_common import e10
from src import day_ahead_network_training as training, day_ahead_networks as networks

DATASET, START, DAYS, SEEDS = "GD1501_A", pd.Timestamp("2020-03-01"), 91, (42, *range(1, 12))


def rules(reads_level, limited):
    """The two functions of the system that prepare the numbers, with either rule changed."""
    def learn_scales(values, names, target, inputs, level):
        scales = networks.learn_scales(values, names, target, inputs, level)
        if reads_level:
            place = names.index(level)
            size = np.log(networks.scaled_steps(values, scales)[1][..., 0])
            scales["log_mean"], scales["log_spread"] = float(size.mean()), float(size.std())
            seen = (size - scales["log_mean"]) / scales["log_spread"]
            scales["smallest"][place], scales["largest"][place] = float(seen.min()), float(seen.max())
        if not limited:
            scales["smallest"], scales["largest"] = [-np.inf] * len(names), [np.inf] * len(names)
        return scales

    def scaled_steps(values, scales, ops=np):
        steps, level = networks.scaled_steps(values, scales)
        if reads_level:
            place = scales["names"].index(scales["level"])
            seen = (np.log(level[..., 0]) - scales["log_mean"]) / scales["log_spread"]
            steps[..., place] = np.clip(seen, scales["smallest"][place], scales["largest"][place])
        return steps, level
    return learn_scales, scaled_steps


def one(task):
    network, seed, reads_level, limited = task
    data, (learn, scale) = e10.load(DATASET), rules(reads_level, limited)
    with patch.object(training, "learn_scales", learn), patch.object(training, "scaled_steps", scale):
        model = e11.fit(DATASET, network, START, seed)
    rows = e11.whole_days(DATASET).loc[START:START + (DAYS * 24 - 1) * pd.Timedelta(hours=1)]
    values, _names = networks.day_values(rows, model.scales["inputs"])
    steps, level = scale(values, model.scales)
    answers = np.asarray(model.model(steps.astype(np.float32), training=False))
    forecast = pd.Series(np.maximum(networks.forecasts(answers, level, model.scales).reshape(-1), 0), index=rows.index)
    hours = e10.scored_hours(data, START, START + DAYS * e11.DAY)
    return {"network": network, "seed": seed, "reads_level": reads_level, "limited": limited, "hours": len(hours),
            "wape": e10.wape(data.tables["new"].loc[hours, data.target], forecast[hours])}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=4)
    tasks = [(network, seed, reads_level, limited) for network in e11.NETWORKS for reads_level in (True, False)
             for limited in (False, True) for seed in SEEDS]
    with ProcessPoolExecutor(parser.parse_args().workers) as pool:
        table = pd.DataFrame(list(pool.map(one, tasks)))
    print(table.groupby(["network", "reads_level", "limited"], sort=False).wape.agg(["mean", "std", "min", "max"]).round(1).to_string())
    e11.save(table, "step1b_seeds.csv")


if __name__ == "__main__":
    main()
