import numpy as np
import pandas as pd
import pytest

from tracer.retraining import DELAYS, POLICIES, choose_models, replay


def always(trained_to, step):
    return True


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("delay", DELAYS)
def test_models_only_use_labels_that_have_arrived(policy, delay):
    for step, trained_to in choose_models(policy, delay, always).items():
        assert trained_to == 34 or trained_to <= step - 1 - delay


def test_never_and_schedules():
    assert set(choose_models("never", 0, always).values()) == {34}
    assert choose_models("every step", 0, always)[49] == 48
    assert choose_models("every step", 2, always)[49] == 46
    four = choose_models("every 4 steps", 0, always)
    assert [four[s] for s in (35, 38, 39, 42, 43)] == [34, 34, 38, 38, 42]


@pytest.mark.parametrize("delay", DELAYS)
def test_alarm_retrains_once_the_bad_step_has_labels(delay):
    used = choose_models("alarm", delay, lambda trained_to, step: step == 43)
    assert used[43 + delay] == 34
    assert used[44 + delay] == 43


def test_alarm_is_judged_on_the_model_that_was_deployed():
    asked = []
    choose_models("alarm", 1, lambda *args: asked.append(args) or args[1] == 36)
    assert (34, 38) not in asked  # by step 38 the model trained to 36 was in use
    assert (36, 38) in asked


def test_replay_refuses_scores_from_seen_steps():
    test = pd.DataFrame({"step": [35, 36]})
    models = {34: (0.5, np.array([0.9, 0.1])), 35: (0.5, np.array([np.nan, 0.8]))}
    scores, flagged = replay(test, models, {35: 34, 36: 35})
    assert scores.tolist() == [0.9, 0.8] and flagged.all()
    with pytest.raises(ValueError, match="trained on"):
        replay(test, models, {35: 35, 36: 35})
