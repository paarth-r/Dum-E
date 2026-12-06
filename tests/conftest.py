"""pybullet is an optional extra (``.[sim]``): the headless hardware runner doesn't install it.
Without it, skip the modules that import it at the top instead of failing collection."""

import importlib.util
import os

# A sag curve measured on a real arm (~/.dume/sag.json) must never change what the tests see.
os.environ["DUME_SAG_FILE"] = ""
os.environ["DUME_JOINT_TRIM_FILE"] = ""

collect_ignore = []
if importlib.util.find_spec("pybullet") is None:
    collect_ignore += [
        "test_grasp_sim.py",
        "test_sim_grasp.py",
        "test_sim_world.py",
        "test_input_keyboard.py",
    ]
