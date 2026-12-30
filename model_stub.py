import numpy as np
import random

class DummyPvpModel:

    IDX_ATTACK_STRENGTH = 7
    IDX_DIST_NORM = 15
    IDX_AIM_ERR_YAW = 16
    IDX_AIM_ERR_PITCH = 17

    REACH = 3.0

    def predict(self, obs: np.ndarray) -> dict:
        attack_cooldown = float(obs[self.IDX_ATTACK_STRENGTH])
        dist_blocks = float(obs[self.IDX_DIST_NORM]) * self.REACH

        err_yaw_deg = float(obs[self.IDX_AIM_ERR_YAW]) * 180.0
        err_pitch_deg = float(obs[self.IDX_AIM_ERR_PITCH]) * 90.0
        delta_yaw = float(np.clip(err_yaw_deg, -30.0, 30.0))
        delta_pitch = float(np.clip(err_pitch_deg, -20.0, 20.0))

        should_attack = int(attack_cooldown >= 1.0 and dist_blocks < 4.0)

        move_fb = 1 if dist_blocks > 2.8 else 0
        sprint = 1 if move_fb == 1 else 0

        return {
            "move_fb": move_fb if random.randint(1, 10) > 1 else random.randint(0, 2),
            "move_lr": 0 if random.randint(1, 5) > 1 else random.randint(1, 2),
            "jump": 0 if random.randint(0, 10) > 1 else 1,
            "shift": 0 if random.randint(0, 20) > 1 else 1,
            "sprint": sprint if random.randint(1, 10) > 1 else 1 - sprint,
            "attack": should_attack if random.randint(1, 5) > 1 else 1 - should_attack,
            "delta_yaw": np.array([delta_yaw], dtype=np.float32) + random.gauss(0, 0.1),
            "delta_pitch": np.array([delta_pitch], dtype=np.float32) + random.gauss(0, 0.1),
        }

    def act_batch(self, obs_batch: np.ndarray) -> dict[str, dict]:
        return {
            "agent_0": self.predict(obs_batch[0]),
            "agent_1": self.predict(obs_batch[1]),
        }
