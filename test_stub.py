from concurrent.futures import ThreadPoolExecutor

import route_pb2
from pvp_env import BridgeClosed, PvpBridge, PvpEnv
from model_stub import DummyPvpModel

NUM_INSTANCES = 6
SETTINGS = route_pb2.MatchSettings(
    numMatches=25,
    maxTicks=2400,
    rx=20,
    rz=20,
    naturalRegen=False,
    height=8,
)

def main():
    model = DummyPvpModel()
    with PvpBridge(target_addr="0.0.0.0:50051", settings=SETTINGS, num_instances=NUM_INSTANCES) as bridge:
        instance_ids = bridge.wait_for_instances()
        envs = [
            PvpEnv(bridge=bridge, instance_id=inst_id, match_id=m, settings=SETTINGS)
            for inst_id in instance_ids
            for m in range(SETTINGS.numMatches)
        ]

        def run_match(match_id, env):
            try:
                obs = env.reset()[0]
                while True:
                    actions = {agent: model.predict(obs[agent]) for agent in env.agents}
                    obs, rewards, terms, truncates, _ = env.step(actions)

                    if not env.agents:
                        # print(f"[Match {match_id}] Episode finished | Final rewards: {rewards}", flush=True)
                        obs, _ = env.reset()
            except BridgeClosed:
                return

        executor = ThreadPoolExecutor(max_workers=len(envs))
        try:
            futures = [
                executor.submit(run_match, match_id, env)
                for match_id, env in enumerate(envs)
            ]
            for future in futures:
                future.result()
        except KeyboardInterrupt:
            print("Stopping matches...", flush=True)
        finally:
            bridge.close()
            executor.shutdown(wait=True, cancel_futures=True)

if __name__ == "__main__":
    main()
