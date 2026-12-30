import math
from concurrent import futures
from typing import NamedTuple
import threading
import queue

import grpc
from pettingzoo import ParallelEnv
from gymnasium import spaces
import route_pb2
import route_pb2_grpc

import numpy as np

class ObsAux(NamedTuple):
    dist_3d: float
    cos_err: float


class BridgeClosed(Exception):
    pass


class PvpBridge(route_pb2_grpc.RouteServicer):
    def __init__(self, target_addr: str, settings: route_pb2.MatchSettings, num_instances: int = 1):
        self.target_addr = target_addr
        self.settings = settings
        self.num_instances = num_instances
        self._closed = threading.Event()
        self._lock = threading.Lock()
        self._all_connected = threading.Event()

        self.instance_ids: list[str] = []
        self.obs_queues: dict[tuple[str, int], queue.Queue] = {}
        self.act_queues: dict[tuple[str, int], queue.Queue] = {}

        self.server = grpc.server(futures.ThreadPoolExecutor(max_workers=max(4, num_instances * 2)))
        route_pb2_grpc.add_RouteServicer_to_server(self, self.server)
        self.server.add_insecure_port(self.target_addr)
        self.server.start()

    def Init(self, request: route_pb2.Registration, context: grpc.ServicerContext) -> route_pb2.MatchSettings:
        inst_id = request.instanceId
        with self._lock:
            if inst_id not in self.instance_ids:
                self.instance_ids.append(inst_id)
                for m in range(self.settings.numMatches):
                    self.obs_queues[(inst_id, m)] = queue.Queue(maxsize=1)
                    self.act_queues[(inst_id, m)] = queue.Queue(maxsize=1)
                print(
                    f"Java instance connected ({len(self.instance_ids)}/{self.num_instances}: "
                    f"instanceId='{inst_id}') -> sending config",
                    flush=True,
                )
                if len(self.instance_ids) >= self.num_instances:
                    self._all_connected.set()
            else:
                print(f"Java instance reconnected (instanceId='{inst_id}') -> sending config", flush=True)
        return self.settings

    def wait_for_instances(self) -> list[str]:
        while not self._closed.is_set():
            if self._all_connected.wait(timeout=0.1):
                with self._lock:
                    return list(self.instance_ids)
        raise BridgeClosed

    def PollInput(self, batchObservation: route_pb2.BatchObservation, context: grpc.ServicerContext) -> route_pb2.BatchInput:
        inst_id = batchObservation.instanceId
        active_keys: list[tuple[str, int]] = []

        for match_obs in batchObservation.matchObservations:
            key = (inst_id, match_obs.matchId)
            obs_q = self.obs_queues.get(key)
            if obs_q is not None:
                while not self._closed.is_set() and context.is_active():
                    try:
                        obs_q.put(match_obs, timeout=0.1)
                        active_keys.append(key)
                        break
                    except queue.Full:
                        continue

        match_inputs = []
        for key in active_keys:
            act_q = self.act_queues[key]
            while not self._closed.is_set() and context.is_active():
                try:
                    match_inputs.append(act_q.get(timeout=0.1))
                    break
                except queue.Empty:
                    continue

        return route_pb2.BatchInput(
            instanceId=inst_id,
            matchInputs=match_inputs,
        )

    def close(self):
        if self._closed.is_set():
            return
        self._closed.set()
        done_event = self.server.stop(grace=0)
        done_event.wait(timeout=1.0)

    def receive_observation(self, instance_id: str, match_id: int) -> route_pb2.MatchObservation:
        obs_queue = self.obs_queues[(instance_id, match_id)]
        while not self._closed.is_set():
            try:
                return obs_queue.get(timeout=0.1)
            except queue.Empty:
                continue
        raise BridgeClosed

    def send_input(self, instance_id: str, match_id: int, match_input: route_pb2.MatchInput) -> None:
        act_queue = self.act_queues[(instance_id, match_id)]
        while not self._closed.is_set():
            try:
                act_queue.put(match_input, timeout=0.1)
                return
            except queue.Full:
                continue
        raise BridgeClosed

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class PvpEnv(ParallelEnv):
    metadata = {"render_modes": [], "name": "pvp_env_v0"}

    REACH = 3.0
    WALL_CLAMP = 10.0
    TORSO_OFFSET_Y = 0.9
    EYE_HEIGHT = 1.62
    MAX_YAW_DELTA = 30.0
    MAX_PITCH_DELTA = 20.0

    def __init__(self, bridge: PvpBridge, instance_id: str, match_id: int, settings: route_pb2.MatchSettings):
        super().__init__()
        self.instance_id = instance_id
        self.match_id = match_id
        self.max_ticks = settings.maxTicks
        self.bridge = bridge

        self._needs_reset = False

        self.possible_agents = ["agent_0", "agent_1"]
        self.agents = []
        self.agent_ids: dict[str, int] = {}

        self._action_space = spaces.Dict({
            "move_fb": spaces.Discrete(3),  # 0: nothing, 1: forward, 2: backward
            "move_lr": spaces.Discrete(3),  # 0: nothing, 1: left, 2: right
            "jump": spaces.Discrete(2),
            "shift": spaces.Discrete(2),
            "sprint": spaces.Discrete(2),
            "attack": spaces.Discrete(2),
            "delta_yaw": spaces.Box(-self.MAX_YAW_DELTA, self.MAX_YAW_DELTA, shape=(1,), dtype=np.float32),
            "delta_pitch": spaces.Box(-self.MAX_PITCH_DELTA, self.MAX_PITCH_DELTA, shape=(1,), dtype=np.float32),
        })

        self._observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(31,), dtype=np.float32
        )

        self.prev_raw: dict[str, route_pb2.AgentObservation] = {}
        self.prev_aux: dict[str, ObsAux] = {}

    def observation_space(self, agent: str):
        return self._observation_space

    def action_space(self, agent: str):
        return self._action_space

    @staticmethod
    def _to_local_yaw(dx: float, dz: float, yaw_deg: float) -> tuple[float, float]:
        """Rotates world XZ vector into player's local yaw frame (strafe, forward)."""
        rad = math.radians(yaw_deg)
        sin_y, cos_y = math.sin(rad), math.cos(rad)
        forward = -dx * sin_y + dz * cos_y
        strafe = -dx * cos_y - dz * sin_y
        return strafe, forward

    @staticmethod
    def _clamp(val: float, low: float, high: float) -> float:
        return max(low, min(high, val))

    def _build_obs(
        self,
        me: route_pb2.AgentObservation,
        opp: route_pb2.AgentObservation,
        arena: route_pb2.ArenaObservation,
    ) -> tuple[np.ndarray, ObsAux]:
        # Self observation
        local_vx, local_vz = self._to_local_yaw(me.vx, me.vz, me.yaw)
        yaw_rad = math.radians(me.yaw)
        self_vec = [
            local_vx, me.vy, local_vz,
            math.sin(yaw_rad), math.cos(yaw_rad),
            me.pitch / 90.0,
            me.health / 20.0,
            me.attackStrength,
            float(me.onGround),
            float(me.isSprinting),
            float(me.isSneaking),
            me.hurtTime / 10.0,
        ]

        # Opponent observation
        dx = opp.x - me.x
        dy = (opp.y + self.TORSO_OFFSET_Y) - (me.y + self.EYE_HEIGHT)
        dz = opp.z - me.z

        rel_x, rel_z = self._to_local_yaw(dx, dz, me.yaw)
        horiz_dist = math.hypot(dx, dz)
        dist_3d = float(math.sqrt(dx**2 + dy**2 + dz**2))

        target_yaw = math.degrees(math.atan2(-dx, dz))
        aim_err_yaw = ((target_yaw - me.yaw + 180.0) % 360.0 - 180.0) / 180.0
        target_pitch = -math.degrees(math.atan2(dy, max(horiz_dist, 1e-6)))
        aim_err_pitch = float(self._clamp((target_pitch - me.pitch) / 90.0, -1.0, 1.0))

        opp_vx, opp_vz = self._to_local_yaw(opp.vx, opp.vz, me.yaw)
        rel_facing = math.radians(opp.yaw - me.yaw)

        opp_vec = [
            rel_x / 10.0, dy / 5.0, rel_z / 10.0,
            dist_3d / self.REACH,
            aim_err_yaw, aim_err_pitch,
            opp_vx, opp.vy, opp_vz,
            math.sin(rel_facing), math.cos(rel_facing),
            opp.health / 20.0,
            opp.hurtTime / 10.0,
            float(opp.onGround),
            float(opp.isSprinting),
        ]

        # Arena wall avoidance
        walls = [
            float(self._clamp(arena.rx - me.x, 0.0, self.WALL_CLAMP) / self.WALL_CLAMP),
            float(self._clamp(me.x + arena.rx, 0.0, self.WALL_CLAMP) / self.WALL_CLAMP),
            float(self._clamp(arena.rz - me.z, 0.0, self.WALL_CLAMP) / self.WALL_CLAMP),
            float(self._clamp(me.z + arena.rz, 0.0, self.WALL_CLAMP) / self.WALL_CLAMP),
        ]

        # Crosshair cos error
        pitch_rad = math.radians(me.pitch)
        look_x = -math.sin(yaw_rad) * math.cos(pitch_rad)
        look_y = -math.sin(pitch_rad)
        look_z = math.cos(yaw_rad) * math.cos(pitch_rad)
        inv_d = 1.0 / max(dist_3d, 1e-6)
        cos_err = float(look_x * (dx * inv_d) + look_y * (dy * inv_d) + look_z * (dz * inv_d))

        obs_arr = np.array(self_vec + opp_vec + walls, dtype=np.float32)
        return obs_arr, ObsAux(dist_3d=dist_3d, cos_err=cos_err)

    def _build_agent_input(self, agent_id: int, act: dict) -> route_pb2.AgentInput:
        move_fb = int(act["move_fb"])
        move_lr = int(act["move_lr"])
        delta_yaw = self._clamp(float(act["delta_yaw"][0]), -self.MAX_YAW_DELTA, self.MAX_YAW_DELTA)
        delta_pitch = self._clamp(float(act["delta_pitch"][0]), -self.MAX_PITCH_DELTA, self.MAX_PITCH_DELTA)

        return route_pb2.AgentInput(
            agentId=agent_id,
            forward=(move_fb == 1),
            backward=(move_fb == 2),
            left=(move_lr == 1),
            right=(move_lr == 2),
            jump=bool(act["jump"]),
            shift=bool(act["shift"]),
            sprint=bool(act["sprint"]),
            deltaYaw=delta_yaw,
            deltaPitch=delta_pitch,
            attack=bool(act["attack"]),
        )

    def reset(self, seed=None, options=None):
        if self._needs_reset:
            self.bridge.send_input(
                self.instance_id,
                self.match_id,
                route_pb2.MatchInput(matchId=self.match_id, agentInputs=[], reset=True)
            )
        match = self.bridge.receive_observation(self.instance_id, self.match_id)
        self._needs_reset = True

        p0, p1 = match.agentObservations[0], match.agentObservations[1]
        arena = match.arenaObservation

        self.agent_ids = {"agent_0": p0.agentId, "agent_1": p1.agentId}
        self.prev_raw = {"agent_0": p0, "agent_1": p1}

        obs0, aux0 = self._build_obs(p0, p1, arena)
        obs1, aux1 = self._build_obs(p1, p0, arena)
        self.prev_aux = {"agent_0": aux0, "agent_1": aux1}

        self.agents = self.possible_agents[:]
        return {"agent_0": obs0, "agent_1": obs1}, {"agent_0": {}, "agent_1": {}}

    def step(self, actions: dict):
        # Encode & send action
        agent_inputs = [
            self._build_agent_input(self.agent_ids[name], act)
            for name, act in actions.items()
        ]
        self.bridge.send_input(
            self.instance_id,
            self.match_id,
            route_pb2.MatchInput(matchId=self.match_id, agentInputs=agent_inputs)
        )

        # Receive & parse observation
        match = self.bridge.receive_observation(self.instance_id, self.match_id)

        p0, p1 = match.agentObservations[0], match.agentObservations[1]
        arena = match.arenaObservation

        obs0, aux0 = self._build_obs(p0, p1, arena)
        obs1, aux1 = self._build_obs(p1, p0, arena)

        observations = {"agent_0": obs0, "agent_1": obs1}
        curr_raw = {"agent_0": p0, "agent_1": p1}
        curr_aux = {"agent_0": aux0, "agent_1": aux1}

        # Reward
        p0_dead = bool(p0.died or p0.health <= 0.0)
        p1_dead = bool(p1.died or p1.health <= 0.0)
        dead = bool(p0_dead or p1_dead)
        timeout = bool(arena.tick >= self.max_ticks)

        rewards = {}
        for name, opp_name in [("agent_0", "agent_1"), ("agent_1", "agent_0")]:
            me, opp = curr_raw[name], curr_raw[opp_name]
            p_me, p_opp = self.prev_raw[name], self.prev_raw[opp_name]
            act = actions[name]

            # Damage
            dmg_dealt = max(0.0, p_opp.health - opp.health)
            dmg_taken = max(0.0, p_me.health - me.health)
            r = 0.5 * dmg_dealt - 0.5 * dmg_taken

            # Terminal win/loss
            if dead:
                me_dead = bool(me.died or me.health <= 0.0)
                opp_dead = bool(opp.died or opp.health <= 0.0)
                if me_dead and not opp_dead:
                    r -= 10.0
                elif opp_dead and not me_dead:
                    r += 10.0

            # Crosshair alignment
            dist = curr_aux[name].dist_3d
            if dist <= 8.0:
                r += 0.003 * max(0.0, curr_aux[name].cos_err)

            # Distance to opponent
            if dist > 3.5:
                r += 0.01 * (self.prev_aux[name].dist_3d - dist)

            # Cooldowns and crits
            if bool(act["attack"]) and (p_me.attackStrength < 0.85 or p_opp.hurtTime > 0.0):
                r -= 0.05
            if dmg_dealt > 0.0 > me.vy and not me.onGround:
                r += 0.10

            # Time-based penalty
            r -= 0.002
            rewards[name] = float(r)

        self.prev_raw = curr_raw
        self.prev_aux = curr_aux

        terminations = {a: dead for a in self.possible_agents}
        truncations = {a: timeout for a in self.possible_agents}
        infos = {a: {} for a in self.possible_agents}

        if dead or timeout:
            self.agents = []

        return observations, rewards, terminations, truncations, infos