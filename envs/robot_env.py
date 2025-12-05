# envs/robot_env.py
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pybullet as p
import pybullet_data
import os
import math
import time

class RobotArmEnv(gym.Env):
    """
    Simple PyBullet env:
    - Robot: KUKA iiwa (from pybullet_data)
    - Scene: plane + simple table + target cube placed randomly on table
    - Action: continuous (dx, dy, dz) - small delta position for end-effector
    - Observation: 64x64 grayscale image (HWC uint8)
    - Reward: -distance + contact_reward - time_penalty
    """

    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, render: bool = False, img_size=(64, 64)):
        super().__init__()
        self.render_mode = render
        self.physics_client = None
        self.img_w, self.img_h = img_size[0], img_size[1]

        # action: small delta to apply to the end-effector cartesian position
        self.action_space = spaces.Box(low=-0.05, high=0.05, shape=(3,), dtype=np.float32)

        # observation: image HxWxC (we'll return HxWx1 uint8)
        self.observation_space = spaces.Box(low=0, high=255, shape=(self.img_h, self.img_w, 1), dtype=np.uint8)

        # environment params
        self.max_steps = 200
        self.step_counter = 0
        self.target_uid = None
        self.robot_uid = None
        self.ee_link_index = None

        # end-effector desired position (world coords)
        self.ee_pos_desired = None

        # camera params
        self.cam_distance = 1.0
        self.cam_yaw = 45
        self.cam_pitch = -40
        self.cam_target = [0.5, 0, 0]

    # -------------------------
    # Helper utilities
    # -------------------------
    def _connect(self):
        # disconnect previous connection if exists
        try:
            if p.isConnected():
                p.disconnect()
        except Exception:
            pass

        if self.render_mode:
            self.physics_client = p.connect(p.GUI)
        else:
            self.physics_client = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.resetSimulation()
        p.setGravity(0, 0, -9.8)
        # deterministic-ish timestep
        p.setTimeStep(1.0 / 240.0)
        p.setRealTimeSimulation(0)

    def _spawn_scene(self):
        # plane
        p.loadURDF("plane.urdf")

        # simple table (a box)
        table_visual = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.5, 0.5, 0.02])
        table_collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.5, 0.5, 0.02])
        table_pos = [0.6, 0.0, 0.0]  # center
        p.createMultiBody(baseMass=0, baseCollisionShapeIndex=table_collision,
                          baseVisualShapeIndex=table_visual, basePosition=[table_pos[0], table_pos[1], table_pos[2] + 0.02])

        # robot - try kuka iiwa (if not found, fallback to kuka)
        kuka_path = os.path.join(pybullet_data.getDataPath(), "kuka_iiwa", "model.urdf")
        if os.path.exists(kuka_path):
            self.robot_uid = p.loadURDF("kuka_iiwa/model.urdf", basePosition=[0, 0, 0], useFixedBase=True)
        else:
            # fallback simplified kuka
            self.robot_uid = p.loadURDF("kuka_iiwa/model.urdf", basePosition=[0, 0, 0], useFixedBase=True)

        # pick a link as end-effector index - commonly last link
        self.ee_link_index = p.getNumJoints(self.robot_uid) - 1

        # place a small cube target at a random position on the table top area
        self._place_target()

        # initialize ee desired pos at current ee world pos
        ee_state = p.getLinkState(self.robot_uid, self.ee_link_index)
        self.ee_pos_desired = list(ee_state[0])  # position

    def _place_target(self):
        # target location uniformly around the table top (x ~ 0.4..0.8, y ~ -0.2..0.2)
        tx = 0.45 + np.random.uniform(0.0, 0.25)
        ty = np.random.uniform(-0.2, 0.2)
        tz = 0.03 + 0.02  # slightly above table
        if self.target_uid is not None:
            try:
                p.removeBody(self.target_uid)
            except Exception:
                pass
        visual = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.02, 0.02, 0.02], rgbaColor=[1, 0, 0, 1])
        collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.02, 0.02, 0.02])
        self.target_uid = p.createMultiBody(baseMass=0.0, baseCollisionShapeIndex=collision,
                                            baseVisualShapeIndex=visual, basePosition=[tx, ty, tz])

        self.target_pos = np.array([tx, ty, tz])

    def _render_camera(self):
        # camera placed overhead (eye-to-hand), adjustable
        view_matrix = p.computeViewMatrixFromYawPitchRoll(cameraTargetPosition=self.cam_target,
                                                          distance=self.cam_distance,
                                                          yaw=self.cam_yaw,
                                                          pitch=self.cam_pitch,
                                                          roll=0,
                                                          upAxisIndex=2)
        fov = 60
        aspect = self.img_w / self.img_h
        near = 0.01
        far = 5
        proj_matrix = p.computeProjectionMatrixFOV(fov, aspect, near, far)
        width, height, rgba, depth, seg = p.getCameraImage(width=self.img_w,
                                                           height=self.img_h,
                                                           viewMatrix=view_matrix,
                                                           projectionMatrix=proj_matrix,
                                                           renderer=p.ER_BULLET_HARDWARE_OPENGL)
        # rgba is a list, convert to numpy array HxWx4
        img = np.array(rgba, dtype=np.uint8).reshape((height, width, 4))
        # convert to grayscale
        rgb = img[:, :, :3]
        gray = (0.2989 * rgb[:, :, 0] + 0.5870 * rgb[:, :, 1] + 0.1140 * rgb[:, :, 2]).astype(np.uint8)
        gray = np.expand_dims(gray, axis=2)  # H W 1
        return gray

    def _apply_action(self, action):
        # action = delta on desired ee position
        action = np.clip(action, self.action_space.low, self.action_space.high)
        self.ee_pos_desired = np.array(self.ee_pos_desired) + action

        # limit within workspace
        self.ee_pos_desired[0] = np.clip(self.ee_pos_desired[0], 0.2, 0.9)
        self.ee_pos_desired[1] = np.clip(self.ee_pos_desired[1], -0.4, 0.4)
        self.ee_pos_desired[2] = np.clip(self.ee_pos_desired[2], 0.05, 0.6)

        # compute IK
        joint_poses = p.calculateInverseKinematics(self.robot_uid, self.ee_link_index, self.ee_pos_desired)
        # apply to controllable joints (first N joints)
        n_joints = p.getNumJoints(self.robot_uid)
        for i in range(n_joints):
            p.setJointMotorControl2(self.robot_uid, i, p.POSITION_CONTROL, targetPosition=joint_poses[i], force=200)

    # -------------------------
    # Gym API
    # -------------------------
    def reset(self, seed=None, options=None):
        # connect physics
        self._connect()
        # spawn scene
        self._spawn_scene()

        # reset counters
        self.step_counter = 0

        # a few simulation steps to settle
        for _ in range(10):
            p.stepSimulation()

        obs = self._render_camera()
        info = {}
        return obs, info

    def step(self, action):
        self.step_counter += 1

        # apply action
        self._apply_action(action)

        # step few times to let action take effect
        for _ in range(4):
            p.stepSimulation()

        # observation
        obs = self._render_camera()

        # compute ee pos and distance to target
        ee_state = p.getLinkState(self.robot_uid, self.ee_link_index)
        ee_pos = np.array(ee_state[0])
        dist = np.linalg.norm(ee_pos - self.target_pos)

        # contact check
        contacts = p.getContactPoints(bodyA=self.robot_uid, bodyB=self.target_uid)
        contact_reward = 0.0
        if len(contacts) > 0:
            contact_reward = 1.0

        # reward: dense negative distance + sparse contact - time penalty
        reward = -1.0 * dist + 5.0 * contact_reward - 0.01

        # done if touched or max steps
        terminated = False
        truncated = False
        if contact_reward > 0:
            terminated = True
        if self.step_counter >= self.max_steps:
            truncated = True

        info = {"dist": float(dist), "contact": bool(contact_reward > 0)}
        return obs, float(reward), terminated, truncated, info

    def render(self):
        # if GUI is open, PyBullet already shows it
        if not self.render_mode:
            # render still available in DIRECT via off-screen camera but we don't display
            pass

    def close(self):
        try:
            if p.isConnected():
                p.disconnect()
        except Exception:
            pass
