"""Search the installed examples, Studio chooser and offline gallery."""

import re
import unicodedata

# Include ordinary descriptions as well as the names used in robotics papers.
# Task IDs, controller types, camera names and simulator names come from the catalog.
TERMS = {
    "push": "arm reaching contact planar 推物入圈 推杆 机械臂 滑盘 接触",
    "insert": "insertion gripper manipulation peg in hole rotate 转向插装 抓取 插入 装配 夹爪 旋转 钥匙",
    "catch": "marble catcher sorting tray 三色接球 滚珠 小球 分拣 料盘",
    "dial": "knob spin contact 顺时针旋转表盘 指针 拨盘 接触",
    "tilt": "marble rolling tilt board 双轴倾斜迷宫 小球 滚珠 平衡板",
    "relay": "domino chain reaction contact 多米诺连锁 骨牌 碰撞 接触",
    "reach": "planar two link arm reaching 机械臂 两连杆 触达目标",
    "slalom": "rover car parking differential drive navigation mobile robot 差速小车绕桩 移动机器人 导航 停车",
    "flight": "drone quadcopter quadrotor UAV flying landing hoops navigation 四旋翼 无人机 飞行 穿环降落 导航",
    "crane": "sway control damping payload 吊车防摆 起重机 抑振 货箱",
    "orbit": "marble tracking circle board 滚珠循迹 小球 圆形轨迹 跟踪",
    "flywheel": "inverted pendulum swing up 反作用轮倒立摆 起摆 平衡",
    "Reacher-v5": "arm reaching planar 机械臂 四次触达 目标",
    "InvertedDoublePendulum-v5": "inverted double pendulum cartpole 双倒立摆 平衡 小车",
    "Swimmer-v5": "swimming locomotion gait 三节游泳器 游动 步态",
    "FetchPickAndPlace-v4": "arm pick and place grasp gripper block 机械臂 夹爪 方块 抓取抬升",
    "FetchPush-v4": "arm gripper block 机械臂 贴面推块 接触",
    "FetchSlide-v4": "arm sliding 机械臂 击打滑盘",
    "FetchReach-v4": "arm reaching 机械臂 空间触达 夹爪",
    "HandReach-v3": "shadow hand opposition dexterous fingers 灵巧手 拇指对指 手指 指尖",
    "ball_in_cup-catch": "dm_control catching 绳球入杯 接球",
    "finger-spin": "dm_control rotation spin 指尖拨轮 手指 旋转",
    "cheetah-run": "dm_control locomotion gait running 猎豹步态 行走 奔跑",
    "fish-swim": "dm_control swimming locomotion 游鱼追踪 游动 跟踪",
    "Stack": "franka panda arm gripper grasp pick and place blocks 方块堆叠 抓取 机械臂 夹爪 叠放",
    "TwoArmLift": "franka panda dual arm bimanual cooperative grasp gripper 双臂协同抬升 抓取 机械臂 夹爪 抬锅",
    "PickPlaceCan": "franka panda arm gripper grasp pick and place can sorting 易拉罐分拣 抓取 机械臂 夹爪 抓放",
    "panda": "franka dual arm handover bimanual grasp gripper transfer 双臂交接 机械臂 协作 夹爪 抓取",
    "tower": "franka panda dual arm handover stack bars bimanual grasp gripper 双臂交接叠放 堆叠 机械臂 协作 夹爪 抓取",
    "desk": "gantry transfer tabletop pick and place grasp gripper 龙门抓放 桌面抓放 抓取 夹爪",
}
ISAAC = {
    "panda": "high left right wrist 腕部 腕视角",
    "tower": "front detail 近景 正面",
    "desk": "high left right wrist 腕部 腕视角",
}


def index():
    """Return plain text, suitable for embedding without a search service."""
    from .examples import catalog
    from .tasks import FEEDBACK

    keys = {}
    for name, item in catalog(include_suites=True).items():
        values = [
            name,
            "MuJoCo",
            item.get("suite", "built-in native 内置任务"),
            item["goal"],
            *item["cameras"],
            TERMS[name],
        ]
        if name in FEEDBACK:
            values.append("closed loop feedback 闭环反馈控制")
        if "wrist" in item["cameras"]:
            values.append("腕部 腕视角")
        keys[name] = " ".join(values)
    for name, views in ISAAC.items():
        keys[name] = f"{name} Isaac Sim {TERMS[name]} {views}"
    return keys


def find(query):
    """Match all words in any order across the runnable MuJoCo examples."""
    from .examples import catalog

    def normalize(value):
        return re.sub(r"[-_/]+", "", unicodedata.normalize("NFKC", value).lower())

    words = normalize(query).split()
    if not words:
        raise ValueError("Enter a task name, camera or keyword, e.g. --find wrist")
    keys = index()
    return {
        name: row
        for name, row in catalog(include_suites=True).items()
        if all(word in normalize(keys[name]) for word in words)
    }
