"""Built-in MuJoCo tasks and timing, independent of simulator imports."""

FEEDBACK = {
    "slalom": "Weave between three posts and park",
    "flight": "Fly through two rings and land",
    "crane": "Lift a container over the stack and settle it",
    "flywheel": "Swing up and balance using a reaction wheel",
    "orbit": "Roll the ball around a circular path",
}
FEEDBACK_HZ = 50
FEEDBACK_STEPS = 250
FEEDBACK_RECORD_HZ = 25

TASKS = {
    "push": "Push the orange puck onto the green target",
    "insert": "Grasp the key, turn it a quarter turn and seat it in the socket",
    "catch": "Catch the three rolling balls in their matching pockets",
    "dial": "Turn the dial clockwise to the green index",
    "tilt": "Guide the ball through the two-axis maze",
    "relay": "Tip the entire line of dominoes with a single stroke",
    "reach": "Move the tool tip to the green target",
    **FEEDBACK,
}
