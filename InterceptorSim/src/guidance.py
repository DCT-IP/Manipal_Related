import numpy as np

def wrap_angle(angle):
    """Wrap angle into [-pi, pi]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi

def pure_pursuit(pursuer, target, kp=2.0):
    """
    Calculate the turn rate using Pure Pursuit.
    Parameters:
        pursuer: Pursuer Agent
        target: Target Agent
        kp: Proportional gain
    Returns:
        Desired turn rate (rad/s)
    """
    displacement = target.position - pursuer.position
    desired_heading = np.arctan2(
        displacement[1],
        displacement[0]
    )
    heading_error = wrap_angle(
        desired_heading - pursuer.heading
    )
    turn_rate = kp * heading_error
    return turn_rate
