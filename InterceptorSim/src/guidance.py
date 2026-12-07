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
    calculates displacment then converts it into angle(forcing it to be wrapped between -pi and pi)then multiply by angle for shar steering
    this however risks oscillation and overshooting
    Against a moving target, aiming at where the target is rather than where it will be 
    produces a curved "tail-chase" trajectory and can struggle if the target is fast or maneuvering.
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




def proportional_navigation(pursuer, target, navigation_constant=3.0):
    """
    Calculate desired turn rate using Proportional Navigation.

    Parameters:
        pursuer: Pursuer Agent
        target: Target Agent
        navigation_constant: Navigation constant N

    Returns:
        Desired turn rate (rad/s)
    Classic missile/interceptor guidance law; produces much straighter, more energy-efficient intercept paths against moving targets than pure pursuit.

More sensitive to noisy velocity/position estimates and target maneuvers, 
and assumes the pursuer can generate the required lateral acceleration (turn_rate * speed)
    """

    relative_position = target.position - pursuer.position

    relative_velocity = target.velocity - pursuer.velocity

    distance_squared = np.dot(
        relative_position,
        relative_position
    )

    distance = np.sqrt(distance_squared)

    # Avoid division by zero
    if distance < 1e-8 or pursuer.speed < 1e-8:
        return 0.0

    # LOS angular rate
    los_rate = (
        relative_position[0] * relative_velocity[1]
        - relative_position[1] * relative_velocity[0]
    ) / distance_squared

    # Closing velocity
    closing_velocity = -np.dot(
        relative_position,
        relative_velocity
    ) / distance

    # PN lateral acceleration command
    lateral_acceleration = (
        navigation_constant * closing_velocity * los_rate
    )

    # Convert acceleration into turn rate
    turn_rate = lateral_acceleration / pursuer.speed

    return turn_rate
