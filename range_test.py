from scservo_sdk import PortHandler, PacketHandler
import time

PORT = "/dev/tty.usbmodem5AAF2641811"
BAUDRATE = 1000000

# ===== MOTOR IDS =====
# Change these if your IDs differ
MOTORS = {
    "shoulder_pan": 1,
    "shoulder_lift": 2,
    "elbow_flex": 3,
    "wrist_flex": 4,
    "gripper": 6,
}

# ===== RANGES =====
RANGES = {
    "shoulder_pan":  (1744, 1779, 4053),
    "shoulder_lift": (1477, 1500, 2051),
    "elbow_flex":    (824,  2003, 3031),
    "wrist_flex":    (938,  2921, 2926),
    "gripper":       (1327, 1635, 2616),
}

# ===== CONTROL TABLE =====
ADDR_TORQUE_ENABLE = 40
ADDR_GOAL_POSITION = 42
ADDR_MOVING_SPEED = 50

SPEED = 400
PAUSE = 1.0

port = PortHandler(PORT)
packet = PacketHandler(0)

if not port.openPort():
    raise RuntimeError("Failed to open port")

if not port.setBaudRate(BAUDRATE):
    raise RuntimeError("Failed to set baudrate")

print("Connected")

# Enable torque on all motors
for name, motor_id in MOTORS.items():
    packet.write1ByteTxRx(port, motor_id, ADDR_TORQUE_ENABLE, 1)

def move_motor(name, position):
    motor_id = MOTORS[name]

    print(f"{name:15s} -> {position}")

    packet.write2ByteTxRx(
        port,
        motor_id,
        ADDR_MOVING_SPEED,
        SPEED
    )

    packet.write2ByteTxRx(
        port,
        motor_id,
        ADDR_GOAL_POSITION,
        position
    )

# ===== MOVE SEQUENTIALLY =====

for name, (min_pos, center_pos, max_pos) in RANGES.items():

    print(f"\n=== TESTING {name} ===")

    # center
    move_motor(name, center_pos)
    time.sleep(PAUSE)

    # min
    move_motor(name, min_pos)
    time.sleep(PAUSE)

    # max
    move_motor(name, max_pos)
    time.sleep(PAUSE)

    # return center
    move_motor(name, center_pos)
    time.sleep(PAUSE)

print("\nDONE")

port.closePort()
