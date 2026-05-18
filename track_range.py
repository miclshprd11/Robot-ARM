from scservo_sdk import PortHandler, PacketHandler
import time
import os
import math

PORT = "/dev/tty.usbmodem5AAF2641811"
BAUDRATE = 1000000

MOTORS = {
    "shoulder_pan": 1,
    "shoulder_lift": 2,
    "elbow_flex": 3,
    "wrist_flex": 4,
    "gripper": 5,
}

ADDR_TORQUE_ENABLE = 40
ADDR_PRESENT_POSITION = 56

port = PortHandler(PORT)
packet = PacketHandler(0)

if not port.openPort():
    raise RuntimeError("Failed to open port")

if not port.setBaudRate(BAUDRATE):
    raise RuntimeError("Failed to set baudrate")

# Disable torque so you can move the arm by hand
for name, motor_id in MOTORS.items():
    packet.write1ByteTxRx(port, motor_id, ADDR_TORQUE_ENABLE, 0)

mins = {name: math.inf for name in MOTORS}
maxs = {name: -math.inf for name in MOTORS}
positions = {name: None for name in MOTORS}

print("Move the arm by hand. Press CTRL+C to stop.")

try:
    while True:
        for name, motor_id in MOTORS.items():
            pos, comm_result, error = packet.read2ByteTxRx(
                port,
                motor_id,
                ADDR_PRESENT_POSITION,
            )

            if comm_result == 0:
                positions[name] = pos
                mins[name] = min(mins[name], pos)
                maxs[name] = max(maxs[name], pos)

        os.system("clear")
        print(f"{'NAME':15s} | {'MIN':>6s} | {'POS':>6s} | {'MAX':>6s}")
        print("-" * 42)

        for name in MOTORS:
            pos = positions[name]
            min_pos = mins[name]
            max_pos = maxs[name]

            print(
                f"{name:15s} | "
                f"{int(min_pos) if min_pos != math.inf else '---':>6} | "
                f"{pos if pos is not None else '---':>6} | "
                f"{int(max_pos) if max_pos != -math.inf else '---':>6}"
            )

        time.sleep(0.1)

except KeyboardInterrupt:
    print("\nFinal measured ranges:\n")
    print(f"{'NAME':15s} | {'MIN':>6s} | {'POS':>6s} | {'MAX':>6s}")
    print("-" * 42)

    for name in MOTORS:
        print(
            f"{name:15s} | "
            f"{int(mins[name]):6d} | "
            f"{positions[name]:6d} | "
            f"{int(maxs[name]):6d}"
        )

finally:
    port.closePort()
