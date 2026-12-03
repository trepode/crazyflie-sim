
import time
import logging
from threading import Event

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.positioning.motion_commander import MotionCommander


# --------------------------------------------------
# PARAMETERS
# --------------------------------------------------

URI = "radio://0/80/2M/E7E7E7E7E7"

HEIGHT = 0.8
DISTANCE = 0.5
SPEED = 0.15

flow_deck_attached = Event()

logging.basicConfig(level=logging.ERROR)


# --------------------------------------------------
# CHECK FLOW DECK
# --------------------------------------------------

def check_flow_deck(name, value):

    if int(value) == 1:
        flow_deck_attached.set()
        print("Flow Deck detected")
    else:
        flow_deck_attached.clear()
        print("Flow Deck NOT detected")


# --------------------------------------------------
# FLIGHT
# --------------------------------------------------

def flight_test(scf):

    print("Taking off...")

    with MotionCommander(scf, default_height=HEIGHT) as mc:

        print("Hovering")
        time.sleep(3)

        print("Moving forward")
        mc.forward(DISTANCE, velocity=SPEED)

        print("Hovering")
        time.sleep(2)

        print("Moving backward")
        mc.back(DISTANCE, velocity=SPEED)

        print("Hovering")
        time.sleep(2)

        print("Landing...")

    print("Flight completed")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    cflib.crtp.init_drivers()

    print(f"Connecting to {URI}")

    with SyncCrazyflie(
        URI,
        cf=Crazyflie(rw_cache="./cache")
    ) as scf:

        print("Crazyflie connected")

        scf.cf.param.add_update_callback(
            group="deck",
            name="bcFlow2",
            cb=check_flow_deck
        )

        if not flow_deck_attached.wait(timeout=5):
            print("ERROR: Flow Deck not detected")
            raise SystemExit(1)

        scf.cf.param.set_value(
            "stabilizer.estimator", "2"
        )

        input("Check drone and flight area. Press ENTER to fly...")

        scf.cf.supervisor.send_arming_request(True)
        time.sleep(1)

        try:
            flight_test(scf)

        except KeyboardInterrupt:
            print("Flight interrupted")
