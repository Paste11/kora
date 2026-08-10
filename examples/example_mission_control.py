from core.mission_control import MissionControl


def storage_handler(payload):
    drive = payload.get("drive", "C:")

    return {
        "drive": drive,
        "free_space_gb": 33.4,
        "message": "Storage checked successfully.",
    }


mission_control = MissionControl()

mission_control.register_handler(
    module="computer",
    handler=storage_handler,
)

mission = mission_control.create_mission(
    name="Check laptop storage",
    module="computer",
    payload={"drive": "C:"},
    risk="low",
    requires_approval=False,
)

print("Mission created:")
print(mission)

result = mission_control.execute(mission.mission_id)

print("\nMission result:")
print(result)

print("\nFinal mission status:")
print(mission.status)