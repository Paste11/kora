from core.kora import Kora


def fake_handler(payload):
    return {
        "success": True,
        "payload": payload,
    }


kora = Kora()

kora.register_ability(
    "fake",
    fake_handler,
)

kora.request_mission(
    name="Low-risk test",
    module="fake",
    payload={"value": 1},
    risk="low",
    requires_approval=False,
)

kora.request_mission(
    name="High-risk test",
    module="fake",
    payload={"value": 2},
    risk="high",
    requires_approval=True,
)

pending = kora.approvals.pending()

print("Pending approvals:", len(pending))

for mission in pending:
    print(mission.name)
    kora.approvals.approve(
        mission.mission_id,
        kora.missions,
    )

results = kora.execute_queued()

print("Completed results:", results)