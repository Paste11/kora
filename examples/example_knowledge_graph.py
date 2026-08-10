from core.kora import Kora


kora = Kora()

kora.add_knowledge(
    name="Ella",
    entity_type="person",
    description="Owner and creator of Project Kora.",
)

kora.add_knowledge(
    name="Project Kora",
    entity_type="project",
    description="Ella's local AI mothership project.",
)

kora.add_knowledge(
    name="HP ProBook 450 G9",
    entity_type="computer",
    description="Ella's current development laptop.",
)

kora.add_knowledge(
    name="Desktop Upgrade",
    entity_type="goal",
    description="Future hardware upgrade for Kora.",
)

kora.connect_knowledge(
    source_name="Ella",
    relationship_type="building",
    target_name="Project Kora",
    source_type="person",
    target_type="project",
)

kora.connect_knowledge(
    source_name="Ella",
    relationship_type="owns",
    target_name="HP ProBook 450 G9",
    source_type="person",
    target_type="computer",
)

kora.connect_knowledge(
    source_name="Project Kora",
    relationship_type="works_toward",
    target_name="Desktop Upgrade",
    source_type="project",
    target_type="goal",
)

print("Ella relationships:")

for relationship in kora.related_knowledge(
    entity_name="Ella",
    direction="outgoing",
):
    print(
        relationship["source_name"],
        relationship["relationship_type"],
        relationship["target_name"],
    )

print("\nProject Kora relationships:")

for relationship in kora.related_knowledge(
    entity_name="Project Kora",
    direction="both",
):
    print(
        relationship["source_name"],
        relationship["relationship_type"],
        relationship["target_name"],
    )

print("\nKora status:")
kora.print_status()