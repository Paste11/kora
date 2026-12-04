from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from tokenizers import Tokenizer

from brain.architecture import Kora as KoraModel
from brain.chat_engine import ChatEngine
from brain.chat_router import ChatResult, ChatRouter
from brain.checkpoint_manager import CheckpointManager
from brain.model_spec import IncompatibleCheckpoint, ModelSpec
from config.settings import (
    CONTEXT_LENGTH,
    DROPOUT,
    TOKENIZER_FILE,
    VOCAB_SIZE,
)
from core.approval_queue import ApprovalQueue
from core.audit_log import AuditLog
from core.event_bus import Event, EventBus
from core.mission_control import MissionControl
from core.scheduler import Scheduler
from knowledge.manager import KnowledgeManager
from learning.engine import LearningEngine
from memory.manager import MemoryManager
from personality.profile import Personality
from rollback.manager import RollbackManager


AbilityHandler = Callable[
    [dict[str, Any]],
    Any,
]


class Kora:
    """The root orchestrator that wires together every Kora subsystem.

    All dependencies are optional constructor arguments so that tests
    (and future alternate front ends) can inject isolated, in-memory or
    temporary-path instances instead of touching Ella's real databases,
    logs, tokenizer, or trained checkpoints.
    """

    def __init__(
        self,
        audit_log: AuditLog | None = None,
        memory: MemoryManager | None = None,
        knowledge: KnowledgeManager | None = None,
        learning: LearningEngine | None = None,
        events: EventBus | None = None,
        missions: MissionControl | None = None,
        approvals: ApprovalQueue | None = None,
        scheduler: Scheduler | None = None,
        rollback: RollbackManager | None = None,
        personality: Personality | None = None,
        checkpoints: CheckpointManager | None = None,
        tokenizer_file: Path | None = None,
        model: KoraModel | None = None,
    ) -> None:
        self.audit = audit_log or AuditLog()

        self.memory = memory or MemoryManager(
            audit_log=self.audit,
        )

        self.knowledge = knowledge or KnowledgeManager(
            audit_log=self.audit,
        )

        self.learning = learning or LearningEngine(
            memory=self.memory,
            knowledge=self.knowledge,
            audit_log=self.audit,
        )

        self.events = events or EventBus(
            audit_log=self.audit,
        )

        self.missions = missions or MissionControl(
            audit_log=self.audit,
        )

        self.approvals = approvals or ApprovalQueue(
            audit_log=self.audit,
        )

        self.scheduler = scheduler or Scheduler(
            missions=self.missions,
            audit_log=self.audit,
        )

        self.rollback = rollback or RollbackManager(
            audit_log=self.audit,
        )

        self.personality = personality or Personality()

        self.checkpoints = checkpoints or CheckpointManager()

        resolved_tokenizer_file = tokenizer_file or TOKENIZER_FILE

        if not resolved_tokenizer_file.exists():
            raise FileNotFoundError(
                f"Tokenizer not found: {resolved_tokenizer_file}"
            )

        self.tokenizer = Tokenizer.from_file(
            str(resolved_tokenizer_file)
        )

        checkpoint_path: Path | None = None
        metadata: dict[str, Any] = {}

        #: Anything Ella needs to know about how the brain came up. Empty
        #: when the model is trained and loaded cleanly; printed by
        #: ``print_status`` otherwise, because a silently untrained model
        #: is the one failure that looks exactly like a working one.
        self.model_warnings: list[str] = []
        self.model_spec: ModelSpec | None = None

        if model is not None:
            # An injected model is the caller's responsibility (tests and
            # alternate front ends); loading a checkpoint over it would
            # defeat the point of injecting it.
            self.model = model
        else:
            self.model, checkpoint_path, metadata = self._load_brain()

            # A model is only meaningful with the vocabulary it learned.
            # If the checkpoint names a different tokenizer, honour it -
            # otherwise token ids mean different words than they did in
            # training and every reply is subtly scrambled.
            if tokenizer_file is None:
                self._reconcile_tokenizer()

        self.model.eval()
        self.checkpoint_path = checkpoint_path
        self.metadata = metadata

        self.chat_engine = ChatEngine(
            model=self.model,
            tokenizer=self.tokenizer,
            memory_manager=self.memory,
            learning_engine=self.learning,
            personality=self.personality,
        )

        self.chat_router = ChatRouter(
            chat_engine=self.chat_engine,
            memory=self.memory,
            knowledge=self.knowledge,
            learning=self.learning,
            personality=self.personality,
        )

        # When enabled via /debug on, callers can inspect exactly how the
        # last chat message was routed (intent, source, correction score,
        # whether the model was used) without changing normal output.
        self.debug_mode: bool = False
        self.last_chat_result: ChatResult | None = None

        self._register_core_events()

        self.audit.record(
            action="start_kora",
            status="completed",
            module="core",
            details={
                "checkpoint": (
                    checkpoint_path.name
                    if checkpoint_path is not None
                    else "none"
                ),
                "vocabulary_size": (
                    VOCAB_SIZE
                ),
            },
        )

    def _reconcile_tokenizer(self) -> None:
        """Pair the loaded model with the vocabulary it was trained on.

        Two independent things can go wrong, and both are silent:

        - the checkpoint names a tokenizer file that is not the default
          one, in which case the default's ids mean different words;
        - the tokenizer and the model simply disagree on vocabulary
          size, which produces either crashes on unseen ids or a model
          that can never emit its own high-numbered tokens.

        Neither raises on its own. Both are reported here.
        """

        spec = self.model_spec

        if spec is None:
            return

        if spec.tokenizer_name:
            candidate = TOKENIZER_FILE.parent / spec.tokenizer_name

            if candidate.exists() and candidate != TOKENIZER_FILE:
                self.tokenizer = Tokenizer.from_file(str(candidate))
                self.model_warnings.append(
                    f"Using {spec.tokenizer_name}, the tokenizer this "
                    "checkpoint was trained with, instead of the default."
                )
            elif not candidate.exists():
                self.model_warnings.append(
                    f"This checkpoint was trained with {spec.tokenizer_name}, "
                    f"which is missing from {TOKENIZER_FILE.parent}. Falling "
                    "back to the default tokenizer - replies may be garbled."
                )

        vocabulary = self.tokenizer.get_vocab_size()

        if vocabulary != spec.vocab_size:
            self.model_warnings.append(
                f"Tokenizer has {vocabulary} tokens but the model expects "
                f"{spec.vocab_size}. Replies from the model stage will be "
                "unreliable until they match."
            )

    def _load_brain(
        self,
    ) -> tuple[KoraModel, Path | None, dict[str, Any]]:
        """Build a model that matches the checkpoint, then load it.

        The order matters and is the whole point. The old code built a
        model from ``config.settings`` and tried to pour a checkpoint
        into it; when the two disagreed the exception was swallowed and
        Kora answered Ella out of randomly initialised weights. Here the
        checkpoint is inspected first and the model is constructed to fit
        it, so the common case - settings drifting away from the trained
        checkpoint - stops being a failure at all.

        A genuinely unreadable checkpoint still falls back to an
        untrained model, because refusing to start would leave Ella with
        no assistant at all. The difference is that it is now recorded in
        ``model_warnings`` and printed at startup instead of hiding in
        the audit log.
        """

        try:
            checkpoint_path = self.checkpoints.latest_checkpoint()
        except FileNotFoundError:
            self.model_warnings.append(
                "No checkpoint found - running on an untrained model. "
                "Responses from the model stage will be nonsense until you "
                "run: python -m training.trainer"
            )
            self.audit.record(
                action="load_checkpoint",
                status="missing",
                module="core",
                details={"message": "No checkpoint found."},
            )
            return ModelSpec.from_settings().build(dropout=DROPOUT), None, {}

        try:
            spec, metadata, state = self.checkpoints.inspect(checkpoint_path)
        except (IncompatibleCheckpoint, RuntimeError, KeyError) as error:
            self.model_warnings.append(
                f"Checkpoint {checkpoint_path.name} could not be read "
                f"({error}). Running on an untrained model."
            )
            self.audit.record(
                action="load_checkpoint",
                status="unreadable",
                module="core",
                details={"checkpoint": checkpoint_path.name, "error": str(error)},
            )
            return ModelSpec.from_settings().build(dropout=DROPOUT), None, {}

        self.model_spec = spec
        configured = ModelSpec.from_settings()
        drift = spec.differences_from(configured)

        if drift:
            # Not an error: the checkpoint wins, because the checkpoint
            # is the thing that was actually trained. Worth saying out
            # loud so a stale KORA_MODEL_PROFILE is visible rather than
            # mysterious.
            self.model_warnings.append(
                f"Checkpoint {checkpoint_path.name} was trained with a "
                f"different architecture than config/settings.py describes "
                f"({'; '.join(drift)}). Using the checkpoint's architecture."
            )

        if spec.heads_were_inferred:
            self.model_warnings.append(
                f"{checkpoint_path.name} does not record num_heads. Guessed "
                f"{spec.num_heads}. Attention head count cannot be recovered "
                "from weight shapes, so if this checkpoint was trained with a "
                "different value its answers will be subtly wrong."
            )

        model = spec.build(dropout=DROPOUT)

        try:
            model.load_state_dict(state)
        except RuntimeError as error:
            # Should be unreachable now that the model is built from the
            # weights, which makes it worth reporting loudly if it ever
            # happens rather than quietly degrading.
            self.model_warnings.append(
                f"Checkpoint {checkpoint_path.name} did not load even after "
                f"matching its architecture ({error}). Running untrained."
            )
            self.audit.record(
                action="load_checkpoint",
                status="incompatible",
                module="core",
                details={"checkpoint": checkpoint_path.name, "error": str(error)},
            )
            return configured.build(dropout=DROPOUT), None, {
                "checkpoint_load_error": str(error)
            }

        self.audit.record(
            action="load_checkpoint",
            status="completed",
            module="core",
            details={
                "checkpoint": checkpoint_path.name,
                "architecture": spec.describe(),
                "warnings": list(self.model_warnings),
            },
        )

        return model, checkpoint_path, metadata

    def _register_core_events(
        self,
    ) -> None:
        self.events.subscribe(
            event_type="mission_requested",
            handler=self._handle_mission_requested,
        )

    def _handle_mission_requested(
        self,
        event: Event,
    ) -> None:
        payload = event.payload

        mission = self.missions.create_mission(
            name=payload["name"],
            module=payload["module"],
            payload=payload.get(
                "payload",
                {},
            ),
            risk=payload.get(
                "risk",
                "low",
            ),
            requires_approval=payload.get(
                "requires_approval",
                False,
            ),
        )

        if mission.requires_approval:
            self.approvals.add(
                mission
            )

    def chat(
        self,
        user_message: str,
    ) -> str:
        result = self.chat_router.route(user_message)
        self.last_chat_result = result

        self.audit.record(
            action="chat",
            status="completed",
            module="brain",
            details={
                "user_message": user_message,
                "response": result.response,
                "source": result.source.value,
                "intent": result.intent.value,
                "confidence": result.confidence,
                "correction_used": result.correction_used,
                "model_used": result.model_used,
            },
        )

        return result.response

    def set_debug_mode(self, enabled: bool) -> None:
        """Toggle whether ``/debug``-style routing details are retained."""

        self.debug_mode = enabled

    def register_ability(
        self,
        name: str,
        handler: AbilityHandler,
    ) -> None:
        self.missions.register_handler(
            module=name,
            handler=handler,
        )

    def request_mission(
        self,
        name: str,
        module: str,
        payload: dict[
            str,
            Any,
        ] | None = None,
        risk: str = "low",
        requires_approval: bool = False,
    ) -> Event:
        return self.events.publish(
            event_type="mission_requested",
            source="kora_core",
            payload={
                "name": name,
                "module": module,
                "payload": payload or {},
                "risk": risk,
                "requires_approval": (
                    requires_approval
                ),
            },
        )

    def execute_queued(
        self,
    ) -> list[Any]:
        results: list[Any] = []

        for mission in (
            self.missions
            .list_missions()
        ):
            if mission.status != "queued":
                continue

            results.append(
                self.missions.execute(
                    mission.mission_id
                )
            )

        return results

    def remember(
        self,
        subject: str,
        content: str,
        memory_type: str = "fact",
        scope: str = "global",
        importance: int = 5,
    ) -> dict[str, Any]:
        return self.memory.remember(
            subject=subject,
            content=content,
            memory_type=memory_type,
            scope=scope,
            importance=importance,
        )

    def recall(
        self,
        query: str,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        return self.memory.recall(
            query=query,
            limit=limit,
        )

    def learn_correction(
        self,
        situation: str,
        incorrect_response: str = "",
        corrected_response: str = "",
        lesson: str = "",
    ) -> dict[str, Any]:
        return self.learning.learn_correction(
            situation=situation,
            incorrect_response=incorrect_response,
            corrected_response=corrected_response,
            lesson=lesson,
        )

    def add_knowledge(
        self,
        name: str,
        entity_type: str,
        description: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.knowledge.add_entity(
            name=name,
            entity_type=entity_type,
            description=description,
            metadata=metadata,
        )

    def connect_knowledge(
        self,
        source_name: str,
        relationship_type: str,
        target_name: str,
        source_type: str | None = None,
        target_type: str | None = None,
        confidence: float = 1.0,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.knowledge.connect(
            source_name=source_name,
            relationship_type=relationship_type,
            target_name=target_name,
            source_type=source_type,
            target_type=target_type,
            confidence=confidence,
            metadata=metadata,
        )

    def search_knowledge(
        self,
        query: str,
        entity_type: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        return self.knowledge.search(
            query=query,
            entity_type=entity_type,
            limit=limit,
        )

    def related_knowledge(
        self,
        entity_name: str,
        relationship_type: str | None = None,
        direction: str = "outgoing",
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        return self.knowledge.related(
            entity_name=entity_name,
            relationship_type=relationship_type,
            direction=direction,
            limit=limit,
        )

    def status(
        self,
    ) -> dict[str, Any]:
        # Report the architecture actually in memory, not the one
        # config/settings.py describes. Those two disagreeing is the
        # normal case after a retrain, and a status screen that reports
        # the config would be confidently wrong.
        spec = self.model_spec

        return {
            "status": "online",
            "checkpoint": (
                self.checkpoint_path.name
                if self.checkpoint_path
                else None
            ),
            "trained": self.checkpoint_path is not None,
            "vocabulary_size": spec.vocab_size if spec else VOCAB_SIZE,
            "context_length": spec.context_length if spec else CONTEXT_LENGTH,
            "architecture": spec.describe() if spec else "untrained",
            "warnings": list(self.model_warnings),
            "memories": self.memory.count(),
            "corrections": self.learning.correction_count(),
            "entities": self.knowledge.entity_count(),
            "relationships": self.knowledge.relationship_count(),
            "pending_missions": len(
                [
                    mission
                    for mission in self.missions.list_missions()
                    if mission.status == "pending_approval"
                ]
            ),
            "queued_missions": len(
                [
                    mission
                    for mission in self.missions.list_missions()
                    if mission.status == "queued"
                ]
            ),
        }

    def print_status(
        self,
    ) -> None:
        status = self.status()

        print("=" * 50)
        print("PROJECT KORA")
        print("=" * 50)
        print(f"Status: {status['status']}")
        print(
            f"Checkpoint: {status['checkpoint'] or 'none (untrained)'}"
        )
        print(
            f"Architecture: {status['architecture']}"
        )
        print(
            f"Vocabulary: {status['vocabulary_size']}"
        )
        print(
            f"Context: {status['context_length']}"
        )
        print(
            f"Memories: {status['memories']}"
        )
        print(
            f"Corrections: {status['corrections']}"
        )
        print(
            f"Entities: {status['entities']}"
        )
        print(
            f"Relationships: {status['relationships']}"
        )
        print(
            f"Pending missions: {status['pending_missions']}"
        )
        print(
            f"Queued missions: {status['queued_missions']}"
        )

        # Printed last so it is the final thing on screen before the
        # prompt. An untrained brain is invisible in normal use until the
        # answers turn strange, which is exactly why it gets said here.
        for warning in status["warnings"]:
            print(f"\n  ! {warning}")

        print("=" * 50)

    def shutdown(
        self,
    ) -> None:
        self.audit.record(
            action="shutdown_kora",
            status="completed",
            module="core",
        )

        self.memory.database.close()
        self.knowledge.graph.close()