from __future__ import annotations

import time

from core.kora import Kora


class IdleWorker:
    def __init__(
        self,
        kora: Kora,
        check_interval: int = 5,
    ) -> None:
        self.kora = kora
        self.check_interval = check_interval
        self.running = False

    def start(self) -> None:
        self.running = True

        self.kora.audit.record(
            action="start_idle_worker",
            status="completed",
            module="idle_worker",
        )

        print("Kora idle worker started.")
        print("Press Ctrl+C to stop.")

        try:
            while self.running:
                results = self.kora.execute_queued()

                if results:
                    print(
                        f"Completed {len(results)} "
                        f"queued mission(s)."
                    )

                time.sleep(self.check_interval)

        except KeyboardInterrupt:
            self.stop()

    def stop(self) -> None:
        self.running = False

        self.kora.audit.record(
            action="stop_idle_worker",
            status="completed",
            module="idle_worker",
        )

        print("\nKora idle worker stopped.")