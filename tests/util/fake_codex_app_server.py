"""A stand-in for ``codex app-server`` that speaks its JSON-RPC lines.

Run as a script with a behaviour name; see ``BEHAVIOURS``.
"""

import json
import os
import sys


def send(message: dict) -> None:
    """Write one message."""
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def notify(method: str, thread: str, **params: object) -> None:
    """Send a notification about a thread."""
    send({"method": method, "params": {"threadId": thread, **params}})


def fail_turn(behaviour: str, thread: str) -> bool:
    """Report a turn that ends badly after the model spoke; say if it did."""
    if behaviour == "narrates-then-fails":
        words = {"type": "agentMessage", "phase": "commentary", "text": "I will look."}
        notify("item/completed", thread, item=words)
        said = {"type": "agentMessage", "text": "Half an answer."}
        notify("item/completed", thread, item=said)
        failure = {"message": "401 Unauthorized"}
        notify("turn/completed", thread, turn={"status": "failed", "error": failure})
        return True
    if behaviour == "gives-up":
        failure = {"message": "Reconnecting... 5/5\n401 Unauthorized"}
        notify("turn/completed", thread, turn={"status": "failed", "error": failure})
        return True
    if behaviour == "interrupted":
        said = {"type": "agentMessage", "text": "Half an answer."}
        notify("item/completed", thread, item=said)
        notify("turn/completed", thread, turn={"status": "interrupted"})
        return True
    return False


def answer_turn(behaviour: str, thread: str, prompt: str) -> None:
    """Report the outcome of one turn."""
    if behaviour == "retried":
        notify("error", thread, error={"message": "401 Unauthorized"}, willRetry=True)
    if behaviour == "rejected":
        notify("error", thread, error={"message": "401 Unauthorized"}, willRetry=False)
        notify("turn/completed", thread, turn={"status": "failed"})
        return
    if behaviour == "failed":
        failure = {"message": "stream disconnected"}
        notify("turn/completed", thread, turn={"status": "failed", "error": failure})
        return
    if behaviour == "silent":
        notify("turn/completed", thread, turn={"status": "completed"})
        return
    if fail_turn(behaviour, thread):
        return
    if behaviour == "slow":
        return
    item = {"type": "agentMessage", "text": f"  Answer to: {prompt}  "}
    notify("item/completed", thread, item={"type": "userMessage"})
    notify("item/completed", thread, item=item)
    if behaviour == "narrates":
        words = {"type": "agentMessage", "phase": "commentary", "text": "Done."}
        notify("item/completed", thread, item=words)
    notify("turn/completed", thread, turn={"status": "completed"})
    if behaviour == "answers-then-exits":
        sys.exit(0)


def main(behaviour: str) -> None:
    """Serve requests until standard input closes."""
    threads = 0
    for line in sys.stdin:
        message = json.loads(line)
        method, identifier = message.get("method"), message.get("id")
        if os.environ.get("FAKE_CODEX_LOG"):
            with open(os.environ["FAKE_CODEX_LOG"], "a") as log:
                log.write(f"{method}\n")
        if method == "initialize":
            if behaviour == "mute":
                continue
            if behaviour == "refused":
                error = {"code": -1, "message": "Not logged in"}
                send({"id": identifier, "error": error})
            else:
                send({"id": identifier, "result": {}})
        elif method == "thread/start":
            threads += 1
            if behaviour == "crash" and threads == 2:
                sys.exit(1)
            if behaviour == "hangs":
                continue
            # Messages a client must pass over: noise, an answer nobody
            # asked for, a request from the server, news of another thread.
            sys.stdout.write("not json\n")
            send({"id": 9999, "result": {}})
            send({"id": 7, "method": "approval/request", "params": {}})
            notify("turn/completed", "another-thread", turn={})
            send({"id": identifier, "result": {"thread": {"id": f"thread-{threads}"}}})
        elif method == "turn/start":
            if behaviour == "late":
                # The turn runs, but the request for it is never answered.
                thread = message["params"]["threadId"]
                notify("turn/started", thread, turn={"id": "turn-late"})
                continue
            send({"id": identifier, "result": {"turn": {"id": "turn-1"}}})
            if behaviour == "dies":
                sys.exit(1)
            params = message["params"]
            answer_turn(behaviour, params["threadId"], params["input"][0]["text"])


if __name__ == "__main__":
    main(sys.argv[1])
