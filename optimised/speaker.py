"""
speaker.py

Runs pyttsx3 on its own background thread so text-to-speech (which blocks
for 1-3s per utterance via runAndWait()) never stalls the scoring loop or
the Tk GUI thread. GameLogic hands off text via Speaker.say() and moves on
immediately; only this thread ever touches the pyttsx3 engine.
"""

import queue
import threading

import pyttsx3


class Speaker:
    def __init__(self):
        self._queue = queue.Queue()
        self._busy = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def say(self, text):
        self._queue.put(text)

    def is_busy(self):
        return self._busy.is_set() or not self._queue.empty()

    def _run(self):
        engine = pyttsx3.init()
        while True:
            text = self._queue.get()
            if text is None:  # shutdown sentinel
                break
            self._busy.set()
            engine.say(text)
            engine.runAndWait()
            self._busy.clear()

    def request_stop(self):
        """Signal the speaker to stop, without waiting for it to exit. Safe
        to call from the Tk thread - never blocks."""
        self._queue.put(None)

    def stop(self, timeout=1.0):
        """Signal the speaker to stop and block until it exits (or timeout).
        Only call this from a thread that can afford to wait - use
        request_stop() from the Tk thread instead."""
        self.request_stop()
        self._thread.join(timeout=timeout)
