"""One task at a time. Reuse the model and CUDA graphs across episodes."""

from .prompt import prefix


class Policy:
    def __init__(self, checkpoint, mode, history, *, speculate=True, think_decoder="auto"):
        from .target import Target

        self.target = Target(
            str(checkpoint), think_decoder=think_decoder if speculate else "original"
        )
        self.mode = mode
        self.history = history
        self.speculate = speculate

    def start(self, task):
        from .session import Session

        self.session = Session(self.target, prefix(task, self.mode), **self.history)

    def act(self, frame, forced=None, *, mode=None):
        if forced is not None:
            return self.session.override(frame, forced)
        return self.session.act(frame, mode=mode or self.mode, speculate=self.speculate)

    def replies(self):
        s = self.session
        s.wait()

        def texts(turns):
            return [s.tok.decode(turn.reply[:-1], skip_special_tokens=False) for turn in turns]

        return texts(s.anchors), texts(s.recent)

    def close(self):
        self.session.close()
