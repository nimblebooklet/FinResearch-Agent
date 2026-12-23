"""可选的请求级事件观察器，默认不启用。"""
from contextvars import ContextVar

observer = ContextVar("observer", default=None)


class Cancelled(Exception):
    pass


def emit(kind, **data):
    callback = observer.get()
    if callback:
        callback(kind, data)
