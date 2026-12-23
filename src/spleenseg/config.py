import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class PreprocConfig:
    spacing_mm: float = 1.5
    hu_min: float = -125.0
    hu_max: float = 275.0
    pad_hu: float = -1024.0

    @classmethod
    def from_dict(cls, data):
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


@dataclass(frozen=True)
class RuntimeConfig:
    roi: tuple = (96, 96, 96)
    overlap: float = 0.5
    batch_size: int = 2
    keep_largest_component: bool = True

    @classmethod
    def from_dict(cls, data):
        kwargs = {k: data[k] for k in cls.__dataclass_fields__ if k in data}
        if "roi" in kwargs:
            kwargs["roi"] = tuple(kwargs["roi"])
        return cls(**kwargs)


def write_meta(path, preproc, runtime, **extra):
    payload = {"preproc": asdict(preproc), "runtime": asdict(runtime), **extra}
    Path(path).write_text(json.dumps(payload, indent=2))


def read_meta(path):
    payload = json.loads(Path(path).read_text())
    return (
        PreprocConfig.from_dict(payload["preproc"]),
        RuntimeConfig.from_dict(payload["runtime"]),
        payload,
    )
