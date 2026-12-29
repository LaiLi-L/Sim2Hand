"""Self-contained, script-safe HTML. Limit embedded JPEGs independently of scan size."""

from contextlib import ExitStack
import json
from pathlib import Path

import h5py
import numpy as np

from .pages import page_template


def _pictures(path, data):
    from .context import thumbnail
    from .inspect import dataset

    if not data.get("decoded") or not data["cameras"]:
        return {}
    recording = data.get("image_layout") == "recording"
    if recording:
        filename = None
    elif (path / "compat.json").is_file():
        from .compat import compat_version

        filename = compat_version(path) / "images.hdf5"
    elif path.is_dir():
        from .render import version_path

        filename = version_path(path) / "images.hdf5"
    else:
        filename = path
    pictures = {}
    rows = data["samples"]
    keep = {
        item["id"] + offset
        for item in data.get("anomalies", [])[:8]
        if item["id"] is not None
        for offset in (-1, 0, 1)
    }
    selection = sorted(
        set(np.linspace(0, len(rows) - 1, min(36, len(rows)), dtype=int))
        | {len(rows) // 2}
        | {i for i, r in enumerate(rows) if r["id"] in keep}
    )
    with ExitStack() as stack:
        if recording:
            streams = [
                dataset(
                    stack.enter_context(
                        h5py.File(path / "live" / (name + ".hdf5"), "r")
                    ),
                    "jpeg",
                )
                for name in data["cameras"]
            ]
        else:
            f = stack.enter_context(h5py.File(filename, "r"))
            streams = [
                dataset(f, "observations/images/" + name) for name in data["cameras"]
            ]
        edge = max(
            144,
            min(
                384, int((18_000_000 / (len(streams) * max(1, len(selection)))) ** 0.5)
            ),
        )
        for idx in selection:
            k = rows[idx]["id"]
            pictures[k] = [thumbnail(stream[k], edge=edge) for stream in streams]
    return pictures


def write_report(path, data, dest):
    path, dest = Path(path), Path(dest)
    output_paths(path, dest)
    return _write_html(report_html(path, data), dest)


def report_html(path, data):
    """Build the report from data without reopening a workspace HTML file."""
    path = Path(path)
    payload = dict(data, thumbnails=_pictures(path, data))
    if (path / "counterexample/expected.json").is_file():
        payload["negative"] = json.loads(
            (path / "counterexample/expected.json").read_text(encoding="utf-8")
        )
    return _page_html("report", payload)


def write_page(name, payload, dest):
    return _write_html(_page_html(name, payload), dest)


def _page_html(name, payload):
    template = page_template(name)
    raw = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    raw = raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return template.replace("__S2H_PAYLOAD__", raw)


def _write_html(html, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(html, encoding="utf-8")
    return dest


def output_paths(source, html=None, structured=None):
    """Do not let a report path replace a trajectory, manifest, or unrelated JSON."""
    source = Path(source).resolve()
    for output, suffix in ((html, ".html"), (structured, ".json")):
        if output is None:
            continue
        path = Path(output)
        if (
            path.suffix.lower() != suffix
            or path.is_symlink()
            or path.resolve() == source
            or path.is_dir()
        ):
            raise ValueError(f"Use a separate {suffix} report path")
        if path.exists() and suffix == ".json":
            try:
                old = json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                old = None
            if not isinstance(old, dict) or not (
                "capabilities" in old
                and "samples" in old
                or old.get("schema") == "s2h.inspection_error.v1"
            ):
                raise ValueError("Refusing to overwrite a non-report JSON file")
    if html and structured and Path(html).resolve() == Path(structured).resolve():
        raise ValueError("Use two different report files")


def invalid_report(source, error, html=None, structured=None, *, export_check=False):
    from .storage import write_json

    output_paths(source, html, structured)
    reason = f"{type(error).__name__} · {error}"
    tips = [
        (
            ("linked command", "command time mismatch"),
            "核对该命令的起始状态和时间。它们必须与上一条采样观测一致，重置后请另起一段。",
        ),
        (
            ("float32 timestamps",),
            "该段太长，单精度秒数无法保留采样间隔。请缩短单段录制，并在每次重置后新建分段。",
        ),
        (
            ("non-uniform timestamps", "fixed-fps", "missing samples"),
            "检查采样时钟和缺口。请使用能整除控制频率的固定采样率，保留原始时间戳。",
        ),
        (
            ("--legacy-post-update",),
            "仅在确认 Cobot RGB 数据为控制更新后的稀疏采样时勾选确认项，或传入 --legacy-post-update。",
        ),
        (
            ("supply a task",),
            "填写任务描述，或通过 --task 指定这段示范的目标。",
        ),
        (
            ("gpu busy",),
            "用 nvidia-smi 查看 GPU 占用。等待计算任务结束，确认显卡空闲后重试。",
        ),
        (
            (
                "insufficient preview frames",
                "missing viewport frame",
                "no visible kit viewport",
                "no verified preview frames",
            ),
            "保持 Isaac Sim 的 Kit 视口可见，等待首帧加载。若持续无画面，查看本次任务的 kit.log。",
        ),
        (
            (
                "budget stop",
                "budget_stop",
            ),
            "对比空闲显存、磁盘空间与各自的预留值。释放不足的资源后再运行。",
        ),
        (
            ("gpu not observable",),
            "先运行 nvidia-smi，确认当前环境能读取 NVIDIA 显卡、驱动和显存用量。",
        ),
        (
            (
                "s2h_isaac_python",
                "--isaac-python",
            ),
            "将 S2H_ISAAC_PYTHON 指向 Isaac Sim 的 python.bat、python.sh 或已配置的 Python，再运行环境检查。",
        ),
        (
            (
                "kit worker interrupted",
                "native kit crash",
                "kit shutdown unconfirmed",
                "missing success marker",
            ),
            "查看任务目录的 kit.log 和 events.jsonl，确认最后完成的阶段。保留已写出的分片以便续跑。",
        ),
        (
            ("black", "jpeg", "decode", "image"),
            "检查出错的相机与采样编号。先在视口确认曝光、可见性和挂点，再从已验证的状态源补图。",
        ),
        (
            ("clock", "tick", "order", "sample", "phase", "interval"),
            "按分段比对采样编号、控制编号和物理时钟。不要复制邻帧填补缺失数据。",
        ),
        (
            ("unit", "width", "opening", "metre", "non-finite", "quaternion"),
            "核对关节单位、夹爪符号和位姿。查看第一处异常值及其前一条命令。",
        ),
        (
            ("profile", "format", "14d", "arm"),
            "确认机器人合同，双 Panda 的 OSC 动作与 Cobot 绝对关节目标不可互换。",
        ),
        (
            ("digest", "signature", "file", "incomplete", "missing"),
            "确认文件已完整写出。保留损坏副本，对照源文件摘要，重新复制或从有效分片续跑。",
        ),
    ]
    advice = next(
        (tip for keys, tip in tips if any(k in reason.lower() for k in keys)),
        "核对数据合同、必需字段和版本，查看日志中首次失败的位置。",
    )
    result = dict(
        schema="s2h.inspection_error.v1",
        valid=False,
        source=Path(source).name,
        errors=[reason],
        next=advice,
    )
    if export_check:
        result["operation"] = "export_check"
    thumbnails = {}
    from .inspect import RowError

    if isinstance(error, RowError):
        from .context import failure_context

        result["location"] = error.location
        try:
            result["context"], thumbnails = failure_context(
                source, error.location, pictures=bool(html)
            )
        except (
            OSError,
            KeyError,
            TypeError,
            IndexError,
            ValueError,
            RuntimeError,
            OverflowError,
        ):
            # A damaged or truncated file may have no safe adjacent rows. Preserve the original error.
            result["context"] = []
    if structured:
        Path(structured).parent.mkdir(parents=True, exist_ok=True)
        write_json(structured, result)
    if html:
        write_page("failure", dict(result, thumbnails=thumbnails), html)
    return result
