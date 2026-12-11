"""运行工件落盘。

session.json 负责保存“可恢复的会话状态”；RunStore 负责保存“单次运行的审计工件”，
例如 task_state、trace 和 report。两者分开后，恢复现场和复盘证据不会混在一起。
每次ask()都会生成一个 run 目录，里面包含 task_state.json、trace.jsonl 和 report.json。
.pico/
├── sessions/
│   └── <session_id>.json
│
└── runs/
    ├── <run_id_1>/
    │   ├── task_state.json
    │   ├── trace.jsonl
    │   └── report.json
    │
    └── <run_id_2>/
        ├── task_state.json
        ├── trace.jsonl
        └── report.json
"""



import json
import tempfile
from pathlib import Path

# 下划线通常表示“这是模块或类的内部实现，供内部使用
def _run_id(value):
    if hasattr(value, "run_id"):
        return value.run_id
    return str(value)


class RunStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def run_dir(self, run_id):
        return self.root / _run_id(run_id)

    def task_state_path(self, run_id):
        return self.run_dir(run_id) / "task_state.json"

    def trace_path(self, run_id):
        return self.run_dir(run_id) / "trace.jsonl"

    def report_path(self, run_id):
        return self.run_dir(run_id) / "report.json"

    def start_run(self, task_state):
        # 每次 ask() 都会生成一个 run 目录。
        # 这样一次用户请求对应一组独立工件，后续排查更容易。
        run_dir = self.run_dir(task_state)
        run_dir.mkdir(parents=True, exist_ok=True)
        self.write_task_state(task_state)
        return run_dir

    def write_task_state(self, task_state):
        path = self.task_state_path(task_state)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._write_json_atomic(path, task_state.to_dict())
        return path

    def append_trace(self, task_state, event):
        path = self.trace_path(task_state)
        path.parent.mkdir(parents=True, exist_ok=True)
        # trace 采用 jsonl 追加写入，原因是 agent 运行过程是流式事件序列，
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True, ensure_ascii=True))
            handle.write("\n")
        return path

    def write_report(self, task_state, report):
        path = self.report_path(task_state)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._write_json_atomic(path, report)
        return path

    def load_task_state(self, task_id):
        return json.loads(self.task_state_path(task_id).read_text(encoding="utf-8"))

    def load_report(self, task_id):
        return json.loads(self.report_path(task_id).read_text(encoding="utf-8"))

    def _write_json_atomic(self, path, payload):
        # 临时文件放在目标目录，便于在同一文件系统中替换目标文件。
        # delete=False 让文件关闭后仍然存在，供后面的 replace 使用。
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            delete=False,
            dir=str(path.parent),
            prefix=path.name + ".",
            suffix=".tmp",
        ) as handle:
            # 将数据序列化到临时文件：缩进便于阅读，排序使输出更稳定。
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            # 保存文件名；离开 with 代码块时文件会先被关闭。
            temp_name = handle.name
        # 完整写入并关闭后才替换目标，降低目标出现不完整 JSON 的风险。
        # 如果中途失败，当前实现可能留下临时文件，不保证断电后的持久性。
        Path(temp_name).replace(path)
