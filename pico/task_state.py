"""一次 ask() 运行过程中的状态机快照。

它回答的是：这次用户请求当前进行到哪了、调了多少次工具、最后为什么停下。
这个对象会被不断写入 task_state.json，供运行中观察和运行后复盘。
"""

from dataclasses import dataclass
from datetime import datetime
from uuid import uuid4

STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_STOPPED = "stopped"
STATUS_FAILED = "failed"

STOP_REASON_FINAL_ANSWER_RETURNED = "final_answer_returned"
STOP_REASON_STEP_LIMIT_REACHED = "step_limit_reached"
STOP_REASON_RETRY_LIMIT_REACHED = "retry_limit_reached"
STOP_REASON_MODEL_ERROR = "model_error"
STOP_REASON_TOOL_TIMEOUT = "tool_timeout"
STOP_REASON_APPROVAL_DENIED = "approval_denied"
STOP_REASON_DELEGATE_FAILED = "delegate_failed"
STOP_REASON_PERSISTENCE_ERROR = "persistence_error"
STOP_REASON_RESUME_LOAD_ERROR = "resume_load_error"


@dataclass
class TaskState:
    run_id: str
    task_id: str
    user_request: str
    status: str = STATUS_RUNNING
    tool_steps: int = 0
    attempts: int = 0
    last_tool: str = ""
    stop_reason: str = ""
    final_answer: str = ""
    checkpoint_id: str = ""
    resume_status: str = ""

    @classmethod
    def create(cls, task_id, user_request, run_id=""):
        """创建运行中的任务状态。

        参数：cls 为状态类；task_id 为任务标识；user_request 为用户请求；
        run_id 为运行标识，为空时自动生成。
        返回：新的 TaskState 实例。
        """
        # 未提供运行标识时，用本地时间和随机 UUID 片段生成一个标识。
        if not run_id:
            run_id = "run_" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:6]
        # 其他状态字段使用 dataclass 中声明的默认值。
        return cls(run_id=run_id, task_id=task_id, user_request=user_request)

    @classmethod
    def from_dict(cls, data):
        """从字典恢复任务状态。

        参数：cls 为状态类；data 为包含任务状态字段的字典。
        返回：转换字段类型并补齐缺省值后的 TaskState 实例。
        """
        # 缺失字段使用默认值；已提供的计数字段需要能转换为整数。
        return cls(
            run_id=str(data.get("run_id", "")),
            task_id=str(data.get("task_id", "")),
            user_request=str(data.get("user_request", "")),
            status=str(data.get("status", STATUS_RUNNING)),
            tool_steps=int(data.get("tool_steps", 0)),
            attempts=int(data.get("attempts", 0)),
            last_tool=str(data.get("last_tool", "")),
            stop_reason=str(data.get("stop_reason", "")),
            final_answer=str(data.get("final_answer", "")),
            checkpoint_id=str(data.get("checkpoint_id", "")),
            resume_status=str(data.get("resume_status", "")),
        )

    def record_attempt(self):
        """记录一次尝试并返回当前状态。

        参数：self 为当前 TaskState 实例。
        """
        # attempt 统计的是“模型被调用了几轮”，不等于 tool_steps。
        self.attempts += 1
        return self

    def record_tool(self, name):
        """记录一次工具步骤及最近使用的工具，并返回当前状态。

        参数：self 为当前状态；name 为工具名称，空值记录为空字符串。
        """
        # tool_steps 只统计真正进入执行阶段的工具调用次数。
        self.tool_steps += 1
        # 保留最近一次工具名称，方便查看当前进度。
        self.last_tool = str(name or "")
        return self

    def stop(self, stop_reason, status=STATUS_STOPPED, final_answer=""):
        """记录停止状态、原因和可选的最终回答。

        参数：self 为当前状态；stop_reason 为停止原因；status 为停止后的状态；
        final_answer 为可选回答，空字符串表示保留原有回答。
        返回：当前 TaskState 实例。
        """
        # stop_reason 和 status 分开存，是为了区分“怎么停的”和“停下时是什么状态”。
        self.status = status
        self.stop_reason = stop_reason
        # 未提供新回答时，不覆盖之前保存的回答。
        if final_answer != "":
            self.final_answer = final_answer
        return self

    def stop_step_limit(self, final_answer=""):
        # 复用 stop()，状态采用默认的 stopped。
        return self.stop(STOP_REASON_STEP_LIMIT_REACHED, final_answer=final_answer)

    def stop_retry_limit(self, final_answer=""):
        # 使用统一的停止方法记录重试上限原因。
        return self.stop(STOP_REASON_RETRY_LIMIT_REACHED, final_answer=final_answer)

    def stop_model_error(self, final_answer=""):
        """以模型错误结束任务，并将状态设为失败。

        参数：self 为当前状态；final_answer 为可选的错误说明或回答。
        返回：更新后的当前实例。
        """
        # 与普通停止不同，模型错误使用 failed 状态。
        return self.stop(STOP_REASON_MODEL_ERROR, status=STATUS_FAILED, final_answer=final_answer)

    def finish_success(self, final_answer):
        """记录任务成功完成及最终回答。

        参数：self 为当前状态；final_answer 为要保存的最终回答。
        返回：更新后的当前实例。
        """
        # 同时更新状态、结束原因和回答，保持成功结果一致。
        self.status = STATUS_COMPLETED
        self.stop_reason = STOP_REASON_FINAL_ANSWER_RETURNED
        self.final_answer = str(final_answer)
        return self

    def to_dict(self):
        """把当前任务状态转换成便于保存和传递的字典。

        参数：self 为当前 TaskState 实例。
        返回：包含所有状态字段及其当前值的字典。
        """
        # 显式列出字段，使输出结构与 from_dict() 的输入对应。
        return {
            "run_id": self.run_id,
            "task_id": self.task_id,
            "user_request": self.user_request,
            "status": self.status,
            "tool_steps": self.tool_steps,
            "attempts": self.attempts,
            "last_tool": self.last_tool,
            "stop_reason": self.stop_reason,
            "final_answer": self.final_answer,
            "checkpoint_id": self.checkpoint_id,
            "resume_status": self.resume_status,
        }
