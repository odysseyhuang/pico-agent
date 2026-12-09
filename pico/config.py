"""Project-local configuration helpers."""
'''
读取和解析项目 .env 配置；
按优先级读取模型服务相关的环境变量。
'''
import os
import re
from pathlib import Path


ENV_KEY_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _strip_quotes(value):
    # 去除配置值首尾的空白。
    value = value.strip()
    # 如果值被单引号或双引号包裹，则去除这层引号。
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _parse_env_line(line):
    # 将 .env 文件中的一行解析为变量名和值。
    line = line.strip()
    # 空行和注释行不产生配置项。
    if not line or line.startswith("#"):
        return None
    # 兼容 Shell 风格的 export NAME=value 写法。
    if line.startswith("export "):
        line = line[len("export "):].strip()
    # 配置行必须包含等号，用于分隔变量名和值。
    if "=" not in line:
        raise ValueError(f"invalid .env line: {line}")
    name, value = line.split("=", 1)
    name = name.strip()
    # 校验变量名格式，避免将非法内容写入环境变量。
    if not ENV_KEY_PATTERN.match(name):
        raise ValueError(f"invalid .env variable name: {name}")
    return name, _strip_quotes(value)


def find_project_env(start):
    # 从给定路径开始，向父目录逐级查找项目的 .env 文件。
    current = Path(start).resolve()
    # 如果传入的是文件，则从该文件所在目录开始查找。
    if current.is_file():
        current = current.parent
    # 先检查当前目录，再检查每一级父目录。
    for path in (current, *current.parents):
        env_path = path / ".env"
        if env_path.exists():
            return env_path
    # 未找到 .env 文件。
    return None


def load_project_env(start, override=True):
    # 查找并加载项目 .env 文件，返回本次加载到的配置。
    env_path = find_project_env(start)
    # 项目没有 .env 时，不修改当前进程环境。
    if env_path is None:
        return {}
    loaded = {}
    # 逐行解析 .env 文件中的配置。
    for line in env_path.read_text(encoding="utf-8").splitlines():
        parsed = _parse_env_line(line)
        # 空行和注释行直接跳过。
        if parsed is None:
            continue
        name, value = parsed
        loaded[name] = value
        # override=True 时覆盖已有变量，否则只补充不存在的变量。
        if override or name not in os.environ:
            os.environ[name] = value
    return loaded


def provider_env(name, legacy_names=(), default=""):
    # 按优先级读取环境变量，如果都没有有效值，就返回默认值。
    for env_name in (name, *legacy_names):
        value = os.environ.get(env_name)
        if value:
            return value
    return default
