"""模型后端适配层。

runtime 只关心一件事：给我一个 prompt，我拿回一段文本。
不同 provider 在 HTTP 接口、响应结构、是否支持 prompt cache 上都有差异，
把不同模型厂商差异抹平成统一的 complete() 接口。
"""

import json
import time
from http.client import RemoteDisconnected
import urllib.error
import urllib.request

OPENAI_COMPATIBLE_USER_AGENT = "pico/0.1"


#主要用于测试、评测和离线实验
class FakeModelClient:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.prompts = []
        self.supports_prompt_cache = False
        self.last_completion_metadata = {}

    def complete(self, prompt, max_new_tokens, **kwargs):
        self.prompts.append(prompt)
        if not getattr(self, "last_completion_metadata", None):
            self.last_completion_metadata = {}
        if not self.outputs:
            raise RuntimeError("fake model ran out of outputs")
        return self.outputs.pop(0)


class OllamaModelClient:
    def __init__(self, model, host, temperature, top_p, timeout):
        self.model = model
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.top_p = top_p
        self.timeout = timeout
        self.supports_prompt_cache = False
        self.last_completion_metadata = {}

    def complete(self, prompt, max_new_tokens, **kwargs):
        # Ollama 当前不支持我们这里接入的 prompt cache 语义，
        # 所以 runtime 传下来的缓存参数会被忽略。
        self.last_completion_metadata = {}
        # pyload保存了本次请求要发给ollama的模型、提示词及生成设置
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "raw": False, # 是否跳过提示词模板，即使用ollama的默认提示词模板
            "think": False,
            "options": {
                "num_predict": max_new_tokens,
                "temperature": self.temperature,
                "top_p": self.top_p,
            },
        }
        # 构造 HTTP 请求对象；这一步只准备请求，尚未发送。
        request = urllib.request.Request(
            # Ollama 服务地址加上文本生成接口路径，组成完整 URL。
            self.host + "/api/generate",
            # 先把 Python 字典转成 JSON 字符串，再编码成 HTTP 请求体所需的字节。
            data=json.dumps(payload).encode("utf-8"),
            # 请求头告诉服务端：请求体的数据格式是 JSON。
            headers={"Content-Type": "application/json"},
            # POST 表示向该接口提交请求数据。
            method="POST",
        )
        try:
            # urlopen 才真正发送请求并等待响应；timeout 限制网络操作的等待时间。
            # with 结束时会关闭响应对象，释放连接等资源。
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                # 读取响应字节，按 UTF-8 解码，再将 JSON 字符串解析成 Python 对象。
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            # 服务端返回 HTTP 错误时，读取响应体以提供更具体的错误信息。
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama request failed with HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            # 连接等 URL 访问失败时，提示检查服务地址和 Ollama 是否运行。
            raise RuntimeError(
                "Could not reach Ollama.\n"
                "Make sure `ollama serve` is running and the model is available.\n"
                f"Host: {self.host}\n"
                f"Model: {self.model}"
            ) from exc

        # 即使收到了响应，响应内容中也可能包含 Ollama 报告的错误。
        if data.get("error"):
            raise RuntimeError(f"Ollama error: {data['error']}")
        # 只把生成文本交给调用方；缺少 response 字段时返回空字符串。
        return data.get("response", "")


def _normalize_versioned_base_url(base_url):
    base = str(base_url).rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    return base


def _extract_openai_text(data):
    """从几种常见的 OpenAI 兼容响应结构中提取第一段文本。

    参数：data 为已解析成字典的响应数据；找不到文本时返回空字符串。
    """
    # 有些响应直接在顶层提供 output_text；非空时优先使用。
    if data.get("output_text"):
        return data["output_text"]

    # 另一种结构把内容放在 output 列表的各个 item 的 content 列表里。
    # get 的第二个参数 [] 是字段缺失时的默认值，让循环直接跳过。
    for item in data.get("output", []):
        for content in item.get("content", []):
            # 确认内容项是字典后再读取 text；只返回遇到的第一段非空文本。
            if isinstance(content, dict):
                text = content.get("text")
                if text:
                    return text

    # 兼容另一种响应结构：choices 列表中的 message.content。
    choices = data.get("choices", [])
    if choices:
        # 只检查第一个候选结果；message 缺失时使用空字典。
        message = choices[0].get("message", {})
        content = message.get("content")
        # content 可能直接是字符串，也可能是由多个内容项组成的列表。
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            for item in content:
                # 列表中只处理字典项，并返回第一段非空 text。
                if isinstance(item, dict):
                    text = item.get("text")
                    if text:
                        return text

    # 上述位置都没有可用文本时，返回空字符串供调用方处理。
    return ""


def _extract_openai_text_from_sse(body_text):
    """从已读取的 SSE 响应文本中提取模型回答。
    参数：body_text 是包含多行 SSE 数据的字符串。
    """
    # 保存最近的完整响应对象，以及逐次收到的文本增量。
    last_response = None
    deltas = []
    # 此实现逐行检查 data: 内容，适用于这里预期的单行 JSON 事件。
    for line in body_text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        # 去掉 SSE 的 data: 前缀；空数据和结束标记不需要解析。
        payload = line[len("data:"):].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            # 无法解析的行直接跳过，继续尝试后续事件。
            continue
        event_type = event.get("type", "")
        if event_type == "response.output_text.delta":
            # delta 是新增文本片段，按到达顺序累积，暂不返回。
            delta = event.get("delta")
            if isinstance(delta, str):
                deltas.append(delta)
            continue
        if event_type == "response.output_text.done":
            # 完成事件若提供非空文本，直接返回，无需再拼接增量。
            text = event.get("text")
            if isinstance(text, str) and text:
                return text
        # 有些事件把文本放在 part 中；找到后立即返回。
        part = event.get("part")
        if isinstance(part, dict):
            text = part.get("text")
            if isinstance(text, str) and text:
                return text
        # item 使用与普通响应类似的结构，复用已有的文本提取函数。
        item = event.get("item")
        if isinstance(item, dict):
            text = _extract_openai_text({"output": [item]})
            if text:
                return text
        # response 可能包含完整响应；先保存，再尝试从中提取文本。
        response = event.get("response")
        if isinstance(response, dict):
            last_response = response
            text = _extract_openai_text(response)
            if text:
                return text
        # 兼容事件本身就是普通响应结构的情况。
        text = _extract_openai_text(event)
        if text:
            return text
    # 没有提前找到文本时，将累积的增量按顺序拼成回答。
    if deltas:
        return "".join(deltas)
    # 最后尝试最近保存的响应；仍没有文本则返回空字符串。
    if isinstance(last_response, dict):
        return _extract_openai_text(last_response)
    return ""


def _extract_openai_response_from_sse(body_text):
    # 从 SSE 文本提取回答，并尽量保留响应数据供调用方读取元数据。
    # 最近见到的 response 可能包含 usage；deltas 按顺序保存文本增量。
    last_response = None
    deltas = []
    # 逐行处理预期的单行 data: JSON，不是完整的通用 SSE 解析器。
    for line in body_text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[len("data:"):].strip()
        if not payload or payload == "[DONE]":
            continue
        # 忽略无法解析的事件，继续处理后面的数据。
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            continue
        # 遇到响应对象就记录；完成事件若有文本，同时返回文本和完整对象。
        response = event.get("response")
        if isinstance(response, dict):
            last_response = response
            if event.get("type") == "response.completed":
                text = _extract_openai_text(response)
                if text:
                    return text, response
        event_type = event.get("type", "")
        if event_type == "response.output_text.delta":
            # 逐段累积文本，供没有更早返回完整文本时拼接使用。
            delta = event.get("delta")
            if isinstance(delta, str):
                deltas.append(delta)
        elif event_type == "response.output_text.done":
            # 一旦拿到完成文本就返回；此时后续事件尚未读取，元数据可能不完整。
            text = event.get("text")
            if isinstance(text, str) and text:
                return text, last_response or {}
        else:
            # 兼容事件自身具有普通响应结构的情况，返回事件供调用方检查。
            text = _extract_openai_text(event)
            if text:
                return text, event
    # 没有提前返回时，优先拼接增量，并附上已见过的最近响应。
    if deltas:
        return "".join(deltas), last_response or {}
    # 没有增量时再尝试最近响应；完全没有可用内容则返回空值。
    if isinstance(last_response, dict):
        return _extract_openai_text(last_response), last_response
    return "", {}


def _extract_usage_cache_details(data):
    # 把不同 OpenAI-compatible 返回里的 usage 字段整理成统一结构，
    # 让 runtime/trace/report 不需要关心 provider 细节。
    usage = data.get("usage") or {}
    input_tokens = usage.get("input_tokens", usage.get("prompt_tokens"))
    output_tokens = usage.get("output_tokens", usage.get("completion_tokens"))
    input_details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
    cached_tokens = int(input_details.get("cached_tokens") or 0)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": usage.get("total_tokens"),
        "cached_tokens": cached_tokens,
        "cache_hit": cached_tokens > 0,
    }


class OpenAICompatibleModelClient:
    def __init__(self, model, base_url, api_key, temperature, timeout):
        self.model = model
        self.base_url = _normalize_versioned_base_url(base_url)
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = timeout
        # 当前只在明确支持 prompt cache 语义的后端上启用这条链路，
        # 避免对不支持的后端传一个“看起来统一、其实没意义”的伪参数。
        self.supports_prompt_cache = any(host in self.base_url for host in ("openai.com", "right.codes"))
        self.last_completion_metadata = {}

    def complete(self, prompt, max_new_tokens, prompt_cache_key=None, prompt_cache_retention=None):
        """向 OpenAI-compatible `/responses` 接口发起一次模型调用。

        为什么存在：
        runtime 不应该知道 HTTP 细节、SSE 细节、usage 字段长什么样，
        更不应该自己去判断 prompt cache 参数要不要带。这个函数把这些后端
        细节都包起来，对上层暴露统一的 `complete()` 行为。

        输入 / 输出：
        - 输出：模型最终文本；同时把 usage / cached_tokens 等元数据写进
          `self.last_completion_metadata`

        在 agent 链路里的位置：
        它位于 `Pico.ask()` 的模型调用阶段，是稳定前缀缓存复用链路真正
        落到 provider API 的地方。
        """
        self.last_completion_metadata = {}
        payload = {
            "model": self.model,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": prompt,
                        }
                    ],
                }
            ],
            "max_output_tokens": max_new_tokens,
            "stream": False,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        # runtime 传入的是“稳定前缀”的签名，而不是整段 prompt 的签名。
        # 这样缓存复用针对的是稳定段，不会因为动态 history 每轮变化而失效。
        if self.supports_prompt_cache and prompt_cache_key:
            payload["prompt_cache_key"] = prompt_cache_key
        if self.supports_prompt_cache and prompt_cache_retention:
            payload["prompt_cache_retention"] = prompt_cache_retention

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": OPENAI_COMPATIBLE_USER_AGENT,
        }

        # 如果配置了 API 密钥，就把它放进 HTTP 请求头，用于向服务端验证身份
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        request = urllib.request.Request(
            self.base_url + "/responses",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        # 最多尝试 3 次（包含第一次请求）；attempt 的值依次是 0、1、2。
        attempts = 3
        for attempt in range(attempts):
            try:
                # 发送请求并等待响应；with 结束时关闭响应对象。
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    # 将响应体从字节解码为文本，稍后再按响应格式解析。
                    body_text = response.read().decode("utf-8")
                    # getattr 在没有 headers 属性时返回空字典；or 也处理空值。
                    headers = getattr(response, "headers", {}) or {}
                    # 保存响应内容类型，后面用它判断是普通 JSON 还是事件流。
                    content_type = headers.get("Content-Type", "")
                # 请求和读取都成功，退出重试循环。
                break
            except urllib.error.HTTPError as exc:
                # HTTP 错误包含服务端响应；读取响应体以便报告失败原因。
                body = exc.read().decode("utf-8", errors="replace")
                # 仅对状态码 >= 500 且仍有剩余次数的错误进行重试。
                if exc.code >= 500 and attempt < attempts - 1:
                    # 两次重试前分别等待 0.5 秒和 1 秒，避免立即重复请求。
                    time.sleep(0.5 * (attempt + 1))
                    continue
                # 不重试或已用完次数时，转换为 RuntimeError 并保留原异常链。
                raise RuntimeError(f"OpenAI-compatible request failed with HTTP {exc.code}: {body}") from exc
            except (urllib.error.URLError, RemoteDisconnected) as exc:
                # URL 访问失败或远端断开时，只要还有次数就等待后重试。
                if attempt < attempts - 1:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                # 最后一次仍失败时报告后端地址和模型，方便排查连接问题。
                raise RuntimeError(
                    "Could not reach the OpenAI-compatible backend.\n"
                    f"Base URL: {self.base_url}\n"
                    f"Model: {self.model}"
                ) from exc

        # 有些兼容后端返回普通 JSON，有些返回 SSE。
        # 这里两种都接住，并尽量统一抽取文本和 usage/cache 元数据。
        if content_type.startswith("text/event-stream") or body_text.lstrip().startswith("data:"):
            text, response_data = _extract_openai_response_from_sse(body_text)
            if isinstance(response_data, dict) and response_data:
                # 这些元数据会一路传回 runtime，进入 trace 和 report，
                # 用来观察 prompt cache 是否真的命中。
                self.last_completion_metadata = {
                    "prompt_cache_supported": self.supports_prompt_cache,
                    "prompt_cache_key": prompt_cache_key,
                    "prompt_cache_retention": prompt_cache_retention,
                    **_extract_usage_cache_details(response_data),
                }
            if text:
                return text
            raise RuntimeError("OpenAI-compatible error: could not extract text from event stream response")

        try:
            data = json.loads(body_text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "OpenAI-compatible error: backend returned non-JSON content that could not be parsed"
            ) from exc
        if data.get("error"):
            raise RuntimeError(f"OpenAI-compatible error: {data['error']}")
        self.last_completion_metadata = {
            "prompt_cache_supported": self.supports_prompt_cache,
            "prompt_cache_key": prompt_cache_key,
            "prompt_cache_retention": prompt_cache_retention,
            **_extract_usage_cache_details(data),
        }
        return _extract_openai_text(data)


def _extract_anthropic_text(data):
    for item in data.get("content", []):
        if isinstance(item, dict) and item.get("type") == "text":
            text = item.get("text")
            if isinstance(text, str) and text:
                return text
    return ""


class AnthropicCompatibleModelClient:
    def __init__(self, model, base_url, api_key, temperature, timeout):
        self.model = model
        self.base_url = _normalize_versioned_base_url(base_url)
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = timeout
        self.supports_prompt_cache = False
        self.last_completion_metadata = {}

    def complete(self, prompt, max_new_tokens, prompt_cache_key=None, prompt_cache_retention=None):
        # 为了保持统一接口，runtime 仍然会传缓存参数进来；
        # 这里只是显式丢弃，因为当前 Anthropic-compatible 路径没有接缓存复用。
        del prompt_cache_key, prompt_cache_retention
        self.last_completion_metadata = {}
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt,
                        }
                    ],
                }
            ],
            "max_tokens": max_new_tokens,
            "stream": False,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature

        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }

        request = urllib.request.Request(
            self.base_url + "/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        attempts = 3
        for attempt in range(attempts):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body_text = response.read().decode("utf-8")
                break
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if exc.code >= 500 and attempt < attempts - 1:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise RuntimeError(f"Anthropic-compatible request failed with HTTP {exc.code}: {body}") from exc
            except (urllib.error.URLError, RemoteDisconnected) as exc:
                if attempt < attempts - 1:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise RuntimeError(
                    "Could not reach the Anthropic-compatible backend.\n"
                    f"Base URL: {self.base_url}\n"
                    f"Model: {self.model}"
                ) from exc

        try:
            data = json.loads(body_text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "Anthropic-compatible error: backend returned non-JSON content that could not be parsed"
            ) from exc
        if data.get("error"):
            raise RuntimeError(f"Anthropic-compatible error: {data['error']}")
        text = _extract_anthropic_text(data)
        if text:
            return text
        raise RuntimeError("Anthropic-compatible error: could not extract text from response")
