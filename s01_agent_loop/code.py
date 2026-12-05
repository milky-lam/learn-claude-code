#!/usr/bin/env python3
"""
s01_agent_loop.py - Agent 核心循环（The Agent Loop）

AI 编程 Agent 的全部核心秘密浓缩为一个循环模式：

    while True:
        response = LLM(messages, tools)
        if response 不包含 tool_use:
            break
        执行工具
        将执行结果追加回 messages，进入下一轮循环

    +----------+      +-------+      +---------+
    |   User   | ---> |  LLM  | ---> |  Tool   |
    |  prompt  |      |       |      | execute |
    +----------+      +---+---+      +----+----+
                          ^               |
                          |   tool_result |
                          +---------------+
                            (循环持续进行)

核心思想：不断将工具执行结果（tool_result）喂回给大模型，
直到模型判断任务已完成、不再发起工具调用为止。
后续章节会在此核心循环之上逐步增加权限审批、Hooks、记忆与生命周期控制。

使用方式：
    pip install anthropic python-dotenv
    配置 .env 中的 ANTHROPIC_API_KEY / MODEL_ID（可选 ANTHROPIC_BASE_URL）
    python s01_agent_loop/code.py
"""

import os
import subprocess

# ---------------------------------------------------------------------------
# 1. 终端输入体验增强（仅 Unix/macOS 生效）
# ---------------------------------------------------------------------------
try:
    import readline
    # 修复 macOS libedit 下输入中文（UTF-8）按退格键删除异常的问题（#143）
    readline.parse_and_bind('set bind-tty-special-chars off')
    readline.parse_and_bind('set input-meta on')
    readline.parse_and_bind('set output-meta on')
    readline.parse_and_bind('set convert-meta off')
except ImportError:
    # Windows 标准库默认没有 readline，直接忽略即可
    pass

from anthropic import Anthropic
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# 2. 加载环境变量并初始化 Anthropic 客户端
# ---------------------------------------------------------------------------
# override=True：优先使用当前目录 .env 文件中的配置，覆盖同名系统环境变量
load_dotenv(override=True)

# 若使用第三方 Anthropic 兼容网关（如 DeepSeek、GLM 等），
# 移除可能残留的 ANTHROPIC_AUTH_TOKEN，避免与 ANTHROPIC_API_KEY 鉴权头冲突
if os.getenv("ANTHROPIC_BASE_URL"):
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

# base_url 为 None 时默认请求官方 https://api.anthropic.com
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
# 从环境变量读取模型名（未配置将直接抛出 KeyError）
MODEL = os.environ["MODEL_ID"]


class Color:
    """终端 ANSI 颜色转义常量，避免在业务代码中散落魔法字符串。"""
    CYAN = "\033[36m"    # 青色：用于用户输入提示符
    YELLOW = "\033[33m"  # 黄色：用于高亮 Agent 即将执行的命令
    RESET = "\033[0m"    # 重置：恢复终端默认前景色


# ---------------------------------------------------------------------------
# 3. 构造系统提示词（System Prompt）与工具声明（Tools Schema）
# ---------------------------------------------------------------------------
# 根据当前操作系统告知模型应使用的命令语法，避免在 Windows 上生成 ls/grep 等 Unix 命令
ENVIRONMENT_PROMPT = (
    "Windows: the bash tool runs through cmd.exe; use cmd.exe syntax, not Unix "
    "Bash or PowerShell syntax"
    if os.name == "nt"
    else "Unix-like: the bash tool runs the system shell"
)

# 注入当前工作目录与执行环境，并要求模型“优先动手执行，少废话解释”
SYSTEM = (
    f"You are a coding agent at {os.getcwd()}. Environment: {ENVIRONMENT_PROMPT}. "
    "Use bash to solve tasks. Act, don't explain."
)

# 向模型暴露的工具清单：s01 仅提供最基础但最通用的单个工具 —— bash
TOOLS = [{
    "name": "bash",
    "description": "Run a shell command.",
    "input_schema": {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    },
}]


# ---------------------------------------------------------------------------
# 4. 工具执行层（Tool Execution）
# ---------------------------------------------------------------------------
def run_bash(command: str) -> str:
    """在当前工作目录执行一条 shell 命令，并返回合并后的标准输出与错误输出。

    Args:
        command: 模型生成的待执行命令字符串。

    Returns:
        命令执行输出（最多截断保留前 50,000 字符），或拦截/报错信息。
    """
    # 最简黑名单拦截，防止模型误执行高危破坏性命令
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(d in command for d in dangerous):
        return "Error: Dangerous command blocked"
    try:
        # shell=True：Windows 下通过 cmd.exe 执行，Unix 下通过 /bin/sh 执行
        # errors="replace"：遇到非法编码字节时用替换符占位，防止解码崩溃
        # timeout=120：单条命令最长等待 120 秒，避免交互式或死循环命令卡死
        r = subprocess.run(
            command,
            shell=True,
            cwd=os.getcwd(),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=120,
        )
        out = (r.stdout + r.stderr).strip()
        # 截断过长输出，避免单次工具结果撑爆模型上下文窗口
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"
    except (FileNotFoundError, OSError) as e:
        return f"Error: {e}"


# ---------------------------------------------------------------------------
# 5. Agent 核心循环（The Core Agent Loop）
# ---------------------------------------------------------------------------
def agent_loop(messages: list) -> None:
    """驱动大模型与本地工具之间的多轮交互循环，原地更新 messages 列表。

    流程：
        1. 将完整对话历史 + 工具定义发送给 LLM；
        2. 将模型回复（含思考文本与 tool_use 块）追加到 messages；
        3. 若模型未发起任何 tool_use，说明已得出最终答复，直接返回；
        4. 否则依次执行每个工具调用，将结果打包为 tool_result 以 user 角色追加，
           进入下一轮循环继续推理。

    Args:
        messages: 遵循 Anthropic Messages API 格式的对话消息列表（会被原地修改）。
    """
    while True:
        # 发起一次模型推理，允许模型选择返回纯文本或调用 TOOLS 中的工具
        response = client.messages.create(
            model=MODEL,
            system=SYSTEM,
            messages=messages,
            tools=TOOLS,
            max_tokens=8000,
        )

        # 将模型本轮回复写入历史（必须原样保留 tool_use block，以便后续与 tool_result 配对）
        messages.append({"role": "assistant", "content": response.content})

        # 提取模型本轮发起的所有工具调用请求
        tool_calls = [
            block for block in response.content if block.type == "tool_use"
        ]
        # 没有工具调用意味着模型认为任务已完成，退出循环
        if not tool_calls:
            return

        # 逐个执行模型请求的命令，并按 Anthropic 协议格式收集 tool_result
        results = []
        for block in tool_calls:
            print(f"{Color.YELLOW}$ {block.input['command']}{Color.RESET}")
            output = run_bash(block.input["command"])
            # 终端仅预览前 200 字符防止刷屏，但完整 output 会回传给模型
            print(output[:200])
            results.append({
                "type": "tool_result",
                "tool_use_id": block.id,  # 必须与对应 tool_use 的 id 一一匹配
                "content": output,
            })

        # Anthropic 协议要求：工具执行结果作为下一条 role="user" 消息反馈给模型
        messages.append({"role": "user", "content": results})


# ---------------------------------------------------------------------------
# 6. 命令行交互入口（REPL）
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("s01: Agent Loop")
    print("Enter a question, press Enter to send. Type q to quit.\n")

    # 保存整个会话的多轮上下文历史（跨问题持续累积）
    history = []
    while True:
        try:
            query = input(f"{Color.CYAN}s01 >> {Color.RESET}")
        except (EOFError, KeyboardInterrupt):
            # 捕获 Ctrl+C 或输入流结束，优雅退出
            break
        if not query.strip():
            continue
        if query.strip().lower() in ("q", "exit"):
            break

        # 将用户输入加入历史，交给 agent_loop 自动完成多轮“思考 -> 执行 -> 观察”
        history.append({"role": "user", "content": query})
        agent_loop(history)

        # 循环结束后，history[-1] 即为模型最后一次 assistant 回复，提取其中的文本块打印
        response_content = history[-1]["content"]
        if isinstance(response_content, list):
            for block in response_content:
                if getattr(block, "type", None) == "text":
                    print(block.text)
        print()
