# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""DSPy bash tool implementation for trae-agent."""

import asyncio
import os
from typing import Optional

import dspy


class _BashSession:
    """A session of a bash shell for persistent state across commands."""

    def __init__(self):
        self._started = False
        self._timed_out = False
        self._process = None
        self.command = "/bin/bash"
        self._output_delay = 0.2  # seconds
        self._timeout = 120.0  # seconds
        self._sentinel = ",,,,bash-command-exit-__ERROR_CODE__-banner,,,,"

    async def start(self):
        """Start the bash session."""
        if self._started:
            return

        # Windows compatibility
        if os.name != "nt":  # Unix-like systems
            self._process = await asyncio.create_subprocess_shell(
                self.command,
                shell=True,
                bufsize=0,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                preexec_fn=os.setsid,
            )
        else:
            self._process = await asyncio.create_subprocess_shell(
                "cmd.exe /v:on",  # enable delayed expansion
                shell=True,
                bufsize=0,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

        self._started = True

    async def stop(self):
        """Stop the bash session."""
        if not self._started or self._process is None:
            return
        if self._process.returncode is not None:
            return
        self._process.terminate()
        await self._process.communicate()

    async def run(self, command: str) -> str:
        """Run a command in the bash session."""
        if not self._started or self._process is None:
            raise RuntimeError("Session has not started.")
        if self._process.returncode is not None:
            return f"bash has exited with returncode {self._process.returncode}."
        if self._timed_out:
            raise RuntimeError(f"timed out: bash has not returned in {self._timeout} seconds")

        assert self._process.stdin
        assert self._process.stdout
        assert self._process.stderr

        error_code = 0
        sentinel_before, pivot, sentinel_after = self._sentinel.partition("__ERROR_CODE__")
        assert pivot == "__ERROR_CODE__"

        errcode_retriever = "!errorlevel!" if os.name == "nt" else "$?"
        command_sep = "&" if os.name == "nt" else ";"

        # Send command
        self._process.stdin.write(
            b"(\n"
            + command.encode()
            + f"\n){command_sep} echo {self._sentinel.replace('__ERROR_CODE__', errcode_retriever)}\n".encode()
        )
        await self._process.stdin.drain()

        # Read output
        try:
            async with asyncio.timeout(self._timeout):
                while True:
                    await asyncio.sleep(self._output_delay)
                    output: str = self._process.stdout._buffer.decode()
                    if sentinel_before in output:
                        output, pivot, exit_banner = output.rpartition(sentinel_before)
                        assert pivot

                        error_code_str, pivot, _ = exit_banner.partition(sentinel_after)
                        if not pivot or not error_code_str.isdecimal():
                            continue

                        error_code = int(error_code_str)
                        break
        except asyncio.TimeoutError:
            self._timed_out = True
            raise RuntimeError(f"timed out: bash has not returned in {self._timeout} seconds")

        if output.endswith("\n"):
            output = output[:-1]

        error: str = self._process.stderr._buffer.decode()
        if error.endswith("\n"):
            error = error[:-1]

        # Clear buffers
        self._process.stdout._buffer.clear()
        self._process.stderr._buffer.clear()

        if error:
            return f"Error: {error}"
        return output


# Global bash session for persistence
_bash_session = None


def get_bash_session():
    """Get or create bash session."""
    global _bash_session
    if _bash_session is None:
        _bash_session = _BashSession()
    return _bash_session


def bash_tool(command: str, restart: bool = False) -> str:
    """
    Run commands in a bash shell with persistent state across command calls.

    * When invoking this tool, the contents of the "command" parameter does NOT need to be XML-escaped.
    * You have access to a mirror of common linux and python packages via apt and pip.
    * State is persistent across command calls and discussions with the user.
    * To inspect a particular line range of a file, e.g. lines 10-25, try 'sed -n 10,25p /path/to/the/file'.
    * Please avoid commands that may produce a very large amount of output.
    * Please run long lived commands in the background, e.g. 'sleep 10 &' or start a server in the background.

    Args:
        command: The bash command to run
        restart: Set to true to restart the bash session

    Returns:
        Command output or error message

    Example:
        result = bash_tool("ls -la")
        result = bash_tool("echo 'Hello World'", restart=True)
    """
    global _bash_session

    try:
        if restart or _bash_session is None:
            # Restart session
            if _bash_session is not None:
                asyncio.run(_bash_session.stop())
            _bash_session = _BashSession()
            asyncio.run(_bash_session.start())
            return "Bash session restarted."

        # Run command
        return asyncio.run(_bash_session.run(command))

    except Exception as e:
        return f"Error executing bash command: {str(e)}"


# Create DSPy Tool instance
def get_bash_tool() -> dspy.Tool:
    """Get DSPy Tool instance for bash."""
    return dspy.Tool(
        func=bash_tool,
        name="bash",
        desc=bash_tool.__doc__
    )
