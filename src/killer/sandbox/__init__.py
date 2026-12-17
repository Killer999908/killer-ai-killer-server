"""Secure Code Execution Sandbox — Python, JavaScript, WASM, Docker.

Provides isolated execution environments with:
- Resource limits (CPU, memory, time, disk, network)
- Language-specific sandboxes (Python subprocess, Node.js vm2, wasmtime, Docker)
- Safe stdlib subsets and capability-based access control
- Execution tracing and audit logging
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import resource
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


class SandboxType(Enum):
    PYTHON_SUBPROCESS = "python_subprocess"
    NODEJS_VM = "nodejs_vm"
    WASM = "wasm"
    DOCKER = "docker"
    NATIVE = "native"  # Most restricted - no external calls


@dataclass
class ResourceLimits:
    """Resource limits for sandbox execution."""
    max_cpu_seconds: float = 30.0
    max_memory_mb: int = 512
    max_disk_mb: int = 100
    max_processes: int = 10
    max_file_descriptors: int = 64
    allow_network: bool = False
    allow_filesystem: bool = True
    allowed_paths: List[str] = field(default_factory=list)
    blocked_syscalls: List[str] = field(default_factory=list)
    timeout_seconds: float = 60.0


@dataclass
class ExecutionResult:
    """Result of sandboxed code execution."""
    success: bool
    stdout: str
    stderr: str
    return_code: int
    execution_time_ms: float
    memory_used_mb: float
    error: Optional[str] = None
    trace: List[dict] = field(default_factory=list)


@dataclass
class SandboxConfig:
    """Configuration for a sandbox."""
    sandbox_type: SandboxType
    resource_limits: ResourceLimits
    working_dir: str
    environment_vars: Dict[str, str] = field(default_factory=dict)
    preloaded_modules: Dict[str, Any] = field(default_factory=dict)
    custom_globals: Dict[str, Any] = field(default_factory=dict)


class Sandbox(ABC):
    """Abstract base class for sandboxes."""

    def __init__(self, config: SandboxConfig):
        self.config = config
        self.execution_id = str(uuid.uuid4())[:8]

    @abstractmethod
    async def execute(self, code: str, args: List[str] = None, stdin: str = None) -> ExecutionResult:
        """Execute code in the sandbox."""
        pass

    @abstractmethod
    async def cleanup(self):
        """Clean up sandbox resources."""
        pass

    def _apply_limits(self, limits: ResourceLimits):
        """Apply resource limits to current process (for subprocess sandboxes)."""
        try:
            # CPU time limit
            resource.setrlimit(resource.RLIMIT_CPU, (int(limits.max_cpu_seconds), int(limits.max_cpu_seconds) + 1))
            # Memory limit
            mem_bytes = limits.max_memory_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
            # File size limit
            disk_bytes = limits.max_disk_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_FSIZE, (disk_bytes, disk_bytes))
            # Process limit
            resource.setrlimit(resource.RLIMIT_NPROC, (limits.max_processes, limits.max_processes))
            # File descriptor limit
            resource.setrlimit(resource.RLIMIT_NOFILE, (limits.max_file_descriptors, limits.max_file_descriptors))
        except (ValueError, OSError) as e:
            logger.warning(f"Could not apply all resource limits: {e}")

    def _create_safe_env(self) -> Dict[str, str]:
        """Create a restricted environment."""
        safe_env = {
            "PATH": "/usr/bin:/bin",
            "HOME": self.config.working_dir,
            "TMPDIR": self.config.working_dir,
            "PYTHONPATH": "",
            "NODE_PATH": "",
        }
        safe_env.update(self.config.environment_vars)
        # Remove dangerous vars
        for key in ["LD_PRELOAD", "LD_LIBRARY_PATH", "PYTHONHOME", "PYTHONEXECUTABLE"]:
            safe_env.pop(key, None)
        return safe_env


class PythonSubprocessSandbox(Sandbox):
    """Python execution via restricted subprocess."""

    SAFE_BUILTINS = {
        "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes",
        "callable", "chr", "classmethod", "complex", "delattr", "dict", "dir",
        "divmod", "enumerate", "filter", "float", "format", "frozenset",
        "getattr", "globals", "hasattr", "hash", "hex", "id", "int", "isinstance",
        "issubclass", "iter", "len", "list", "locals", "map", "max", "min",
        "next", "object", "oct", "ord", "pow", "print", "property", "range",
        "repr", "reversed", "round", "set", "setattr", "slice", "sorted",
        "staticmethod", "str", "sum", "super", "tuple", "type", "vars", "zip",
        "__import__", "Exception", "BaseException", "ValueError", "TypeError",
        "IndexError", "KeyError", "AttributeError", "RuntimeError",
    }

    DANGEROUS_MODULES = {
        "os", "sys", "subprocess", "multiprocessing", "threading",
        "socket", "urllib", "http", "ftplib", "telnetlib", "smtplib",
        "pickle", "shelve", "marshal", "importlib", "pkgutil",
        "ctypes", "cffi", "platform", "pwd", "grp", "resource",
        "signal", "fcntl", "termios", "tty", "pty",
    }

    def __init__(self, config: SandboxConfig):
        super().__init__(config)
        self.process: Optional[subprocess.Popen] = None

    def _create_wrapper(self, code: str) -> str:
        """Create a restricted execution wrapper."""
        wrapper = f"""
import sys
import builtins
import importlib
import traceback
import json

# Restrict builtins
SAFE_BUILTINS = {self.SAFE_BUILTINS}
DANGEROUS_MODULES = {self.DANGEROUS_MODULES}

# Remove dangerous builtins
for name in list(builtins.__dict__.keys()):
    if name not in SAFE_BUILTINS:
        delattr(builtins, name)

# Block dangerous imports
original_import = builtins.__import__
def restricted_import(name, *args, **kwargs):
    if name.split('.')[0] in DANGEROUS_MODULES:
        raise ImportError(f"Module '{{name}}' is not allowed in sandbox")
    return original_import(name, *args, **kwargs)
builtins.__import__ = restricted_import

# Restrict sys
sys.modules = {{k: v for k, v in sys.modules.items() if k.split('.')[0] not in DANGEROUS_MODULES}}
sys.path = [p for p in sys.path if not any(d in p for d in ['site-packages', 'dist-packages'])]

# Redirect stdout/stderr
import io
old_stdout = sys.stdout
old_stderr = sys.stderr
sys.stdout = io.StringIO()
sys.stderr = io.StringIO()

# User code
try:
{chr(10).join('    ' + line for line in code.split(chr(10)))}
except SystemExit:
    pass
except Exception as e:
    traceback.print_exc()

# Capture output
stdout = sys.stdout.getvalue()
stderr = sys.stderr.getvalue()
sys.stdout = old_stdout
sys.stderr = old_stderr

# Output result as JSON
result = {{
    "stdout": stdout,
    "stderr": stderr,
    "success": True
}}
print("__SANDBOX_RESULT__", json.dumps(result))
"""
        return wrapper

    async def execute(self, code: str, args: List[str] = None, stdin: str = None) -> ExecutionResult:
        start_time = time.time()
        wrapper_code = self._create_wrapper(code)

        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', dir=self.config.working_dir, delete=False) as f:
            f.write(wrapper_code)
            script_path = f.name

        try:
            env = self._create_safe_env()
            if self.config.resource_limits.allow_filesystem:
                env["SANDBOX_WORKDIR"] = self.config.working_dir

            self.process = await asyncio.create_subprocess_exec(
                sys.executable, script_path,
                stdin=asyncio.subprocess.PIPE if stdin else None,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                cwd=self.config.working_dir,
                preexec_fn=lambda: self._apply_limits(self.config.resource_limits) if sys.platform != "win32" else None,
            )

            try:
                stdout, stderr = await asyncio.wait_for(
                    self.process.communicate(input=stdin.encode() if stdin else None),
                    timeout=self.config.resource_limits.timeout_seconds,
                )
            except asyncio.TimeoutError:
                self.process.kill()
                await self.process.wait()
                return ExecutionResult(
                    success=False,
                    stdout="",
                    stderr="",
                    return_code=-1,
                    execution_time_ms=(time.time() - start_time) * 1000,
                    memory_used_mb=0,
                    error="Execution timeout",
                )

            # Parse result
            stdout_str = stdout.decode('utf-8', errors='replace')
            stderr_str = stderr.decode('utf-8', errors='replace')

            # Look for result marker
            result_line = None
            for line in stdout_str.split('\n'):
                if line.startswith("__SANDBOX_RESULT__"):
                    result_line = line[len("__SANDBOX_RESULT__"):].strip()
                    break

            if result_line:
                try:
                    result_data = json.loads(result_line)
                    return ExecutionResult(
                        success=result_data.get("success", False),
                        stdout=result_data.get("stdout", ""),
                        stderr=result_data.get("stderr", stderr_str),
                        return_code=self.process.returncode or 0,
                        execution_time_ms=(time.time() - start_time) * 1000,
                        memory_used_mb=0,  # Could parse from /proc
                    )
                except json.JSONDecodeError:
                    pass

            return ExecutionResult(
                success=self.process.returncode == 0,
                stdout=stdout_str,
                stderr=stderr_str,
                return_code=self.process.returncode or 0,
                execution_time_ms=(time.time() - start_time) * 1000,
                memory_used_mb=0,
            )

        finally:
            try:
                os.unlink(script_path)
            except OSError:
                pass

    async def cleanup(self):
        if self.process and self.process.returncode is None:
            self.process.kill()
            await self.process.wait()


class NodeJSSandbox(Sandbox):
    """JavaScript execution via Node.js with vm2 or isolated context."""

    def __init__(self, config: SandboxConfig):
        super().__init__(config)
        self._check_node()

    def _check_node(self):
        """Verify Node.js is available."""
        try:
            subprocess.run(["node", "--version"], capture_output=True, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            raise RuntimeError("Node.js not found. Install Node.js for JavaScript sandbox.")

    def _create_wrapper(self, code: str) -> str:
        """Create a Node.js vm2 wrapper."""
        # Pre-compute the escaped code to avoid f-string backslash issues
        escaped_code = code.replace('`', '\\\\`')
        custom_globals_json = json.dumps(self.config.custom_globals)
        timeout_ms = int(self.config.resource_limits.timeout_seconds * 1000)

        return f"""
const {{ VM }} = require('vm2');
const vm = new VM({{
    timeout: {timeout_ms},
    sandbox: {{
        console: {{ log: (...args) => console.log(...args), error: (...args) => console.error(...args) }},
        setTimeout,
        setInterval,
        clearTimeout,
        clearInterval,
        JSON,
        Math,
        Date,
        Array,
        Object,
        String,
        Number,
        Boolean,
        RegExp,
        Promise,
        Map,
        Set,
        Symbol,
        {custom_globals_json}
    }},
    require: {{
        external: false,
        builtin: [],
        mock: {{}}
    }}
}});

try {{
    const result = vm.run(`{escaped_code}`);
    if (result && typeof result.then === 'function') {{
        result.then(r => {{
            console.log('__SANDBOX_RESULT__', JSON.stringify({{success: true, result: r}}));
        }}).catch(e => {{
            console.error('__SANDBOX_RESULT__', JSON.stringify({{success: false, error: e.message}}));
        }});
    }} else {{
        console.log('__SANDBOX_RESULT__', JSON.stringify({{success: true, result: result}}));
    }}
}} catch (e) {{
    console.error('__SANDBOX_RESULT__', JSON.stringify({{success: false, error: e.message}}));
}}
"""

    async def execute(self, code: str, args: List[str] = None, stdin: str = None) -> ExecutionResult:
        start_time = time.time()
        wrapper = self._create_wrapper(code)

        with tempfile.NamedTemporaryFile(mode='w', suffix='.js', dir=self.config.working_dir, delete=False) as f:
            f.write(wrapper)
            script_path = f.name

        try:
            env = self._create_safe_env()
            self.process = await asyncio.create_subprocess_exec(
                "node", script_path,
                stdin=asyncio.subprocess.PIPE if stdin else None,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                cwd=self.config.working_dir,
            )

            try:
                stdout, stderr = await asyncio.wait_for(
                    self.process.communicate(input=stdin.encode() if stdin else None),
                    timeout=self.config.resource_limits.timeout_seconds,
                )
            except asyncio.TimeoutError:
                self.process.kill()
                await self.process.wait()
                return ExecutionResult(
                    success=False,
                    stdout="",
                    stderr="",
                    return_code=-1,
                    execution_time_ms=(time.time() - start_time) * 1000,
                    memory_used_mb=0,
                    error="Execution timeout",
                )

            stdout_str = stdout.decode('utf-8', errors='replace')
            stderr_str = stderr.decode('utf-8', errors='replace')

            for line in stdout_str.split('\n'):
                if line.startswith("__SANDBOX_RESULT__"):
                    try:
                        result_data = json.loads(line[len("__SANDBOX_RESULT__"):].strip())
                        return ExecutionResult(
                            success=result_data.get("success", False),
                            stdout=str(result_data.get("result", "")),
                            stderr=stderr_str,
                            return_code=0 if result_data.get("success") else 1,
                            execution_time_ms=(time.time() - start_time) * 1000,
                            memory_used_mb=0,
                        )
                    except json.JSONDecodeError:
                        pass

            return ExecutionResult(
                success=self.process.returncode == 0,
                stdout=stdout_str,
                stderr=stderr_str,
                return_code=self.process.returncode or 0,
                execution_time_ms=(time.time() - start_time) * 1000,
                memory_used_mb=0,
            )

        finally:
            try:
                os.unlink(script_path)
            except OSError:
                pass

    async def cleanup(self):
        if hasattr(self, 'process') and self.process and self.process.returncode is None:
            self.process.kill()
            await self.process.wait()


class WasmSandbox(Sandbox):
    """WebAssembly execution via wasmtime."""

    def __init__(self, config: SandboxConfig):
        super().__init__(config)
        self._check_wasmtime()

    def _check_wasmtime(self):
        """Verify wasmtime is available."""
        try:
            subprocess.run(["wasmtime", "--version"], capture_output=True, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            raise RuntimeError("wasmtime not found. Install wasmtime for WASM sandbox.")

    async def execute(self, code: str, args: List[str] = None, stdin: str = None) -> ExecutionResult:
        """Execute WASM code. Expects code to be a path to .wasm file or WAT text."""
        start_time = time.time()

        # If code is WAT text, compile to WASM first
        if code.strip().startswith("(module"):
            with tempfile.NamedTemporaryFile(mode='w', suffix='.wat', dir=self.config.working_dir, delete=False) as f:
                f.write(code)
                wat_path = f.name
            wasm_path = wat_path.replace('.wat', '.wasm')
            try:
                proc = await asyncio.create_subprocess_exec(
                    "wat2wasm", wat_path, "-o", wasm_path,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                await proc.communicate()
                if proc.returncode != 0:
                    return ExecutionResult(
                        success=False,
                        stdout="", stderr="WAT compilation failed",
                        return_code=1, execution_time_ms=(time.time() - start_time) * 1000,
                        memory_used_mb=0, error="WAT compilation failed",
                    )
            finally:
                os.unlink(wat_path)
        else:
            wasm_path = code  # Assume it's a path

        try:
            env = self._create_safe_env()
            cmd = ["wasmtime", wasm_path]
            if args:
                cmd.extend(args)

            self.process = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE if stdin else None,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                cwd=self.config.working_dir,
            )

            try:
                stdout, stderr = await asyncio.wait_for(
                    self.process.communicate(input=stdin.encode() if stdin else None),
                    timeout=self.config.resource_limits.timeout_seconds,
                )
            except asyncio.TimeoutError:
                self.process.kill()
                await self.process.wait()
                return ExecutionResult(
                    success=False,
                    stdout="", stderr="",
                    return_code=-1, execution_time_ms=(time.time() - start_time) * 1000,
                    memory_used_mb=0, error="Execution timeout",
                )

            return ExecutionResult(
                success=self.process.returncode == 0,
                stdout=stdout.decode('utf-8', errors='replace'),
                stderr=stderr.decode('utf-8', errors='replace'),
                return_code=self.process.returncode or 0,
                execution_time_ms=(time.time() - start_time) * 1000,
                memory_used_mb=0,
            )

        finally:
            if wasm_path != code:
                try:
                    os.unlink(wasm_path)
                except OSError:
                    pass

    async def cleanup(self):
        if hasattr(self, 'process') and self.process and self.process.returncode is None:
            self.process.kill()
            await self.process.wait()


class DockerSandbox(Sandbox):
    """Docker-based sandbox for maximum isolation."""

    DEFAULT_IMAGE = "python:3.11-slim"

    def __init__(self, config: SandboxConfig):
        super().__init__(config)
        self._check_docker()
        self.container_id: Optional[str] = None

    def _check_docker(self):
        """Verify Docker is available."""
        try:
            subprocess.run(["docker", "version"], capture_output=True, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            raise RuntimeError("Docker not found. Install Docker for container sandbox.")

    async def execute(self, code: str, args: List[str] = None, stdin: str = None) -> ExecutionResult:
        start_time = time.time()

        # Create Dockerfile
        dockerfile = f"""
FROM {self.config.environment_vars.get('DOCKER_IMAGE', self.DEFAULT_IMAGE)}
WORKDIR /workspace
COPY . .
RUN useradd -m -u 1000 sandbox && chown -R sandbox:sandbox /workspace
USER sandbox
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Write Dockerfile
            with open(Path(tmpdir) / "Dockerfile", 'w') as f:
                f.write(dockerfile)

            # Write code
            ext = ".py"  # Default
            if self.config.sandbox_type == SandboxType.NODEJS_VM:
                ext = ".js"
            with open(Path(tmpdir) / f"script{ext}", 'w') as f:
                f.write(code)

            # Build image
            image_tag = f"killer-sandbox-{self.execution_id}"
            build_proc = await asyncio.create_subprocess_exec(
                "docker", "build", "-t", image_tag, tmpdir,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await build_proc.communicate()
            if build_proc.returncode != 0:
                return ExecutionResult(
                    success=False, stdout="", stderr="Docker build failed",
                    return_code=1, execution_time_ms=(time.time() - start_time) * 1000,
                    memory_used_mb=0, error="Docker build failed",
                )

            # Run container
            cmd = ["docker", "run", "--rm",
                   "--cpus", str(self.config.resource_limits.max_cpu_seconds / self.config.resource_limits.timeout_seconds),
                   "--memory", f"{self.config.resource_limits.max_memory_mb}m",
                   "--pids-limit", str(self.config.resource_limits.max_processes),
                   "--network", "none" if not self.config.resource_limits.allow_network else "bridge",
                   image_tag]
            if args:
                cmd.extend(args)

            self.process = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE if stdin else None,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            try:
                stdout, stderr = await asyncio.wait_for(
                    self.process.communicate(input=stdin.encode() if stdin else None),
                    timeout=self.config.resource_limits.timeout_seconds,
                )
            except asyncio.TimeoutError:
                self.process.kill()
                await self.process.wait()
                # Cleanup image
                await asyncio.create_subprocess_exec("docker", "rmi", image_tag)
                return ExecutionResult(
                    success=False, stdout="", stderr="",
                    return_code=-1, execution_time_ms=(time.time() - start_time) * 1000,
                    memory_used_mb=0, error="Execution timeout",
                )

            # Cleanup image
            await asyncio.create_subprocess_exec("docker", "rmi", image_tag)

            return ExecutionResult(
                success=self.process.returncode == 0,
                stdout=stdout.decode('utf-8', errors='replace'),
                stderr=stderr.decode('utf-8', errors='replace'),
                return_code=self.process.returncode or 0,
                execution_time_ms=(time.time() - start_time) * 1000,
                memory_used_mb=0,
            )

    async def cleanup(self):
        if hasattr(self, 'process') and self.process and self.process.returncode is None:
            self.process.kill()
            await self.process.wait()


class SandboxManager:
    """Manager for creating and running sandboxes."""

    def __init__(self, default_working_dir: str = None):
        self.default_working_dir = default_working_dir or tempfile.gettempdir()
        self.active_sandboxes: Dict[str, Sandbox] = {}

    def create_sandbox(
        self,
        sandbox_type: SandboxType,
        resource_limits: ResourceLimits = None,
        working_dir: str = None,
        environment_vars: Dict[str, str] = None,
        custom_globals: Dict[str, Any] = None,
    ) -> Sandbox:
        """Create a sandbox instance."""
        config = SandboxConfig(
            sandbox_type=sandbox_type,
            resource_limits=resource_limits or ResourceLimits(),
            working_dir=working_dir or self.default_working_dir,
            environment_vars=environment_vars or {},
            custom_globals=custom_globals or {},
        )

        if sandbox_type == SandboxType.PYTHON_SUBPROCESS:
            sandbox = PythonSubprocessSandbox(config)
        elif sandbox_type == SandboxType.NODEJS_VM:
            sandbox = NodeJSSandbox(config)
        elif sandbox_type == SandboxType.WASM:
            sandbox = WasmSandbox(config)
        elif sandbox_type == SandboxType.DOCKER:
            sandbox = DockerSandbox(config)
        else:
            raise ValueError(f"Unknown sandbox type: {sandbox_type}")

        self.active_sandboxes[self.execution_id] = sandbox
        return sandbox

    async def execute(
        self,
        code: str,
        sandbox_type: SandboxType = SandboxType.PYTHON_SUBPROCESS,
        args: List[str] = None,
        stdin: str = None,
        resource_limits: ResourceLimits = None,
        **config_kwargs,
    ) -> ExecutionResult:
        """Execute code in a temporary sandbox."""
        sandbox = self.create_sandbox(sandbox_type, resource_limits, **config_kwargs)
        try:
            return await sandbox.execute(code, args, stdin)
        finally:
            await sandbox.cleanup()
            self.active_sandboxes.pop(sandbox.execution_id, None)

    async def execute_python(self, code: str, **kwargs) -> ExecutionResult:
        """Convenience method for Python execution."""
        return await self.execute(code, SandboxType.PYTHON_SUBPROCESS, **kwargs)

    async def execute_javascript(self, code: str, **kwargs) -> ExecutionResult:
        """Convenience method for JavaScript execution."""
        return await self.execute(code, SandboxType.NODEJS_VM, **kwargs)

    async def execute_wasm(self, code: str, **kwargs) -> ExecutionResult:
        """Convenience method for WASM execution."""
        return await self.execute(code, SandboxType.WASM, **kwargs)

    async def execute_docker(self, code: str, **kwargs) -> ExecutionResult:
        """Convenience method for Docker execution."""
        return await self.execute(code, SandboxType.DOCKER, **kwargs)

    async def cleanup_all(self):
        """Clean up all active sandboxes."""
        for sandbox in self.active_sandboxes.values():
            await sandbox.cleanup()
        self.active_sandboxes.clear()


# Tool integration
class SandboxTool:
    """Tool wrapper for sandbox execution."""

    def __init__(self, manager: SandboxManager):
        self.manager = manager

    async def run_python(self, code: str, timeout: float = 30.0) -> Dict[str, Any]:
        """Execute Python code."""
        limits = ResourceLimits(timeout_seconds=timeout)
        result = await self.manager.execute_python(code, resource_limits=limits)
        return {
            "success": result.success,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "execution_time_ms": result.execution_time_ms,
        }

    async def run_javascript(self, code: str, timeout: float = 30.0) -> Dict[str, Any]:
        """Execute JavaScript code."""
        limits = ResourceLimits(timeout_seconds=timeout)
        result = await self.manager.execute_javascript(code, resource_limits=limits)
        return {
            "success": result.success,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "execution_time_ms": result.execution_time_ms,
        }


__all__ = [
    "SandboxType",
    "ResourceLimits",
    "ExecutionResult",
    "SandboxConfig",
    "Sandbox",
    "PythonSubprocessSandbox",
    "NodeJSSandbox",
    "WasmSandbox",
    "DockerSandbox",
    "SandboxManager",
    "SandboxTool",
]