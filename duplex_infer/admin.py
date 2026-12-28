"""What programs that train a model need of the server that generates for them: new weights without a restart,
memory in between, and answers cut short. Paths and fields are SGLang's, /sleep and /wake_up vLLM's.

All of it takes the key given as --admin-key; without one there is none of it, for it lets anyone who may
send requests replace the model.
"""
from __future__ import annotations

import hmac

from aiohttp import web


PATHS = ("/update_weights_from_disk", "/init_weights_update_group", "/destroy_weights_update_group", "/update_weights_from_distributed",
         "/release_memory_occupation", "/resume_memory_occupation", "/sleep", "/wake_up", "/flush_cache", "/pause_generation", "/continue_generation",
         "/abort_request", "/model_info", "/get_model_info", "/is_sleeping", "/load_lora_adapter", "/unload_lora_adapter",
         "/v1/load_lora_adapter", "/v1/unload_lora_adapter")


class Admin:
    def __init__(self, server, key: str):
        self.server, self.engine, self.key = server, server.engine, key
        self.paths = {
            "/update_weights_from_disk": self._from_disk, "/init_weights_update_group": self._join,
            "/destroy_weights_update_group": lambda b: self._do("leave_group", name=b.get("group_name", "weight_update_group")),
            "/update_weights_from_distributed": self._from_group,
            "/release_memory_occupation": lambda b: self._do("release", tags=b.get("tags"), keep=not b.get("discard_weights")),
            "/resume_memory_occupation": lambda b: self._do("restore", tags=b.get("tags")),
            "/sleep": self._sleep, "/wake_up": lambda b: self._do("restore", tags=b.get("tags")),
            "/flush_cache": lambda b: self._do("flush_cache"),
            "/pause_generation": lambda b: self._do("pause", mode=b.get("mode", "abort")),
            "/continue_generation": lambda b: self._do("proceed"),
            "/abort_request": lambda b: self._do("abort", prefix=b.get("rid") or "", everything=bool(b.get("abort_all"))),
            "/model_info": self._info, "/get_model_info": self._info, "/is_sleeping": self._info,
            "/load_lora_adapter": self._load, "/v1/load_lora_adapter": self._load, "/unload_lora_adapter": self._unload, "/v1/unload_lora_adapter": self._unload,
        }

    def routes(self) -> list:
        return [web.route("*", path, self.handle) for path in self.paths]

    def allows(self, given: str) -> bool:
        return hmac.compare_digest(given.encode("utf-8", "surrogateescape"), self.key.encode())

    async def _do(self, what: str, **options) -> dict:
        reply = await self.engine.control(what, **options)
        if reply["success"] and options.get("version"):
            self.server.version = options["version"]
        return reply

    async def _info(self, _) -> dict:
        return {"model_path": self.server.model_dir, **await self._do("about")}

    async def _sleep(self, b) -> dict:
        level = int(b.get("level", 1))
        if level not in (1, 2):
            raise ValueError("level has to be 1, to keep the weights in host memory, or 2, to give them up")
        return await self._do("release", keep=level == 1)

    async def _from_disk(self, b) -> dict:
        return await self._do("update_from_disk", path=b["model_path"], version=b.get("weight_version"),
                              abort=bool(b.get("abort_all_requests")), keep_pause=bool(b.get("keep_pause")))

    async def _load(self, b) -> dict:
        name, path, loras = b["lora_name"], b["lora_path"], self.server.lora
        if not name or not isinstance(name, str) or not isinstance(path, str) or name == self.server.model_name:
            raise ValueError("lora_name and lora_path have to be text, and the name another than the model's")
        reply = await self._do("load_adapter", name=name, path=path)
        if reply["success"]:
            loras[name] = path
        return {**reply, "loaded_adapters": loras}

    async def _unload(self, b) -> dict:
        name, loras = b["lora_name"], self.server.lora
        path = loras.pop(name, None)  # so that nobody starts to use it meanwhile
        reply = await self._do("unload_adapter", name=name)
        if path and not reply["success"]:
            loras[name] = path
        return {**reply, "loaded_adapters": loras}

    async def _join(self, b) -> dict:
        return await self._do("join_group", name=b.get("group_name", "weight_update_group"), address=b["master_address"], port=int(b["master_port"]),
                              first=int(b["rank_offset"]), world=int(b["world_size"]), backend=b.get("backend", "nccl"))

    async def _from_group(self, b) -> dict:
        return await self._do("update_from_group", group=b.get("group_name", "weight_update_group"), names=b["names"], dtypes=b["dtypes"],
                              shapes=b["shapes"], version=b.get("weight_version"), abort=bool(b.get("abort_all_requests")))

    async def handle(self, request):
        try:
            body = await request.json() if request.can_read_body else dict(request.query)
            if not isinstance(body, dict):
                raise ValueError("expected an object")
            reply = await self.paths[request.path](body)
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            reply = {"success": False, "message": f"bad request: {e!r}"}
        return web.json_response(reply, status=200 if reply["success"] else 400)
