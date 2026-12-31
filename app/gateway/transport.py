"""核心治理 transport:在默认 transport 之上叠加整轮 deadline、full jitter 重试、
Retry-After、打点。

重试只在本层发生:上层 openai/langchain 必须以 max_retries=0 注入,否则会多层相乘
(openai 默认 2 次 × 本层 N 次)。
"""
import json
import logging
import random
import time
from urllib.parse import urlsplit

import anyio
import httpx

from app.gateway.cache import (
    CACHE_MARK_HEADER,
    decode_entry,
    encode_entry,
    get_store,
    resolve_cache,
)
from app.gateway.circuit import CircuitOpenError, CircuitPermit, circuits
from app.gateway.config import GatewayConfig, profile_for
from app.gateway.metrics import metrics

logger = logging.getLogger(__name__)


class _DeadlineStream(httpx.AsyncByteStream):
    """Keep the total request deadline active until the response body is consumed."""

    def __init__(self, stream: httpx.AsyncByteStream, deadline: float, request: httpx.Request,
                 on_complete):
        self._stream = stream
        self._deadline = deadline
        self._request = request
        self._on_complete = on_complete
        self._finished = False

    async def __aiter__(self):
        try:
            iterator = self._stream.__aiter__()
            while True:
                remaining = self._deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        "gateway total deadline exhausted while reading response")
                try:
                    # Exit the cancel scope before yielding. HTTPX may close a streaming
                    # iterator from another task, which AnyIO cancel scopes forbid.
                    with anyio.fail_after(remaining):
                        chunk = await anext(iterator)
                except StopAsyncIteration:
                    self._finish(True)
                    break
                yield chunk
        except TimeoutError as exc:
            self._finish(False)
            raise httpx.ReadTimeout(str(exc), request=self._request) from exc
        except BaseException:
            self._finish(False)
            raise

    async def aclose(self) -> None:
        try:
            await self._stream.aclose()
        finally:
            self._finish(None)

    def _finish(self, outcome: bool | None) -> None:
        if not self._finished:
            self._finished = True
            self._on_complete(outcome)


def _is_streaming(request: httpx.Request) -> bool:
    """从 chat completions 的 JSON body 判断是否流式;解析失败按非流式处理。"""
    try:
        return bool(json.loads(request.content).get("stream"))
    except (ValueError, TypeError):
        return False


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """解析 Retry-After 的秒数形式;HTTP-date 形式本版不展开,回落指数退避。"""
    raw = response.headers.get("retry-after")
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None


class GovernanceTransport(httpx.AsyncBaseTransport):
    def __init__(self, wrapped: httpx.AsyncBaseTransport, purpose: str,
                 cfg: GatewayConfig | None = None):
        self._wrapped = wrapped
        self._purpose = purpose
        self._cfg = cfg or profile_for(purpose)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        cfg = self._cfg
        streaming = _is_streaming(request)
        started = time.monotonic()
        deadline = started + cfg.total_timeout
        retries = 0
        last_exc: Exception | None = None
        origin = _origin(request)

        # 阶段二:发请求前查缓存,再剥离标记头(必须先算后剥,否则 chat 判定拿不到标记)
        cache_key, cache_ttl = None, 0
        store = get_store()
        if store is not None:
            try:
                cache_key, cache_ttl = resolve_cache(self._purpose, request)
                if cache_key is not None:
                    cached = await store.get(cache_key)
                    if cached is not None:
                        return decode_entry(cached)   # 命中:零上游请求直接返回
            except Exception:
                logger.warning("缓存查询失败,跳过缓存", exc_info=True)
                cache_key = None
            request.headers.pop(CACHE_MARK_HEADER, None)   # 无论是否缓存都剥离,不转发上游

        breaker = None
        try:
            breaker = circuits.get(self._purpose, origin)
            permit = breaker.acquire()
        except CircuitOpenError:
            metrics.increment(f"{self._purpose}.circuit_rejected")
            raise
        except Exception:
            logger.exception("断路器检查失败,按 fail-open 放行 purpose=%s origin=%s",
                             self._purpose, origin)
            permit = None

        try:
            for attempt in range(cfg.max_retries + 1):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    request.extensions["timeout"] = {
                        "connect": min(cfg.connect_timeout, remaining),
                        "read": min(cfg.read_timeout, remaining),
                        "write": min(cfg.read_timeout, remaining),
                        "pool": min(cfg.connect_timeout, remaining),
                    }
                    # 单次受剩余 deadline 约束:整轮(含全部重试)不会超过 total_timeout
                    with anyio.fail_after(remaining):
                        response = await self._wrapped.handle_async_request(request)
                except httpx.HTTPError as e:
                    last_exc = e
                except TimeoutError as e:
                    # anyio.fail_after 抛内置 TimeoutError,统一成 httpx 类型便于上层识别
                    last_exc = httpx.TimeoutException(str(e), request=request)

                if last_exc is not None:
                    logger.warning("gateway 上游传输故障 purpose=%s attempt=%s err=%s",
                                   self._purpose, attempt, type(last_exc).__name__)
                    if attempt >= cfg.max_retries:
                        break
                    if not await self._backoff(cfg, attempt, deadline, None):
                        break
                    retries += 1
                    last_exc = None
                    continue

                if response.status_code not in cfg.retryable_status:
                    code = response.status_code

                    def complete(outcome: bool | None) -> None:
                        if outcome is None:
                            _settle_permit(permit, None)
                            return
                        ok = outcome and code < 400
                        self._record(started, ok, code,
                                     None if ok else "response_body_error", retries)
                        _settle_permit(permit, True if ok else False if code >= 500 else None)

                    if response.is_stream_consumed:
                        complete(True)
                    else:
                        response.stream = _DeadlineStream(
                            response.stream, deadline, request, complete)
                    if cache_key is not None and response.status_code == 200:
                        try:
                            body = await response.aread()   # 读完后流被缓冲,仍可正常返回
                            await store.set(cache_key,
                                           encode_entry(response, body), cache_ttl)
                        except Exception:
                            logger.warning("缓存回填失败,不影响返回", exc_info=True)
                    return response                 # 4xx 不视作上游健康失败

                # 可重试状态码(429/5xx)
                if streaming:
                    # 流式响应头已返回,不重试;错误响应由 SDK 向 runtime 传播
                    self._record(started, False, response.status_code, None, retries)
                    _settle_permit(permit, False)
                    if breaker is not None and breaker.state == breaker.OPEN:
                        await response.aclose()
                        raise CircuitOpenError(self._purpose, origin,
                                               breaker.config.reset_timeout)
                    response.stream = _DeadlineStream(
                        response.stream, deadline, request, lambda _outcome: None)
                    return response

                if attempt >= cfg.max_retries:
                    self._record(started, False, response.status_code, None, retries)
                    _settle_permit(permit, False)
                    if breaker is not None and breaker.state == breaker.OPEN:
                        await response.aclose()
                        raise CircuitOpenError(self._purpose, origin,
                                               breaker.config.reset_timeout)
                    response.stream = _DeadlineStream(
                        response.stream, deadline, request, lambda _outcome: None)
                    return response

                try:
                    should_retry = await self._backoff(cfg, attempt, deadline, response)
                except BaseException:
                    await response.aclose()
                    raise
                if not should_retry:
                    # 预算不够继续等待,保留最后一条错误响应供上层读取
                    self._record(started, False, response.status_code, None, retries)
                    _settle_permit(permit, False)
                    if breaker is not None and breaker.state == breaker.OPEN:
                        await response.aclose()
                        raise CircuitOpenError(self._purpose, origin,
                                               breaker.config.reset_timeout)
                    response.stream = _DeadlineStream(
                        response.stream, deadline, request, lambda _outcome: None)
                    return response
                await response.aclose()              # 关闭失败响应,避免连接泄漏
                retries += 1

            ms = int((time.monotonic() - started) * 1000)
            if last_exc is None:
                last_exc = httpx.TimeoutException("治理层整轮 deadline 耗尽", request=request)
            metrics.record(self._purpose, False, ms, None,
                           type(last_exc).__name__, retries)
            _settle_permit(permit, False)
            if breaker is not None and breaker.state == breaker.OPEN:
                raise CircuitOpenError(self._purpose, origin,
                                       breaker.config.reset_timeout) from last_exc
            raise last_exc
        except BaseException:
            _settle_permit(permit, None)
            raise

    async def _backoff(self, cfg: GatewayConfig, attempt: int,
                       deadline: float, response: httpx.Response | None) -> bool:
        """计算退避。Retry-After 优先,否则 full jitter;False 表示剩余时间不够。"""
        ra = _retry_after_seconds(response) if response is not None else None
        if cfg.respect_retry_after and ra is not None:
            delay = min(ra, cfg.backoff_max)
        else:
            upper = min(cfg.backoff_max, cfg.backoff_base * (2 ** attempt))
            delay = random.uniform(0, upper)         # full jitter:打散同步重试,防风暴
        if delay >= deadline - time.monotonic():
            return False
        await anyio.sleep(delay)
        return True

    def _record(self, started: float, ok: bool, code: int,
                err: str | None, retries: int) -> None:
        ms = int((time.monotonic() - started) * 1000)
        metrics.record(self._purpose, ok, ms, code, err, retries)


def _origin(request: httpx.Request) -> str:
    parts = urlsplit(str(request.url))
    return f"{parts.scheme.lower()}://{(parts.hostname or '').lower()}:{parts.port or _default_port(parts.scheme)}"


def _default_port(scheme: str) -> int:
    return 443 if scheme.lower() == "https" else 80


def _settle_permit(permit: CircuitPermit | None,
                   outcome: bool | None) -> None:
    if permit is None:
        return
    try:
        if outcome is True:
            permit.success()
        elif outcome is False:
            permit.failure()
        else:
            permit.release()
    except Exception:
        logger.exception("断路器结算失败,不影响请求结果")
