"""FastAPI 核对接口：分块 CTC vs 整段 CTCLoss(sum) 参考。

启动（本地自测）：
    /tmp/ctc-venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
或 Docker Compose：
    docker compose up --build
"""

from __future__ import annotations

import logging
import os
import tempfile
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Request

from .ctc_chunk import RequestShapeError, run_verification
from .trace_analyzer import TraceAnalyzer, TraceFormatError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("ctc_chunk.api")

# 流式分析临时段/下沉库的根目录（报告中回传临时文件峰值字节）。
TRACE_TMP_ROOT = os.environ.get("CTC_TRACE_TMPDIR") or os.path.join(
    tempfile.gettempdir(), "ctc-trace-analyze")


@asynccontextmanager
async def lifespan(app: FastAPI):
    threads = os.environ.get("CTC_TORCH_THREADS")
    if threads:
        try:
            import torch

            torch.set_num_threads(max(1, int(threads)))
            logger.info("torch threads set to %s", threads)
        except Exception as exc:  # noqa: BLE001
            logger.warning("failed to set torch threads: %s", exc)
    yield


app = FastAPI(
    title="CTC 分块训练核对接口",
    description=(
        "接收按时间排列的特征块、各块有效帧数与整段非空目标标签（0 为空白），"
        "用同一组线性声学头初值，比较『跨块延续的分块 CTC』与"
        "『去除补齐帧后一次 CTCLoss(reduction=sum) 的前向/反传』的损失和梯度。"
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", tags=["meta"])
def health() -> dict[str, Any]:
    import torch

    return {
        "status": "ok",
        "service": "ctc-chunk-verify",
        "version": app.version,
        "torch": torch.__version__,
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
    }


@app.get("/", tags=["meta"])
def root() -> dict[str, Any]:
    return {
        "service": "ctc-chunk-verify",
        "usage": "POST /verify with the JSON request body (see examples/).",
        "docs": "/docs",
        "health": "/health",
        "endpoints": [
            "/verify", "/api/ctc/verify", "/ctc/verify", "/api/verify",
            "/memory/analyze", "/api/memory/analyze", "/health",
        ],
        "tolerance_default": 1e-6,
    }


@app.post("/verify", tags=["ctc"])
@app.post("/api/ctc/verify", tags=["ctc"])
@app.post("/ctc/verify", tags=["ctc"])
@app.post("/api/verify", tags=["ctc"])
def verify(raw: dict[str, Any] = Body(..., description="分块 CTC 核对请求，见 examples/")) -> dict[str, Any]:
    """执行分块路与参考路的逐项数值核对。

    合法对齐时返回两路损失、W/b 梯度全量数组与逐项误差统计；
    无合法对齐时 ``legal_alignment=false``、``reason`` 说明原因、梯度留空。
    """
    try:
        result = run_verification(raw)
    except RequestShapeError as exc:
        logger.warning("bad request: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - 接口需要把内部错误结构化返回
        logger.exception("verification failed")
        raise HTTPException(status_code=500, detail=f"verification internal error: {exc}") from exc

    if not result.get("legal_alignment", False):
        logger.info("illegal alignment: %s", result.get("reason"))
    else:
        cmp_ = result["comparison"]
        logger.info(
            "verify ok: loss_diff=%.3e dW=%.3e db=%.3e passed=%s peak_bytes=%s recomputed_frames=%s",
            cmp_["max_abs_loss_error"],
            cmp_["max_abs_weight_grad_error"],
            cmp_["max_abs_bias_grad_error"],
            cmp_["passed"],
            result["alignment"]["alignment_state_peak_bytes"],
            result["alignment"]["recomputed_alignment_frames"],
        )
    return result


@app.post("/memory/analyze", tags=["memory"])
@app.post("/api/memory/analyze", tags=["memory"])
async def analyze_memory_trace(request: Request) -> dict[str, Any]:
    """流式接收 Chrome Trace（UTF-8 JSON），报告分块 CPU 分配的跨块存活。

    请求体按任意字节边界流式读入并增量解析：按 ``[memory]`` 事件的
    ``args.Addr`` 与带符号 ``args.Bytes`` 匹配 CPU 分配（正）与释放（负），
    结合 ``ctc_chunk_<i>_(recompute|backward)`` 标记区间，按块号报告本块分配
    中到下一块开始仍存活的笔数与字节数（恰在该时刻释放的算已释放）。

    解析内存不随无关事件数增长；相关事件/待匹配分配各有 4096 条上限，
    超出自动外存归并/下沉，报告回传临时文件峰值字节。

    以下情况只返回 HTTP 400 结构化错误：JSON 损坏或截断、无标记、标记交叠、
    同址未释放又分配。
    """
    os.makedirs(TRACE_TMP_ROOT, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix="req-", dir=TRACE_TMP_ROOT)
    analyzer = TraceAnalyzer(tmp_dir=tmp_dir)
    total_bytes = 0
    try:
        async for chunk in request.stream():
            if not chunk:
                continue
            total_bytes += len(chunk)
            try:
                analyzer.feed_bytes(chunk)
            except TraceFormatError as exc:
                logger.warning("trace stream rejected: %s", exc)
                raise HTTPException(status_code=400, detail={
                    "error": "trace_format_error",
                    "message": str(exc),
                    "bytes_received": total_bytes,
                }) from exc
        try:
            report = analyzer.finish()
        except TraceFormatError as exc:
            logger.warning("trace finalize rejected: %s", exc)
            raise HTTPException(status_code=400, detail={
                "error": "trace_format_error",
                "message": str(exc),
                "bytes_received": total_bytes,
            }) from exc
    finally:
        # 分析器自身会清理段文件与下沉库；目录兜底删除
        try:
            os.rmdir(tmp_dir)
        except OSError:
            pass

    report["request"] = {
        "content_type": request.headers.get("content-type"),
        "bytes_received": total_bytes,
        "streaming": True,
    }
    logger.info(
        "memory analyze ok: chunks=%s relevant=%s spill_runs=%s peak_temp=%s",
        report.get("processing_order"),
        report["event_counts"].get("relevant_events_processed"),
        report["bounded_resources"].get("spill_run_files"),
        report["bounded_resources"].get("peak_temp_file_bytes"),
    )
    return report
