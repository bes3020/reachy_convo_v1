"""Tools for controlling video streaming to Gemini."""

import logging
from typing import Any, Dict

from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class StartVideoStream(Tool):
    """Start streaming video to the AI for continuous visual awareness."""

    name = "start_video_stream"
    description = (
        "Start streaming video from the camera to give the AI continuous visual awareness. "
        "Use this when you want to see and describe what's happening in real-time, "
        "or when asked to watch, observe, or look at something continuously."
    )
    parameters_schema = {
        "type": "object",
        "properties": {},
        "required": [],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Start video streaming."""
        logger.info("Tool call: start_video_stream")

        from reachy_mini_conversation_app.config import config
        from reachy_mini_conversation_app.tools.video_stream import _current_handler

        # Check if video streaming feature is enabled in config
        if not config.GEMINI_VIDEO_ENABLED:
            return {"error": "Video streaming is not enabled. Set GEMINI_VIDEO_ENABLED=true to enable."}

        if _current_handler is None:
            return {"error": "Video streaming not available - handler not initialized"}

        if deps.camera_worker is None:
            return {"error": "Camera not available"}

        if _current_handler._video_streaming_enabled and _current_handler._video_task is not None:
            return {"status": "already_streaming", "message": "Video streaming is already active"}

        try:
            import asyncio
            _current_handler._video_streaming_enabled = True
            _current_handler._video_task = asyncio.create_task(
                _current_handler._video_streaming_loop(),
                name="gemini-video-stream"
            )
            logger.info("Video streaming started via tool")
            return {"status": "started", "message": "Video streaming started. I can now see what's happening."}
        except Exception as e:
            logger.error("Failed to start video streaming: %s", e)
            return {"error": f"Failed to start video streaming: {e}"}


class StopVideoStream(Tool):
    """Stop streaming video to the AI."""

    name = "stop_video_stream"
    description = (
        "Stop streaming video from the camera. Use this when you no longer need "
        "continuous visual awareness, or to save resources."
    )
    parameters_schema = {
        "type": "object",
        "properties": {},
        "required": [],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Stop video streaming."""
        logger.info("Tool call: stop_video_stream")

        from reachy_mini_conversation_app.tools.video_stream import _current_handler

        if _current_handler is None:
            return {"error": "Video streaming not available - handler not initialized"}

        if not _current_handler._video_streaming_enabled or _current_handler._video_task is None:
            return {"status": "not_streaming", "message": "Video streaming is not active"}

        try:
            import asyncio
            _current_handler._video_streaming_enabled = False
            if _current_handler._video_task and not _current_handler._video_task.done():
                _current_handler._video_task.cancel()
                try:
                    await _current_handler._video_task
                except asyncio.CancelledError:
                    pass
            _current_handler._video_task = None
            logger.info("Video streaming stopped via tool")
            return {"status": "stopped", "message": "Video streaming stopped. I can no longer see continuously."}
        except Exception as e:
            logger.error("Failed to stop video streaming: %s", e)
            return {"error": f"Failed to stop video streaming: {e}"}


# Module-level reference to the current handler (set by GeminiRealtimeHandler)
_current_handler: Any = None


def set_video_handler(handler: Any) -> None:
    """Set the current handler for video streaming tools."""
    global _current_handler
    _current_handler = handler
    logger.debug("Video stream handler set")
