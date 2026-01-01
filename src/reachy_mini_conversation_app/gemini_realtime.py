"""Gemini Live API handler for Reachy Mini conversation app."""

import json
import base64
import asyncio
import logging
from typing import Any, Dict, Final, List, Literal, Optional, Tuple
from datetime import datetime

import cv2
import numpy as np
import gradio as gr
from google import genai
from google.genai import types
from fastrtc import AdditionalOutputs, AsyncStreamHandler, wait_for_item, audio_to_int16
from numpy.typing import NDArray
from scipy.signal import resample

from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.prompts import get_session_instructions, get_session_voice
from reachy_mini_conversation_app.tools.core_tools import (
    ToolDependencies,
    get_tool_specs,
    dispatch_tool_call,
)
from reachy_mini_conversation_app.mcp_client import MCPClientManager, MCPServerConfig


logger = logging.getLogger(__name__)

# Gemini Live API audio specs
GEMINI_INPUT_SAMPLE_RATE: Final[Literal[16000]] = 16000
GEMINI_OUTPUT_SAMPLE_RATE: Final[Literal[24000]] = 24000

# Video streaming settings
VIDEO_FRAME_INTERVAL: Final[float] = 1.0  # Send frame every 1 second (Gemini processes at 1 FPS)
VIDEO_MAX_DIMENSION: Final[int] = 1024  # Max width/height for video frames


def convert_openai_tools_to_gemini(openai_specs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert OpenAI-style tool specs to Gemini function declarations format."""
    function_declarations = []
    for spec in openai_specs:
        if spec.get("type") == "function":
            func_decl: Dict[str, Any] = {
                "name": spec["name"],
                "description": spec.get("description", ""),
            }
            # Convert parameters schema
            params = spec.get("parameters", {})
            if params and params.get("properties"):
                func_decl["parameters"] = {
                    "type": "object",
                    "properties": params.get("properties", {}),
                    "required": params.get("required", []),
                }
            function_declarations.append(func_decl)
    return function_declarations


def map_voice_to_gemini(openai_voice: str) -> str:
    """Map OpenAI voice names to Gemini voice names."""
    # Gemini voices: Puck, Charon, Kore, Fenrir, Aoede, Leda, Orus, Zephyr
    voice_mapping = {
        "alloy": "Puck",
        "echo": "Charon",
        "fable": "Kore",
        "onyx": "Fenrir",
        "nova": "Aoede",
        "shimmer": "Leda",
        "cedar": "Orus",
        "sage": "Zephyr",
    }
    return voice_mapping.get(openai_voice.lower(), "Puck")


class GeminiRealtimeHandler(AsyncStreamHandler):
    """A Gemini Live API handler for fastrtc Stream."""

    def __init__(self, deps: ToolDependencies, gradio_mode: bool = False, instance_path: Optional[str] = None):
        """Initialize the handler."""
        super().__init__(
            expected_layout="mono",
            output_sample_rate=GEMINI_OUTPUT_SAMPLE_RATE,
            input_sample_rate=GEMINI_INPUT_SAMPLE_RATE,
        )

        self.deps = deps
        self.output_sample_rate: Literal[24000] = GEMINI_OUTPUT_SAMPLE_RATE
        self.input_sample_rate: Literal[16000] = GEMINI_INPUT_SAMPLE_RATE

        self.session: Any = None
        self.output_queue: "asyncio.Queue[Tuple[int, NDArray[np.int16]] | AdditionalOutputs]" = asyncio.Queue()

        self.last_activity_time = asyncio.get_event_loop().time()
        self.start_time = asyncio.get_event_loop().time()
        self.is_idle_tool_call = False
        self.gradio_mode = gradio_mode
        self.instance_path = instance_path

        self._key_source: Literal["env", "textbox"] = "env"
        self._provided_api_key: str | None = None

        # Internal lifecycle flags
        self._shutdown_requested: bool = False
        self._connected_event: asyncio.Event = asyncio.Event()

        # Track user speech state
        self._user_speaking = False

        # Session resumption handle for reconnection
        self._session_resumption_handle: str | None = None

        # MCP client manager for external tool servers
        self.mcp_manager: Optional[MCPClientManager] = None
        self._mcp_initialized = False

        # Video streaming
        # Video streaming starts disabled - use start_video_stream tool to enable
        # GEMINI_VIDEO_ENABLED config controls whether the feature is available
        self._video_streaming_enabled: bool = False
        self._video_task: Optional[asyncio.Task[None]] = None
        self._last_video_frame_time: float = 0.0

    def copy(self) -> "GeminiRealtimeHandler":
        """Create a copy of the handler."""
        return GeminiRealtimeHandler(self.deps, self.gradio_mode, self.instance_path)

    async def apply_personality(self, profile: str | None) -> str:
        """Apply a new personality (profile) at runtime if possible."""
        try:
            from reachy_mini_conversation_app.config import config as _config
            from reachy_mini_conversation_app.config import set_custom_profile

            set_custom_profile(profile)
            logger.info("Set custom profile to %r", profile)

            # Gemini requires reconnecting to apply new instructions
            if self.session is not None:
                try:
                    await self._restart_session()
                    return "Applied personality and restarted Gemini session."
                except Exception as e:
                    logger.warning("Failed to restart session: %s", e)
                    return "Applied personality. Will take effect on next connection."
            else:
                return "Applied personality. Will take effect on next connection."
        except Exception as e:
            logger.error("Error applying personality '%s': %s", profile, e)
            return f"Failed to apply personality: {e}"

    async def _initialize_mcp(self) -> None:
        """Initialize MCP client connections if configured."""
        if self._mcp_initialized or not config.MCP_ENABLED:
            return

        mcp_configs: List[MCPServerConfig] = []

        # Add D365 F&O server if configured
        if config.MCP_D365_ENABLED and config.MCP_D365_URL:
            d365_config = MCPServerConfig(
                name="d365",
                url=config.MCP_D365_URL,
                azure_tenant_id=config.MCP_D365_TENANT_ID,
                azure_client_id=config.MCP_D365_CLIENT_ID,
                azure_client_secret=config.MCP_D365_CLIENT_SECRET,
                azure_resource=config.MCP_D365_RESOURCE,
            )
            mcp_configs.append(d365_config)
            logger.info("D365 MCP server configured: %s", config.MCP_D365_URL)

        # Add servers from JSON config
        if config.MCP_SERVERS_JSON:
            try:
                servers = json.loads(config.MCP_SERVERS_JSON)
                for srv in servers:
                    srv_config = MCPServerConfig(
                        name=srv["name"],
                        url=srv["url"],
                        bearer_token=srv.get("bearer_token"),
                        azure_tenant_id=srv.get("azure_tenant_id"),
                        azure_client_id=srv.get("azure_client_id"),
                        azure_client_secret=srv.get("azure_client_secret"),
                        azure_resource=srv.get("azure_resource"),
                        headers=srv.get("headers", {}),
                    )
                    mcp_configs.append(srv_config)
                    logger.info("Additional MCP server configured: %s", srv["name"])
            except json.JSONDecodeError as e:
                logger.error("Failed to parse MCP_SERVERS_JSON: %s", e)

        if mcp_configs:
            self.mcp_manager = MCPClientManager(mcp_configs)
            results = await self.mcp_manager.connect_all()
            for name, success in results.items():
                if success:
                    logger.info("Connected to MCP server: %s", name)
                else:
                    logger.warning("Failed to connect to MCP server: %s", name)

        self._mcp_initialized = True

    async def start_up(self) -> None:
        """Start the handler."""
        gemini_api_key = config.GEMINI_API_KEY

        if self.gradio_mode and not gemini_api_key:
            await self.wait_for_args()
            args = list(self.latest_args)
            # Check if API key provided in textbox (index may vary based on UI)
            textbox_api_key = args[3] if len(args) > 3 and len(args[3]) > 0 else None
            if textbox_api_key is not None:
                gemini_api_key = textbox_api_key
                self._key_source = "textbox"
                self._provided_api_key = textbox_api_key
        else:
            if not gemini_api_key or not gemini_api_key.strip():
                logger.warning("GEMINI_API_KEY missing. Proceeding with placeholder (tests/offline).")
                gemini_api_key = "DUMMY"

        self.client = genai.Client(api_key=gemini_api_key)

        # Initialize MCP connections if enabled
        await self._initialize_mcp()

        # Register this handler with video streaming tools
        try:
            from reachy_mini_conversation_app.tools.video_stream import set_video_handler
            set_video_handler(self)
        except ImportError:
            logger.debug("Video stream tools not available")

        # Start the session loop (handles reconnection internally)
        asyncio.create_task(self._run_realtime_session(), name="gemini-session-loop")

        # Wait for initial connection
        try:
            await asyncio.wait_for(self._connected_event.wait(), timeout=10.0)
            logger.info("Gemini initial connection established")
        except asyncio.TimeoutError:
            logger.warning("Gemini initial connection timed out, continuing anyway")

    async def _restart_session(self) -> None:
        """Force-close the current session and start a fresh one."""
        try:
            if self.session is not None:
                try:
                    await self.session.close()
                except Exception:
                    pass
                finally:
                    self.session = None

            if getattr(self, "client", None) is None:
                logger.warning("Cannot restart: Gemini client not initialized yet.")
                return

            try:
                self._connected_event.clear()
            except Exception:
                pass
            asyncio.create_task(self._run_realtime_session(), name="gemini-realtime-restart")
            try:
                await asyncio.wait_for(self._connected_event.wait(), timeout=5.0)
                logger.info("Gemini session restarted and connected.")
            except asyncio.TimeoutError:
                logger.warning("Gemini session restart timed out.")
        except Exception as e:
            logger.warning("_restart_session failed: %s", e)

    async def _run_realtime_session(self) -> None:
        """Establish and manage Gemini Live sessions with auto-reconnect."""
        while not self._shutdown_requested:
            try:
                await self._connect_session()
            except Exception as e:
                if self._shutdown_requested:
                    break
                logger.error("Session connection failed: %s", e)

            # Session ended - reconnect after brief pause
            if not self._shutdown_requested:
                self.session = None
                self._connected_event.clear()
                logger.info("Session closed. Reconnecting in 2 seconds...")
                await asyncio.sleep(2)

    def _encode_video_frame(self, frame: np.ndarray) -> Optional[str]:
        """Encode a video frame as base64 JPEG, resized to max dimensions."""
        try:
            # Resize if needed to max dimension while maintaining aspect ratio
            h, w = frame.shape[:2]
            if max(h, w) > VIDEO_MAX_DIMENSION:
                scale = VIDEO_MAX_DIMENSION / max(h, w)
                new_w = int(w * scale)
                new_h = int(h * scale)
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

            # Convert BGR to RGB if needed (OpenCV uses BGR)
            if len(frame.shape) == 3 and frame.shape[2] == 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Encode as JPEG
            success, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not success:
                return None

            return base64.b64encode(buffer.tobytes()).decode("utf-8")
        except Exception as e:
            logger.warning("Failed to encode video frame: %s", e)
            return None

    async def _video_streaming_loop(self) -> None:
        """Background task to stream video frames to Gemini."""
        logger.info("Video streaming started (interval=%.1fs)", VIDEO_FRAME_INTERVAL)

        while not self._shutdown_requested and self.session:
            try:
                current_time = asyncio.get_event_loop().time()

                # Check if enough time has passed since last frame
                if current_time - self._last_video_frame_time < VIDEO_FRAME_INTERVAL:
                    await asyncio.sleep(0.1)
                    continue

                # Get frame from camera worker
                if self.deps.camera_worker is None:
                    await asyncio.sleep(1.0)
                    continue

                frame = await asyncio.to_thread(self.deps.camera_worker.get_latest_frame)
                if frame is None:
                    await asyncio.sleep(0.5)
                    continue

                # Encode frame
                b64_frame = await asyncio.to_thread(self._encode_video_frame, frame)
                if b64_frame is None:
                    await asyncio.sleep(0.5)
                    continue

                # Send frame to Gemini
                if self.session:
                    try:
                        await self.session.send(
                            input={"mime_type": "image/jpeg", "data": b64_frame}
                        )
                        self._last_video_frame_time = current_time
                        logger.debug("Sent video frame to Gemini")
                    except Exception as e:
                        logger.warning("Failed to send video frame: %s", e)
                        await asyncio.sleep(1.0)

            except asyncio.CancelledError:
                logger.info("Video streaming task cancelled")
                break
            except Exception as e:
                logger.warning("Video streaming error: %s", e)
                await asyncio.sleep(1.0)

        logger.info("Video streaming stopped")

    async def _connect_session(self) -> None:
        """Connect a single Gemini Live session."""
        # Build tool declarations from local tools
        openai_specs = get_tool_specs()
        function_declarations = convert_openai_tools_to_gemini(openai_specs)

        # Add MCP tools if available
        if self.mcp_manager:
            mcp_tool_specs = self.mcp_manager.get_tool_specs_for_gemini()
            function_declarations.extend(mcp_tool_specs)
            logger.info("Added %d MCP tools to session", len(mcp_tool_specs))

        # Get voice mapping
        openai_voice = get_session_voice()
        gemini_voice = map_voice_to_gemini(openai_voice)

        # Build tools list - include function declarations and Google Search
        tools_list: List[types.Tool] = []

        # Add function declarations if any
        if function_declarations:
            tools_list.append(types.Tool(function_declarations=function_declarations))

        # Add Google Search grounding tool
        if config.GEMINI_SEARCH_ENABLED:
            tools_list.append(types.Tool(google_search=types.GoogleSearch()))
            logger.info("Google Search grounding enabled")

        # Build session config with compression and resumption for longer sessions
        session_config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            system_instruction=types.Content(
                parts=[types.Part(text=get_session_instructions())]
            ),
            tools=tools_list if tools_list else None,
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=gemini_voice)
                )
            ),
            # Enable context window compression for longer sessions
            context_window_compression=types.ContextWindowCompressionConfig(
                sliding_window=types.SlidingWindow(),
            ),
            # Enable session resumption - pass handle if we have one from previous session
            session_resumption=types.SessionResumptionConfig(
                handle=self._session_resumption_handle,
            ),
        )

        async with self.client.aio.live.connect(
            model=config.GEMINI_MODEL_NAME,
            config=session_config,
        ) as session:
            self.session = session
            logger.info("Gemini Live session connected with model=%s, voice=%s, video=%s",
                       config.GEMINI_MODEL_NAME, gemini_voice, self._video_streaming_enabled)
            if self._session_resumption_handle:
                logger.info("Resumed session with handle")

            try:
                self._connected_event.set()
            except Exception:
                pass

            # Start video streaming if enabled
            if self._video_streaming_enabled and self.deps.camera_worker is not None:
                self._video_task = asyncio.create_task(
                    self._video_streaming_loop(),
                    name="gemini-video-stream"
                )
                logger.info("Video streaming task started")

            try:
                # Receive messages until session ends
                await self._receive_loop()
            finally:
                # Stop video streaming
                if self._video_task and not self._video_task.done():
                    self._video_task.cancel()
                    try:
                        await self._video_task
                    except asyncio.CancelledError:
                        pass
                    self._video_task = None

    async def _receive_loop(self) -> None:
        """Receive and process events from Gemini Live API."""
        try:
            async for response in self.session.receive():
                await self._handle_response(response)
            # Session ended normally (iterator exhausted)
            logger.info("Gemini session receive loop ended (iterator exhausted)")
        except asyncio.CancelledError:
            logger.info("Gemini receive loop cancelled")
            raise
        except Exception as e:
            if not self._shutdown_requested:
                logger.warning("Gemini session ended with error: %s (type: %s)", e, type(e).__name__)

    async def _handle_response(self, response: Any) -> None:
        """Handle a single response from Gemini."""
        # Handle session resumption updates - save handle for reconnection
        if hasattr(response, 'session_resumption_update') and response.session_resumption_update:
            update = response.session_resumption_update
            if hasattr(update, 'resumable') and update.resumable and hasattr(update, 'new_handle') and update.new_handle:
                self._session_resumption_handle = update.new_handle
                logger.debug("Session resumption handle updated")

        # Handle go_away message - server will disconnect soon
        if hasattr(response, 'go_away') and response.go_away is not None:
            time_left = getattr(response.go_away, 'time_left', None)
            logger.info("Gemini go_away received: server will disconnect soon (time_left=%s)", time_left)

        # Track if we've already processed audio for this response
        audio_processed = False

        # Handle audio data (direct response.data path)
        if response.data and isinstance(response.data, bytes) and len(response.data) > 0:
            audio_bytes = response.data
            audio_processed = True

            if self.deps.head_wobbler is not None:
                b64_audio = base64.b64encode(audio_bytes).decode("utf-8")
                self.deps.head_wobbler.feed(b64_audio)

            self.last_activity_time = asyncio.get_event_loop().time()

            # Convert bytes to int16 numpy array (little-endian 16-bit PCM)
            audio_data = np.frombuffer(audio_bytes, dtype='<i2').reshape(1, -1)
            await self.output_queue.put((self.output_sample_rate, audio_data))

        # Handle text (transcript)
        if response.text:
            logger.debug("Gemini text response: %s", response.text)
            await self.output_queue.put(
                AdditionalOutputs({"role": "assistant", "content": response.text})
            )

        # Handle server content (includes model turn with parts)
        if response.server_content:
            sc = response.server_content

            # Check for turn complete
            if sc.turn_complete:
                logger.debug("Gemini turn complete")

            # Check for interrupted
            if sc.interrupted:
                logger.debug("Gemini response interrupted")
                if hasattr(self, "_clear_queue") and callable(self._clear_queue):
                    self._clear_queue()

            # Handle model turn parts (audio chunks) - only if not already processed
            if not audio_processed and sc.model_turn and sc.model_turn.parts:
                for part in sc.model_turn.parts:
                    if part.inline_data and isinstance(part.inline_data.data, bytes):
                        audio_bytes = part.inline_data.data
                        if len(audio_bytes) == 0:
                            continue
                        if self.deps.head_wobbler is not None:
                            b64_audio = base64.b64encode(audio_bytes).decode("utf-8")
                            self.deps.head_wobbler.feed(b64_audio)
                        self.last_activity_time = asyncio.get_event_loop().time()
                        # Little-endian 16-bit PCM
                        audio_data = np.frombuffer(audio_bytes, dtype='<i2').reshape(1, -1)
                        await self.output_queue.put((self.output_sample_rate, audio_data))

        # Handle tool calls
        if response.tool_call:
            logger.debug("Gemini tool call received")
            function_responses = []
            pending_image_data: Optional[tuple[str, str]] = None  # (b64_im, question)

            for fc in response.tool_call.function_calls:
                tool_name = fc.name
                args_dict = dict(fc.args) if fc.args else {}
                args_json = json.dumps(args_dict)

                logger.debug("Tool '%s' called with args: %s", tool_name, args_json)

                try:
                    # Check if this is an MCP tool
                    if self.mcp_manager and self.mcp_manager.is_mcp_tool(tool_name):
                        logger.info("Calling MCP tool: %s", tool_name)
                        tool_result = await self.mcp_manager.call_tool(tool_name, args_dict)
                    else:
                        # Local tool
                        tool_result = await dispatch_tool_call(tool_name, args_json, self.deps)
                    logger.debug("Tool '%s' result: %s", tool_name, str(tool_result)[:200])
                except Exception as e:
                    logger.error("Tool '%s' failed: %s", tool_name, e)
                    tool_result = {"error": str(e)}

                # Handle camera tool specially - extract image for separate sending
                if tool_name == "camera" and "b64_im" in tool_result:
                    b64_im = tool_result["b64_im"]
                    question = args_dict.get("question", "What do you see?")
                    pending_image_data = (b64_im, question)
                    # Replace the large b64 data with a simple response for the function response
                    tool_result = {"status": "image_captured", "note": "Image will be sent separately for analysis"}
                    logger.info("Camera captured image, will send to Gemini for analysis")

                    # Send image to Gradio UI
                    if self.deps.camera_worker is not None:
                        np_img = self.deps.camera_worker.get_latest_frame()
                        if np_img is not None:
                            rgb_frame = cv2.cvtColor(np_img, cv2.COLOR_BGR2RGB)
                            img = gr.Image(value=rgb_frame)
                            await self.output_queue.put(
                                AdditionalOutputs({"role": "assistant", "content": img})
                            )

                # Build function response
                function_responses.append(
                    types.FunctionResponse(
                        id=fc.id,
                        name=tool_name,
                        response=tool_result,
                    )
                )

                # Emit tool result to UI (don't emit huge b64 strings)
                ui_result = tool_result if "b64_im" not in tool_result else {"status": "image_captured"}
                await self.output_queue.put(
                    AdditionalOutputs({
                        "role": "assistant",
                        "content": json.dumps(ui_result),
                        "metadata": {"title": f"Used tool {tool_name}", "status": "done"},
                    })
                )

            # Send tool responses back to Gemini
            if function_responses:
                await self.session.send_tool_response(function_responses=function_responses)

            # If we have a pending image, send it to Gemini using send_client_content with inline_data
            if pending_image_data:
                b64_im, question = pending_image_data
                try:
                    # Decode base64 to bytes
                    image_bytes = base64.b64decode(b64_im)
                    logger.info("Sending image to Gemini (%d bytes) with question: %s", len(image_bytes), question)

                    # Send image with the question using inline_data
                    await self.session.send_client_content(
                        turns=types.Content(
                            role="user",
                            parts=[
                                types.Part(
                                    inline_data=types.Blob(
                                        mime_type="image/jpeg",
                                        data=image_bytes,
                                    )
                                ),
                                types.Part(text=question),
                            ]
                        ),
                        turn_complete=True,
                    )
                    logger.info("Image sent to Gemini successfully")
                except Exception as e:
                    logger.error("Failed to send image to Gemini: %s", e)
                    # Fall back to text-only follow-up
                    if not self.is_idle_tool_call:
                        await self.session.send_client_content(
                            turns=types.Content(
                                parts=[types.Part(text="I tried to capture an image but failed to send it. Please respond based on what you know.")]
                            )
                        )
            # Request follow-up response if not idle and no image was sent
            elif not self.is_idle_tool_call:
                await self.session.send_client_content(
                    turns=types.Content(
                        parts=[types.Part(text="Use the tool results and respond concisely.")]
                    )
                )

            # Reset idle flag
            if self.is_idle_tool_call:
                self.is_idle_tool_call = False

            # Reset head wobbler after tool call
            if self.deps.head_wobbler is not None:
                self.deps.head_wobbler.reset()

    async def receive(self, frame: Tuple[int, NDArray[np.int16]]) -> None:
        """Receive audio frame from microphone and send to Gemini."""
        if not self.session:
            return  # Session not ready yet, silently drop

        input_sample_rate, audio_frame = frame

        # Debug: log audio input periodically (every 500 frames ~= 10 seconds)
        if not hasattr(self, '_audio_frame_count'):
            self._audio_frame_count = 0
        self._audio_frame_count += 1

        # Reshape if needed
        if audio_frame.ndim == 2:
            if audio_frame.shape[1] > audio_frame.shape[0]:
                audio_frame = audio_frame.T
            if audio_frame.shape[1] > 1:
                audio_frame = audio_frame[:, 0]

        if self._audio_frame_count % 500 == 0:
            max_amp = np.max(np.abs(audio_frame))
            logger.info(f"Audio input: {self._audio_frame_count} frames, max_amp={max_amp:.4f}")

        # Resample to Gemini's expected 16kHz if needed
        if self.input_sample_rate != input_sample_rate:
            audio_frame = resample(
                audio_frame,
                int(len(audio_frame) * self.input_sample_rate / input_sample_rate)
            )

        audio_frame = audio_to_int16(audio_frame)

        try:
            # Send as PCM audio dict to Gemini with sample rate in MIME type
            audio_bytes = audio_frame.tobytes()
            audio_msg = {
                "data": audio_bytes,
                "mime_type": f"audio/pcm;rate={self.input_sample_rate}",
            }
            await self.session.send_realtime_input(audio=audio_msg)
        except Exception as e:
            logger.warning("Failed to send audio frame: %s", e)

    async def emit(self) -> Tuple[int, NDArray[np.int16]] | AdditionalOutputs | None:
        """Emit audio frame to be played by speaker."""
        # Handle idle behavior (only if enabled)
        if config.IDLE_BEHAVIOR_ENABLED:
            idle_duration = asyncio.get_event_loop().time() - self.last_activity_time
            if idle_duration > 15.0 and self.deps.movement_manager.is_idle():
                try:
                    await self.send_idle_signal(idle_duration)
                except Exception as e:
                    logger.warning("Idle signal skipped: %s", e)
                return None
            self.last_activity_time = asyncio.get_event_loop().time()

        return await wait_for_item(self.output_queue)

    async def shutdown(self) -> None:
        """Shutdown the handler."""
        self._shutdown_requested = True

        if self.session:
            try:
                await self.session.close()
            except Exception as e:
                logger.debug("Session close error: %s", e)
            finally:
                self.session = None

        # Disconnect MCP servers
        if self.mcp_manager:
            try:
                await self.mcp_manager.disconnect_all()
            except Exception as e:
                logger.debug("MCP disconnect error: %s", e)

        # Clear output queue
        while not self.output_queue.empty():
            try:
                self.output_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    def format_timestamp(self) -> str:
        """Format current timestamp with date, time, and elapsed seconds."""
        loop_time = asyncio.get_event_loop().time()
        elapsed_seconds = loop_time - self.start_time
        dt = datetime.now()
        return f"[{dt.strftime('%Y-%m-%d %H:%M:%S')} | +{elapsed_seconds:.1f}s]"

    async def send_idle_signal(self, idle_duration: float) -> None:
        """Send an idle signal to trigger autonomous behavior."""
        logger.debug("Sending idle signal to Gemini")
        self.is_idle_tool_call = True

        timestamp_msg = (
            f"[Idle time update: {self.format_timestamp()} - No activity for {idle_duration:.1f}s] "
            "You've been idle for a while. Feel free to get creative - dance, show an emotion, "
            "look around, do nothing, or just be yourself!"
        )

        if not self.session:
            logger.debug("No session, cannot send idle signal")
            return

        await self.session.send_client_content(
            turns=types.Content(
                parts=[types.Part(text=timestamp_msg)]
            )
        )
