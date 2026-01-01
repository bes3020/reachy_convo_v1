import os
import logging

from dotenv import find_dotenv, load_dotenv


logger = logging.getLogger(__name__)

# Locate .env file (search upward from current working directory)
dotenv_path = find_dotenv(usecwd=True)

if dotenv_path:
    # Load .env and override environment variables
    load_dotenv(dotenv_path=dotenv_path, override=True)
    logger.info(f"Configuration loaded from {dotenv_path}")
else:
    logger.warning("No .env file found, using environment variables")


class Config:
    """Configuration class for the conversation app."""

    # API Provider selection: "openai" or "gemini"
    API_PROVIDER = os.getenv("API_PROVIDER", "openai").lower()

    # OpenAI settings
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")  # The key is downloaded in console.py if needed
    MODEL_NAME = os.getenv("MODEL_NAME", "gpt-realtime")

    # Gemini settings
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL_NAME", "gemini-2.5-flash-native-audio-preview-12-2025")
    GEMINI_VIDEO_ENABLED = os.getenv("GEMINI_VIDEO_ENABLED", "false").lower() == "true"
    GEMINI_SEARCH_ENABLED = os.getenv("GEMINI_SEARCH_ENABLED", "false").lower() == "true"

    # Idle behavior - send prompts to encourage autonomous actions when idle
    IDLE_BEHAVIOR_ENABLED = os.getenv("IDLE_BEHAVIOR_ENABLED", "false").lower() == "true"

    # Optional
    HF_HOME = os.getenv("HF_HOME", "./cache")
    LOCAL_VISION_MODEL = os.getenv("LOCAL_VISION_MODEL", "HuggingFaceTB/SmolVLM2-2.2B-Instruct")
    HF_TOKEN = os.getenv("HF_TOKEN")  # Optional, falls back to hf auth login if not set

    logger.debug(f"Provider: {API_PROVIDER}, Model: {MODEL_NAME}, HF_HOME: {HF_HOME}, Vision Model: {LOCAL_VISION_MODEL}")

    REACHY_MINI_CUSTOM_PROFILE = os.getenv("REACHY_MINI_CUSTOM_PROFILE")
    logger.debug(f"Custom Profile: {REACHY_MINI_CUSTOM_PROFILE}")

    # MCP (Model Context Protocol) settings
    # Enable MCP integration
    MCP_ENABLED = os.getenv("MCP_ENABLED", "false").lower() == "true"

    # D365 Finance & Operations MCP Server
    MCP_D365_ENABLED = os.getenv("MCP_D365_ENABLED", "false").lower() == "true"
    MCP_D365_URL = os.getenv("MCP_D365_URL")  # SSE endpoint, e.g., https://your-d365-mcp.azurewebsites.net/sse
    MCP_D365_TENANT_ID = os.getenv("MCP_D365_TENANT_ID")
    MCP_D365_CLIENT_ID = os.getenv("MCP_D365_CLIENT_ID")
    MCP_D365_CLIENT_SECRET = os.getenv("MCP_D365_CLIENT_SECRET")
    MCP_D365_RESOURCE = os.getenv("MCP_D365_RESOURCE")  # e.g., https://your-org.operations.dynamics.com

    # Additional MCP servers can be configured via JSON
    # Format: [{"name": "server1", "url": "https://...", "bearer_token": "..."}]
    MCP_SERVERS_JSON = os.getenv("MCP_SERVERS_JSON")

    if MCP_ENABLED:
        logger.info("MCP integration enabled")
        if MCP_D365_ENABLED:
            logger.info(f"D365 MCP server configured: {MCP_D365_URL}")


config = Config()


def set_custom_profile(profile: str | None) -> None:
    """Update the selected custom profile at runtime and expose it via env.

    This ensures modules that read `config` and code that inspects the
    environment see a consistent value.
    """
    try:
        config.REACHY_MINI_CUSTOM_PROFILE = profile
    except Exception:
        pass
    try:
        import os as _os

        if profile:
            _os.environ["REACHY_MINI_CUSTOM_PROFILE"] = profile
        else:
            # Remove to reflect default
            _os.environ.pop("REACHY_MINI_CUSTOM_PROFILE", None)
    except Exception:
        pass
