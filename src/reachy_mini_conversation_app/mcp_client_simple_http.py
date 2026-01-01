"""MCP (Model Context Protocol) client using simple HTTP POST requests.

This implements the Streamable HTTP transport per the MCP spec:
- Every JSON-RPC message is a new HTTP POST request
- Accept header includes both application/json and text/event-stream
- No persistent connections or SSE streams required for basic tool usage
"""

import json
import logging
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field

import httpx


logger = logging.getLogger(__name__)

# MCP protocol constants
MCP_PROTOCOL_VERSION = "2025-03-26"
ACCEPT_HEADER = "application/json, text/event-stream"
CONTENT_TYPE = "application/json"


@dataclass
class MCPServerConfig:
    """Configuration for an MCP server connection."""

    name: str
    url: str
    # Azure AD authentication (for D365 F&O, etc.)
    azure_tenant_id: Optional[str] = None
    azure_client_id: Optional[str] = None
    azure_client_secret: Optional[str] = None
    azure_resource: Optional[str] = None  # e.g., https://your-org.operations.dynamics.com
    # Simple bearer token auth
    bearer_token: Optional[str] = None
    # Additional headers
    headers: Dict[str, str] = field(default_factory=dict)

    @property
    def uses_azure_auth(self) -> bool:
        """Check if this server uses Azure AD authentication."""
        return all([
            self.azure_tenant_id,
            self.azure_client_id,
            self.azure_client_secret,
            self.azure_resource,
        ])


@dataclass
class MCPTool:
    """Represents a tool from an MCP server."""

    name: str
    description: str
    input_schema: Dict[str, Any]
    server_name: str  # Which MCP server this tool belongs to


class MCPClientManager:
    """Manages connections to multiple MCP servers using simple HTTP POST.

    This follows the MCP Streamable HTTP spec for basic (non-streaming) usage:
    - All messages sent via HTTP POST
    - No GET/SSE streams (those are optional per spec)
    - Stateless request-response pattern
    """

    def __init__(self, configs: List[MCPServerConfig]):
        """Initialize with list of MCP server configurations."""
        self.configs = {cfg.name: cfg for cfg in configs}
        self._tools: Dict[str, MCPTool] = {}  # tool_name -> MCPTool
        self._tokens: Dict[str, str] = {}  # Cached Azure tokens
        self._session_ids: Dict[str, str] = {}  # server_name -> Mcp-Session-Id
        self._request_id = 0
        self._http_client: Optional[httpx.AsyncClient] = None

    def _next_request_id(self) -> int:
        """Generate next JSON-RPC request ID."""
        self._request_id += 1
        return self._request_id

    async def _get_http_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(timeout=30.0)
        return self._http_client

    async def _get_azure_token(self, config: MCPServerConfig) -> str:
        """Acquire token using Azure AD Client Credentials flow via REST."""
        cache_key = f"{config.azure_tenant_id}:{config.azure_client_id}"

        # Check cache (simple in-memory, no expiry check for now)
        if cache_key in self._tokens:
            return self._tokens[cache_key]

        token_url = f"https://login.microsoftonline.com/{config.azure_tenant_id}/oauth2/token"

        # Use 'resource' parameter for client_credentials grant (D365 style)
        data = {
            "grant_type": "client_credentials",
            "client_id": config.azure_client_id,
            "client_secret": config.azure_client_secret,
            "resource": config.azure_resource,
        }

        client = await self._get_http_client()
        response = await client.post(token_url, data=data)

        if response.status_code == 200:
            result = response.json()
            token = result["access_token"]
            self._tokens[cache_key] = token
            logger.info("Acquired Azure AD token for %s", config.name)
            return token
        else:
            error = response.text
            raise Exception(f"Could not acquire Azure AD token for {config.name}: {error}")

    def _build_headers(self, server_name: str, auth_token: Optional[str] = None) -> Dict[str, str]:
        """Build headers for MCP request."""
        headers = {
            "Accept": ACCEPT_HEADER,
            "Content-Type": CONTENT_TYPE,
        }

        if auth_token:
            headers["Authorization"] = f"Bearer {auth_token}"

        # Include session ID if we have one
        if server_name in self._session_ids:
            headers["Mcp-Session-Id"] = self._session_ids[server_name]

        return headers

    async def _post_jsonrpc(
        self,
        server_name: str,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Send JSON-RPC message via HTTP POST.

        Per MCP spec:
        - If payload is a request (has 'method' and 'id'), expect a response
        - If payload is a notification (has 'method', no 'id'), expect 202 Accepted
        """
        client = await self._get_http_client()

        logger.debug("MCP POST to %s: %s", url, json.dumps(payload)[:200])
        response = await client.post(url, headers=headers, json=payload)

        # Check for session ID in response headers
        if "Mcp-Session-Id" in response.headers:
            self._session_ids[server_name] = response.headers["Mcp-Session-Id"]
            logger.debug("Got session ID for %s: %s", server_name, self._session_ids[server_name])

        # Notification (no id) should get 202 Accepted
        if "id" not in payload:
            if response.status_code == 202:
                logger.debug("Notification accepted")
                return None
            else:
                logger.warning("Unexpected status for notification: %d", response.status_code)
                return None

        # Request should get JSON response
        if response.status_code != 200:
            logger.error("MCP request failed: %d %s", response.status_code, response.text[:500])
            raise Exception(f"MCP request failed: {response.status_code}")

        # Handle response content type
        content_type = response.headers.get("Content-Type", "")

        if "application/json" in content_type:
            return response.json()
        elif "text/event-stream" in content_type:
            # SSE response - parse the events to find our response
            # For simple requests, server usually sends one event with the result
            return self._parse_sse_response(response.text)
        else:
            logger.warning("Unexpected content type: %s", content_type)
            # Try to parse as JSON anyway
            try:
                return response.json()
            except Exception:
                raise Exception(f"Unexpected content type: {content_type}")

    def _parse_sse_response(self, sse_text: str) -> Optional[Dict[str, Any]]:
        """Parse SSE response to extract JSON-RPC result."""
        # SSE format: "data: {...json...}\n\n"
        for line in sse_text.split("\n"):
            if line.startswith("data: "):
                data = line[6:]
                try:
                    return json.loads(data)
                except json.JSONDecodeError:
                    continue
        return None

    async def connect(self, server_name: str) -> bool:
        """Connect to a specific MCP server (initialize + list tools)."""
        if server_name not in self.configs:
            logger.error("Unknown MCP server: %s", server_name)
            return False

        config = self.configs[server_name]

        try:
            # Get auth token if needed
            auth_token = None
            if config.uses_azure_auth:
                auth_token = await self._get_azure_token(config)
            elif config.bearer_token:
                auth_token = config.bearer_token

            logger.info("Connecting to MCP server: %s at %s", server_name, config.url)

            # Step 1: Send initialize request
            headers = self._build_headers(server_name, auth_token)
            init_request = {
                "jsonrpc": "2.0",
                "id": self._next_request_id(),
                "method": "initialize",
                "params": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {
                        "name": "reachy-mini-conversation-app",
                        "version": "1.0.0",
                    },
                },
            }

            init_response = await self._post_jsonrpc(server_name, config.url, headers, init_request)
            if not init_response or "result" not in init_response:
                logger.error("Initialize failed: %s", init_response)
                return False

            logger.debug("Initialize response: %s", init_response)

            # Step 2: Send initialized notification
            headers = self._build_headers(server_name, auth_token)
            init_notification = {
                "jsonrpc": "2.0",
                "method": "notifications/initialized",
            }
            await self._post_jsonrpc(server_name, config.url, headers, init_notification)

            # Step 3: List tools
            headers = self._build_headers(server_name, auth_token)
            list_tools_request = {
                "jsonrpc": "2.0",
                "id": self._next_request_id(),
                "method": "tools/list",
                "params": {},
            }

            tools_response = await self._post_jsonrpc(server_name, config.url, headers, list_tools_request)
            if not tools_response or "result" not in tools_response:
                logger.error("List tools failed: %s", tools_response)
                return False

            # Parse and store tools
            tools_result = tools_response["result"]
            for tool in tools_result.get("tools", []):
                mcp_tool = MCPTool(
                    name=tool["name"],
                    description=tool.get("description", ""),
                    input_schema=tool.get("inputSchema", {}),
                    server_name=server_name,
                )
                # Prefix with server name to avoid collisions
                full_name = f"mcp_{server_name}_{tool['name']}"
                self._tools[full_name] = mcp_tool
                logger.info("Discovered MCP tool: %s from %s", tool["name"], server_name)

            logger.info("Connected to MCP server: %s (%d tools)", server_name, len(tools_result.get("tools", [])))
            return True

        except Exception as e:
            logger.error("Failed to connect to MCP server %s: %s", server_name, e)
            return False

    async def connect_all(self) -> Dict[str, bool]:
        """Connect to all configured MCP servers."""
        results = {}
        for name in self.configs:
            results[name] = await self.connect(name)
        return results

    def get_tools(self) -> List[MCPTool]:
        """Get all discovered MCP tools."""
        return list(self._tools.values())

    def get_tool_specs_for_gemini(self) -> List[Dict[str, Any]]:
        """Convert MCP tools to Gemini function declaration format."""
        declarations = []
        for full_name, tool in self._tools.items():
            decl: Dict[str, Any] = {
                "name": full_name,
                "description": f"[MCP:{tool.server_name}] {tool.description}",
            }
            if tool.input_schema and tool.input_schema.get("properties"):
                decl["parameters"] = {
                    "type": "object",
                    "properties": tool.input_schema.get("properties", {}),
                    "required": tool.input_schema.get("required", []),
                }
            declarations.append(decl)
        return declarations

    def get_tool_specs_for_openai(self) -> List[Dict[str, Any]]:
        """Convert MCP tools to OpenAI tool format."""
        specs = []
        for full_name, tool in self._tools.items():
            spec = {
                "type": "function",
                "name": full_name,
                "description": f"[MCP:{tool.server_name}] {tool.description}",
                "parameters": tool.input_schema or {"type": "object", "properties": {}},
            }
            specs.append(spec)
        return specs

    async def call_tool(self, full_tool_name: str, arguments: Dict[str, Any]) -> Any:
        """Call an MCP tool by its full name (mcp_servername_toolname)."""
        tool = self._tools.get(full_tool_name)
        if not tool:
            raise ValueError(f"Unknown MCP tool: {full_tool_name}")

        config = self.configs.get(tool.server_name)
        if not config:
            raise ValueError(f"No config for MCP server: {tool.server_name}")

        try:
            # Get auth token if needed
            auth_token = None
            if config.uses_azure_auth:
                auth_token = await self._get_azure_token(config)
            elif config.bearer_token:
                auth_token = config.bearer_token

            headers = self._build_headers(tool.server_name, auth_token)

            # Send tools/call request
            call_request = {
                "jsonrpc": "2.0",
                "id": self._next_request_id(),
                "method": "tools/call",
                "params": {
                    "name": tool.name,
                    "arguments": arguments,
                },
            }

            logger.info("Calling MCP tool: %s with args: %s", tool.name, arguments)
            response = await self._post_jsonrpc(tool.server_name, config.url, headers, call_request)

            if not response:
                return {"error": "No response from MCP server"}

            if "error" in response:
                error = response["error"]
                logger.error("MCP tool call error: %s", error)
                return {"error": error.get("message", str(error))}

            if "result" in response:
                result = response["result"]
                # Extract content from result
                contents = []
                for item in result.get("content", []):
                    if item.get("type") == "text":
                        contents.append(item.get("text", ""))
                    else:
                        contents.append(str(item))
                return {"result": "\n".join(contents) if contents else "OK"}

            return {"result": str(response)}

        except Exception as e:
            logger.error("MCP tool call failed: %s - %s", full_tool_name, e)
            return {"error": str(e)}

    def is_mcp_tool(self, tool_name: str) -> bool:
        """Check if a tool name is an MCP tool."""
        return tool_name.startswith("mcp_") and tool_name in self._tools

    async def disconnect(self, server_name: str) -> None:
        """Disconnect from a specific MCP server (cleanup)."""
        # Remove session ID
        self._session_ids.pop(server_name, None)

        # Remove tools from this server
        to_remove = [name for name, tool in self._tools.items() if tool.server_name == server_name]
        for name in to_remove:
            del self._tools[name]

        logger.info("Disconnected from MCP server: %s", server_name)

    async def disconnect_all(self) -> None:
        """Disconnect from all MCP servers."""
        for name in list(self.configs.keys()):
            await self.disconnect(name)

        # Close HTTP client
        if self._http_client:
            await self._http_client.aclose()
            self._http_client = None
