from typing import Any

from dify_plugin import ToolProvider
from dify_plugin.errors.tool import ToolProviderCredentialValidationError

from emeans_tools_lib.client import EmeansClient, SidecarError

# Tests replace this to inject a mock transport.
_client_factory = EmeansClient.from_credentials


class EmeansProvider(ToolProvider):
    def _validate_credentials(self, credentials: dict[str, Any]) -> None:
        if not str(credentials.get("sidecar_url") or "").strip():
            raise ToolProviderCredentialValidationError(
                "Invalid sidecar URL: it is required, for example http://emeans-server:8000."
            )
        if not str(credentials.get("api_key") or "").strip():
            raise ToolProviderCredentialValidationError(
                "API key is required: use the value of EMEANS_API_KEY on the sidecar."
            )
        try:
            with _client_factory(credentials) as client:
                client.health()
        except SidecarError as e:
            raise ToolProviderCredentialValidationError(str(e)) from None
