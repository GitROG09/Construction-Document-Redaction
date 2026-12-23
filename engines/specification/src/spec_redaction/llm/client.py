"""Azure OpenAI client wrapper for structured redaction analysis."""
import json
import os
import re
import time
from typing import Dict, Any, Optional, List, Union
import logging
import hashlib
from .hardening import (
    DiskCache,
    askable_types,
    build_prompt,
    entity_schema,
    extract_resilient,
    validate_entities,
)

from ..models.cluster import ActionType

logger = logging.getLogger(__name__)
_PART_NUMBER_ENTITY = re.compile(
    r"^\s*Part\s*#\s*[A-Z0-9][A-Z0-9._/-]*\s*$",
    re.IGNORECASE,
)


class LLMClient:
    """Wrapper for LLM API calls with retry logic and error handling."""

    def __init__(
            self, llm_settings: Dict[str, Any]
        ):
        if not isinstance(llm_settings, dict):
            raise ValueError("The 'llm' settings section must be a mapping")

        # Auto-load .env if present in workspace root or current directory
        for candidate_dir in [os.getcwd(), os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))]:
            env_path = os.path.join(candidate_dir, ".env")
            if os.path.isfile(env_path):
                try:
                    with open(env_path, "r", encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if line and not line.startswith("#") and "=" in line:
                                k, v = line.split("=", 1)
                                k = k.strip()
                                v = v.strip().strip("'\"")
                                if k and k not in os.environ:
                                    os.environ[k] = v
                except Exception:
                    pass
                break

        self.provider = self._required_string(llm_settings, "provider").lower()
        if self.provider not in {"azure_openai", "azure-openai", "azure"}:
            raise ValueError("Only the 'azure_openai' provider is supported")
        self.deployment_name = (
            os.environ.get("AZURE_OPENAI_DEPLOYMENT")
            or self._required_string(llm_settings, "deployment_name")
        )
        self.temperature = self._number_setting(
            llm_settings, "temperature", 0.0, float
        )
        self.max_tokens = self._number_setting(
            llm_settings, "max_tokens", 4000, int
        )
        self.timeout = self._number_setting(
            llm_settings, "timeout", 60, int
        )
        api_key_env = self._required_string(llm_settings, "api_key_env")
        self.api_key = os.environ.get(api_key_env) or os.environ.get("AZURE_OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                f"Azure OpenAI API key not found in environment variable "
                f"'{api_key_env}' (configured by 'llm.api_key_env')"
            )
        self.azure_endpoint = (
            os.environ.get("AZURE_OPENAI_ENDPOINT")
            or self._required_string(llm_settings, "azure_endpoint")
        ).rstrip("/")
        self.api_version = (
            os.environ.get("AZURE_OPENAI_API_VERSION")
            or self._required_string(llm_settings, "api_version")
        )
        self.reset_usage()
        try:
            from openai import AzureOpenAI
        except ImportError:
            logger.error("OpenAI package not installed. Install with: pip install openai")
            raise
        self.client = AzureOpenAI(
            api_version=self.api_version,
            azure_endpoint=self.azure_endpoint,
            api_key=self.api_key,
            timeout=self.timeout,
        )
        logger.info(
            "Initialized Azure OpenAI client with deployment %s",
            self.deployment_name,
        )

    def reset_usage(self) -> None:
        """Start a fresh usage counter for one pipeline operation."""
        self._usage = dict(input_tokens=0, output_tokens=0, cached_input_tokens=0,
                           api_calls=0, missing_usage_responses=0,
                           api_attempts=0, unreported_api_calls=0)

    def usage_snapshot(self) -> Dict[str, int]:
        """Return a copy of token usage reported by successful API responses."""
        return dict(self._usage)

    @staticmethod
    def _required_string(settings: Dict[str, Any], key: str) -> str:
        value = settings.get(key)
        if value is None or not str(value).strip():
            raise ValueError(f"Missing required LLM setting: 'llm.{key}'")
        return str(value).strip()

    @staticmethod
    def _number_setting(
        settings: Dict[str, Any],
        key: str,
        default: Any,
        converter: Any,
    ) -> Any:
        value = settings.get(key, default)
        try:
            parsed = converter(value)
        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid LLM setting 'llm.{key}': expected "
                f"{converter.__name__}, got {value!r}"
            ) from None
        if parsed <= 0 and key != "temperature":
            raise ValueError(
                f"Invalid LLM setting 'llm.{key}': must be greater than zero"
            )
        if key == "temperature" and parsed < 0:
            raise ValueError(
                f"Invalid LLM setting 'llm.{key}': must not be negative"
            )
        return parsed

    def call_with_retries(self, prompt: str, schema: Dict[str, Any],
                          max_retries: int = 5,
                          image_data_url: Optional[Union[str, List[str]]] = None) -> Optional[Dict[str, Any]]:
        try:
            from openai import BadRequestError
        except ImportError:
            BadRequestError = ()  # type: ignore[assignment]

        for attempt in range(max_retries):
            try:
                retry_prompt = prompt if attempt == 0 else (
                    f"{prompt}\n\nPrevious response was invalid. Return only valid JSON "
                    "matching the requested schema."
                )
                response = (self._make_api_call(retry_prompt, schema, image_data_url=image_data_url)
                            if image_data_url else self._make_api_call(retry_prompt, schema))
                parsed_response = self._parse_and_validate_response(response, schema)
                return parsed_response
            except BadRequestError as e:
                logger.error("LLM request rejected; not retrying: %s", e)
                raise
            except Exception as e:
                logger.warning(f"LLM call attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(min(2 ** (attempt + 1), 20))
                else:
                    logger.error(f"All {max_retries} LLM call attempts failed")
                    return None

    def _make_api_call(self, prompt: str, schema: Dict[str, Any],
                       image_data_url: Optional[Union[str, List[str]]] = None) -> str:
        from openai import RateLimitError
        from ..concurrency import defer_api_calls, wait_for_api_retry

        wait_for_api_retry()
        if not hasattr(self, "_usage"):
            self.reset_usage()
        self._usage["api_attempts"] += 1
        self._usage["unreported_api_calls"] += 1
        self._checkpoint_usage()
        try:
            response = self.client.chat.completions.create(
                model=self.deployment_name,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                                        *[{"type": "image_url", "image_url": {"url": url, "detail": "high"}}
                                            for url in (image_data_url if isinstance(image_data_url, list) else [image_data_url])],
                ] if image_data_url else prompt}],
                max_completion_tokens=self.max_tokens,
                temperature=self.temperature,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "redaction_entities",
                        "strict": True,
                        "schema": schema,
                    },
                },
            )
        except RateLimitError as exc:
            headers = exc.response.headers
            try:
                delay = (
                    float(headers['retry-after-ms']) / 1000
                    if 'retry-after-ms' in headers
                    else float(headers.get('retry-after', 2))
                )
                if not 0 < delay < float('inf'):
                    delay = 2
            except (TypeError, ValueError):
                delay = 2
            defer_api_calls(delay)
            logger.warning("Azure rate limit reached; pausing new worker requests for %.1fs", delay)
            raise
        self._record_usage(response)
        self._usage["unreported_api_calls"] -= 1
        self._checkpoint_usage()
        return response.choices[0].message.content or ""

    def _checkpoint_usage(self) -> None:
        callback = getattr(self, "usage_callback", None)
        if callback is not None:
            callback()

    def _record_usage(self, response: Any) -> None:
        self._usage["api_calls"] += 1
        usage = getattr(response, "usage", None)
        if usage is None:
            self._usage["missing_usage_responses"] += 1
            logger.warning("Azure OpenAI response did not include token usage")
            return

        prompt_tokens = getattr(usage, "prompt_tokens", None)
        completion_tokens = getattr(usage, "completion_tokens", None)
        if not isinstance(prompt_tokens, int) or not isinstance(completion_tokens, int):
            self._usage["missing_usage_responses"] += 1
            logger.warning("Azure OpenAI response contained incomplete token usage")
            return

        details = getattr(usage, "prompt_tokens_details", None)
        cached_tokens = getattr(details, "cached_tokens", 0) if details else 0
        if not isinstance(cached_tokens, int):
            cached_tokens = 0
        self._usage["input_tokens"] += prompt_tokens
        self._usage["output_tokens"] += completion_tokens
        self._usage["cached_input_tokens"] += min(cached_tokens, prompt_tokens)

    def _parse_and_validate_response(self, response: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        json_str = self._extract_json(response)
        if not json_str:
            raise ValueError("No valid JSON found in LLM response")

        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in LLM response: {e}")

        self._validate_against_schema(data, schema)
        return data

    def _extract_json(self, text: str) -> Optional[str]:
        start_idx = text.find('{')
        if start_idx == -1:
            return None

        brace_count = 0
        for i in range(start_idx, len(text)):
            if text[i] == '{':
                brace_count += 1
            elif text[i] == '}':
                brace_count -= 1
                if brace_count == 0:
                    return text[start_idx:i+1]

        return None

    def _validate_against_schema(self, data: Dict[str, Any], schema: Dict[str, Any]) -> None:
        if schema.get("type") == "object":
            properties = schema.get("properties", {})
            required = schema.get("required", [])

            if not isinstance(data, dict):
                raise ValueError("LLM response must be a JSON object")
            for field in required:
                if field not in data:
                    raise ValueError(f"Missing required field: {field}")
            for field, definition in properties.items():
                if field not in data:
                    continue
                value = data[field]
                expected = definition.get("type")
                if expected == "array" and not isinstance(value, list):
                    raise ValueError(f"Field {field} must be an array")
                if expected == "string" and not isinstance(value, str):
                    raise ValueError(f"Field {field} must be a string")
                if expected == "number" and not isinstance(value, (int, float)):
                    raise ValueError(f"Field {field} must be a number")
                if "enum" in definition and value not in definition["enum"]:
                    raise ValueError(f"Invalid value for {field}: {value}")


class LLMEntityDetector:
    """Detects entities using LLM with section-aware prompting."""

    def __init__(self, llm_client: LLMClient, policy_config: Dict[str, Any],
                 cache_dir: str = "./data/intermediate/llm_cache",
                 cache_enabled: bool = True):
        self.llm_client = llm_client
        self.policy_config = policy_config
        self.prompt_template = self._load_prompt_template()
        self._response_cache: Dict[str, List[Dict[str, Any]]] = {}
        self.askable = askable_types(policy_config)
        self.cache = DiskCache(cache_dir, enabled=cache_enabled)
        self.failures: List[Dict[str, Any]] = []
        self.considered_but_kept: List[Dict[str, Any]] = []
        logger.info("LLMEntityDetector initialized")

    def _load_prompt_template(self) -> str:
        return """
You are an expert in construction specification redaction. Your task is to identify sensitive information that should be redacted, pseudonymized, or otherwise handled according to the policy.

CONSTRUCTION SPECIFICATION CONTEXT:
- These are MasterFormat-based construction specifications
- They contain technical content that should generally be preserved
- Sensitive content includes: party identities, contact info, project identifiers, commercial terms, and security-sensitive details
- Technical content to preserve includes: ASTM/ANSI/UL references, materials, execution requirements, etc.

POLICY MATRIX:
{policy_description}

INPUT FORMAT:
You will receive specification text from a specific section. Analyze it and identify all entities that require action.

OUTPUT FORMAT:
Return a JSON object with the following structure:
{{
  "entities": [
    {{
      "entity_text": "exact text as it appears in the document",
      "entity_type": "one of the entity types from the policy",
      "recommended_action": "remove/pseudonymize/generalize/keep/flag",
      "confidence": 0.0-1.0,
      "reason": "brief explanation for your recommendation",
      "context": "surrounding text that helps understand the entity's usage"
    }}
  ]
}}

INSTRUCTIONS:
1. Read the specification text carefully
2. Identify all entities that match the policy categories
3. For each entity, provide the exact text, type, recommended action, confidence, and reason
4. Only include entities that actually require some form of action (remove/pseudonymize/generalize/flag)
5. Do not include technical content that should be kept (unless it's in a gray area needing review)
6. Be precise about the exact text - include punctuation and spacing as it appears
7. Consider the context - the same word may have different meanings in different locations
8. Provide confidence scores based on your certainty
9. If uncertain between actions, choose the more protective option (err on the side of redaction)
10. Consider position: headers/footers are higher risk than body text

SECTION CONTEXT:
{section_context}

SPECIFICATION TEXT TO ANALYZE:
{specification_text}

RETURN ONLY THE JSON OBJECT, NO ADDITIONAL TEXT:
"""

    def detect_entities_in_section(self, section_text: str,
                                  section_info: Dict[str, Any],
                                  profile: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        section_context = f"Section: {section_info.get('number', 'Unknown')} - {section_info.get('title', 'Unknown Title')}"
        prompt = build_prompt(
            self.askable, section_context, section_text, profile, self.policy_config
        )
        schema = entity_schema(self.askable)

        def call(text: str) -> List[Dict[str, Any]]:
            response = self.llm_client.call_with_retries(
                build_prompt(
                    self.askable, section_context, text, profile, self.policy_config
                ),
                schema,
            )
            if response is None or "entities" not in response:
                raise RuntimeError("LLM response omitted entities")
            retained = [
                {**item, "_considered": True}
                for item in response.get("considered_but_kept", [])
                if isinstance(item, dict)
            ]
            return [*response["entities"], *retained]

        namespace = hashlib.sha256(
            json.dumps(
                {"prompt": prompt, "schema": schema, "policy": self.policy_config},
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        items, failures = extract_resilient(
            call, section_text, self.cache, self.llm_client.deployment_name,
            namespace=namespace,
        )
        considered = [item for item in items if item.get("_considered")]
        items = [item for item in items if not item.get("_considered")]
        self.considered_but_kept.extend(considered)
        if failures:
            self.failures.extend([
                {"section": section_info, "fragment": fragment, "error": error}
                for fragment, error in failures
            ])
        valid, rejected = validate_entities(
            items,
            self.askable,
            echo_labels=[
                config.get("description", "")
                for config in self.policy_config.get("entity_types", {}).values()
            ] + list(self.askable.values()),
            source_text=section_text,
            identity_names=[entity.get("canonical", "") for entity in (profile or {}).get("entities", [])
                            if entity.get("entity_type") in {"project_name", "building_name"}],
        )
        norm = lambda value: " ".join(value.split()).casefold()
        chunk = norm(section_text)
        valid = [entity for entity in valid if norm(entity["entity_text"]) in chunk]
        for entity in valid:
            if _PART_NUMBER_ENTITY.fullmatch(entity["entity_text"]):
                entity.update({
                    "entity_type": "materials_products",
                    "recommended_action": "keep",
                    "basis": "not_sensitive",
                    "profile_entity_id": None,
                    "reason": "Part number is a technical product identifier.",
                })
        logger.debug("LLM raw output for %s: %s", section_info.get("number"), items)
        if rejected:
            logger.warning(
                "Rejected %d invalid LLM entities in %s: %s",
                len(rejected), section_info.get("number", "unknown"), rejected[:3],
            )
        logger.info(
            "LLM detected %d usable entities in section %s",
            len(valid), section_info.get("number", "unknown"),
        )
        return valid

    def selfcheck(self) -> bool:
        text = (
            "SECTION 05 50 00\n"
            "Provide handrails by Granite Peak Metalworks, Inc.\n"
            "Prepared for Lakeview Regional Medical Center, Project Cedar Hollow."
        )
        response = self.llm_client.call_with_retries(
            build_prompt(self.askable, "canary", text),
            entity_schema(self.askable),
        )
        if response is None:
            raise RuntimeError(
                "LLM canary call failed (see earlier errors); not a detection miss"
            )
        found = response.get("entities", [])
        logger.info("LLM canary returned %d entities", len(found))
        return len(found) > 0

    def _format_policy_for_prompt(self) -> str:
        entity_types = self.policy_config.get('entity_types', {})
        lines = []
        for entity_type, config in entity_types.items():
            action = config.get('action', 'keep')
            description = config.get('description', '')
            lines.append(f"- {entity_type}: {action} ({description})")
        return "\n".join(lines)