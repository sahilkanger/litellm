"""
Gateway E2E smoke for Rust-backed OCR.

Start the proxy with:

litellm --config tests/e2e/gateway/litellm-config.yml --port 4000
"""

from __future__ import annotations

import base64
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import httpx
import pytest
import yaml
from pydantic import BaseModel, ConfigDict, Field

JsonValue = Union[str, int, float, bool, None, "JsonObject", "JsonList"]
JsonObject = dict[str, JsonValue]
JsonList = list[JsonValue]

AZURE_DI_MODEL = "rust-ocr-azure-document-intelligence"
INVOICE_NUMBER = "INV-123"
INVOICE_FIXTURE = Path(__file__).parent / "fixtures" / "invoice_three_page.pdf"

TEST_PDF_URL = (
    "https://cdn.jsdelivr.net/gh/BerriAI/litellm"
    "@d769e81c90d453240c61fc572cdb27fae06a89d0"
    "/tests/llm_translation/fixtures/dummy.pdf"
)
TEST_IMAGE_URL = (
    "https://cdn.jsdelivr.net/gh/BerriAI/litellm"
    "@d769e81c90d453240c61fc572cdb27fae06a89d0"
    "/tests/image_gen_tests/test_image.png"
)

RUST_OCR_GATEWAY_CASES = [
    pytest.param(
        "rust-ocr-mistral",
        {"type": "document_url", "document_url": TEST_PDF_URL},
        id="mistral",
    ),
    pytest.param(
        "rust-ocr-azure-ai",
        {"type": "document_url", "document_url": TEST_PDF_URL},
        id="azure_ai",
    ),
    pytest.param(
        "rust-ocr-azure-document-intelligence",
        {"type": "document_url", "document_url": TEST_PDF_URL},
        id="azure_document_intelligence",
    ),
    pytest.param(
        "rust-ocr-vertex-mistral",
        {"type": "document_url", "document_url": TEST_PDF_URL},
        id="vertex_mistral",
    ),
    pytest.param(
        "rust-ocr-vertex-deepseek",
        {
            "type": "image_url",
            "image_url": os.getenv("RUST_OCR_IMAGE_URL", TEST_IMAGE_URL),
        },
        id="vertex_deepseek",
    ),
]

CONFIG_PATH = Path(__file__).with_name("litellm-config.yml")


class ModelInfoEntry(BaseModel):
    model_config = ConfigDict(extra="allow")

    model_name: str


class ModelInfoResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    data: list[ModelInfoEntry]


class GatewayConfigModel(BaseModel):
    model_config = ConfigDict(extra="allow")

    model_list: list[ModelInfoEntry]


class OcrPageModel(BaseModel):
    model_config = ConfigDict(extra="allow")

    index: int
    markdown: str


class OcrTableModel(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    row_count: int = Field(alias="rowCount")
    column_count: int = Field(alias="columnCount")


class OcrKeyValueElement(BaseModel):
    model_config = ConfigDict(extra="allow")

    content: str


class OcrKeyValuePairModel(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    key: OcrKeyValueElement
    value: OcrKeyValueElement | None = None


class OcrResponseModel(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    object: str
    model: str
    pages: list[OcrPageModel]
    content: str | None = None
    tables: list[OcrTableModel] | None = None
    key_value_pairs: list[OcrKeyValuePairModel] | None = Field(
        default=None, alias="keyValuePairs"
    )


class ProxyErrorBody(BaseModel):
    model_config = ConfigDict(extra="allow")

    message: str


class ProxyErrorResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    error: ProxyErrorBody


@dataclass(frozen=True)
class OcrGateway:
    base_url: str
    master_key: str

    def _client(self) -> httpx.Client:
        return httpx.Client(timeout=float(os.getenv("E2E_REQUEST_TIMEOUT", "120")))

    def model_info(self) -> ModelInfoResponse:
        with self._client() as client:
            response = client.get(
                f"{self.base_url.rstrip('/')}/model/info",
                headers={"Authorization": f"Bearer {self.master_key}"},
            )
        assert response.status_code == 200
        return ModelInfoResponse.model_validate(response.json())

    def model_names(self) -> set[str]:
        return {entry.model_name for entry in self.model_info().data}

    def ocr(
        self,
        model: str,
        document: JsonObject,
        pages: JsonValue = None,
        features: JsonValue = None,
    ) -> httpx.Response:
        body: JsonObject = {"model": model, "document": document}
        if pages is not None:
            body = {**body, "pages": pages}
        if features is not None:
            body = {**body, "features": features}
        with self._client() as client:
            return client.post(
                f"{self.base_url.rstrip('/')}/v1/ocr",
                headers={"Authorization": f"Bearer {self.master_key}"},
                json=body,
            )


@dataclass(frozen=True)
class OcrResources:
    gateway: OcrGateway


@pytest.fixture
def resources() -> OcrResources:
    proxy_url = os.getenv("LITELLM_PROXY_URL")
    if not proxy_url:
        pytest.skip(
            "Start a Rust OCR proxy and set LITELLM_PROXY_URL, e.g. http://localhost:4000"
        )
    return OcrResources(
        gateway=OcrGateway(
            base_url=proxy_url,
            master_key=os.getenv("LITELLM_MASTER_KEY", "sk-1234"),
        )
    )


def _parse_ocr(response: httpx.Response) -> OcrResponseModel:
    assert response.status_code == 200
    return OcrResponseModel.model_validate(response.json())


def _three_page_pdf_data_uri() -> str:
    if not INVOICE_FIXTURE.is_file():
        raise FileNotFoundError(
            f"missing invoice fixture {INVOICE_FIXTURE}; regenerate it with "
            "tests/e2e/gateway/fixtures/generate_invoice_fixture.py"
        )
    encoded = base64.b64encode(INVOICE_FIXTURE.read_bytes()).decode("ascii")
    return f"data:application/pdf;base64,{encoded}"


@pytest.fixture
def three_page_document() -> JsonObject:
    return {"type": "document_url", "document_url": _three_page_pdf_data_uri()}


def _require_azure_di(resources: OcrResources) -> None:
    if AZURE_DI_MODEL not in resources.gateway.model_names():
        pytest.skip(f"{AZURE_DI_MODEL} is not loaded on the gateway")


@pytest.mark.e2e
class TestAzureDocumentIntelligencePagesParity:
    def test_zero_based_pages_are_deduped_and_normalized(
        self, resources: OcrResources, three_page_document: JsonObject
    ) -> None:
        _require_azure_di(resources)
        response = resources.gateway.ocr(
            AZURE_DI_MODEL, three_page_document, pages=[2, 0, 2]
        )
        parsed = _parse_ocr(response)
        assert [page.index for page in parsed.pages] == [0, 2]

    def test_single_zero_based_page(
        self, resources: OcrResources, three_page_document: JsonObject
    ) -> None:
        _require_azure_di(resources)
        response = resources.gateway.ocr(AZURE_DI_MODEL, three_page_document, pages=[0])
        parsed = _parse_ocr(response)
        assert [page.index for page in parsed.pages] == [0]

    def test_out_of_range_page_returns_provider_bad_request(
        self, resources: OcrResources, three_page_document: JsonObject
    ) -> None:
        _require_azure_di(resources)
        response = resources.gateway.ocr(
            AZURE_DI_MODEL, three_page_document, pages=[99]
        )
        assert response.status_code == 400
        ProxyErrorResponse.model_validate(response.json())

    def test_full_document_preserves_content_and_extra_fields(
        self, resources: OcrResources, three_page_document: JsonObject
    ) -> None:
        _require_azure_di(resources)
        response = resources.gateway.ocr(
            AZURE_DI_MODEL, three_page_document, features=["keyValuePairs"]
        )
        parsed = _parse_ocr(response)
        assert parsed.object == "ocr"
        assert len(parsed.pages) == 3
        assert parsed.content
        assert parsed.tables
        assert parsed.key_value_pairs
        assert any(
            pair.value is not None and INVOICE_NUMBER in pair.value.content
            for pair in parsed.key_value_pairs
        )


PUBLIC_400_CASES = [
    pytest.param({"pages": [0, -1]}, id="negative_page"),
    pytest.param({"pages": "1-,foo"}, id="malformed_page_string"),
    pytest.param({"pages": ["one"]}, id="malformed_page_list"),
    pytest.param({"pages": {"first": 1}}, id="malformed_page_type"),
    pytest.param({"features": ["bad feature!"]}, id="malformed_feature_list"),
    pytest.param({"features": "bad feature!"}, id="malformed_feature_string"),
    pytest.param({"features": 7}, id="malformed_feature_type"),
]


@pytest.mark.e2e
class TestAzureDocumentIntelligencePublicValidation:
    @pytest.mark.parametrize("overrides", PUBLIC_400_CASES)
    def test_invalid_request_returns_typed_proxy_400(
        self,
        resources: OcrResources,
        three_page_document: JsonObject,
        overrides: dict[str, JsonValue],
    ) -> None:
        _require_azure_di(resources)
        response = resources.gateway.ocr(
            AZURE_DI_MODEL,
            three_page_document,
            pages=overrides.get("pages"),
            features=overrides.get("features"),
        )
        assert response.status_code == 400
        error = ProxyErrorResponse.model_validate(response.json())
        assert error.error.message


class TestRustOcrGateway:
    def test_rust_ocr_models_are_on_gateway_config(self) -> None:
        config = GatewayConfigModel.model_validate(
            yaml.safe_load(CONFIG_PATH.read_text())
        )
        configured_models = {entry.model_name for entry in config.model_list}

        expected_models = {case.values[0] for case in RUST_OCR_GATEWAY_CASES}
        assert expected_models.issubset(configured_models)

    def test_running_gateway_loaded_rust_ocr_models(
        self, resources: OcrResources
    ) -> None:
        expected_models = {case.values[0] for case in RUST_OCR_GATEWAY_CASES}
        assert expected_models.issubset(resources.gateway.model_names())

    @pytest.mark.parametrize(("model", "document"), RUST_OCR_GATEWAY_CASES)
    def test_rust_ocr_model_gateway_response(
        self, resources: OcrResources, model: str, document: JsonObject
    ) -> None:
        parsed = _parse_ocr(resources.gateway.ocr(model, document))
        assert parsed.object == "ocr"
        assert parsed.pages
