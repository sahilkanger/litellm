use std::collections::BTreeSet;

use crate::error::{json_type_name, CoreError, CoreResult};
use crate::ocr::transformation::{OcrAuthStrategy, OcrProviderConfig, OcrResponseHandling};
use crate::ocr::types::{
    AzureDocumentIntelligenceExtras, AzureKeyValuePair, AzureTable, OcrRequestData, OcrResponseData,
};
use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::providers::mistral::ocr::transformation::MISTRAL_OCR_CONFIG;

#[derive(Debug, Deserialize)]
struct AzureAnalyzeOperation {
    status: String,
    #[serde(rename = "analyzeResult")]
    analyze_result: Option<AzureAnalyzeResult>,
}

#[derive(Debug, Default, Deserialize)]
struct AzureAnalyzeResult {
    content: Option<String>,
    #[serde(default)]
    pages: Vec<AzureAnalyzePage>,
    tables: Option<Vec<AzureTable>>,
    #[serde(rename = "keyValuePairs")]
    key_value_pairs: Option<Vec<AzureKeyValuePair>>,
}

#[derive(Debug, Deserialize)]
struct AzureAnalyzePage {
    #[serde(rename = "pageNumber")]
    page_number: Option<i64>,
    width: Option<f64>,
    height: Option<f64>,
    unit: Option<String>,
    #[serde(default)]
    lines: Vec<AzureAnalyzeLine>,
}

#[derive(Debug, Deserialize)]
struct AzureAnalyzeLine {
    content: Option<String>,
}

const AZURE_AI_API_KEY_ENV: &str = "AZURE_AI_API_KEY";
const AZURE_AI_API_BASE_ENV: &str = "AZURE_AI_API_BASE";
const AZURE_DOCUMENT_INTELLIGENCE_API_KEY_ENV: &str = "AZURE_DOCUMENT_INTELLIGENCE_API_KEY";
const AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT_ENV: &str = "AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT";
const AZURE_DOCUMENT_INTELLIGENCE_API_VERSION: &str = "2024-11-30";
const AZURE_DOCUMENT_INTELLIGENCE_DEFAULT_DPI: i64 = 96;

const AZURE_DOCUMENT_INTELLIGENCE_SUPPORTED_OCR_PARAMS: &[&str] = &["pages", "features"];

pub struct AzureAiOcrConfig;
pub struct AzureDocumentIntelligenceOcrConfig;

pub const AZURE_AI_OCR_CONFIG: AzureAiOcrConfig = AzureAiOcrConfig;
pub const AZURE_DOCUMENT_INTELLIGENCE_OCR_CONFIG: AzureDocumentIntelligenceOcrConfig =
    AzureDocumentIntelligenceOcrConfig;

fn non_empty(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|value| !value.is_empty())
}

fn resolve_value(
    explicit: Option<&str>,
    env_name: &str,
    env_lookup: &dyn Fn(&str) -> Option<String>,
    missing_message: &str,
) -> CoreResult<String> {
    non_empty(explicit)
        .map(str::to_string)
        .or_else(|| env_lookup(env_name).filter(|value| !value.trim().is_empty()))
        .ok_or_else(|| CoreError::Auth(missing_message.to_string()))
}

pub fn resolve_azure_ai_api_key(
    api_key: Option<&str>,
    env_lookup: &dyn Fn(&str) -> Option<String>,
) -> CoreResult<String> {
    resolve_value(
        api_key,
        AZURE_AI_API_KEY_ENV,
        env_lookup,
        "Missing Azure AI API Key - A call is being made to Azure AI but no key is set either in the environment variables or via params",
    )
}

pub fn resolve_azure_ai_api_base(
    api_base: Option<&str>,
    env_lookup: &dyn Fn(&str) -> Option<String>,
) -> CoreResult<String> {
    resolve_value(
        api_base,
        AZURE_AI_API_BASE_ENV,
        env_lookup,
        "Missing Azure AI API Base - Set AZURE_AI_API_BASE environment variable or pass api_base parameter",
    )
}

pub fn complete_azure_ai_url(
    api_base: Option<&str>,
    env_lookup: &dyn Fn(&str) -> Option<String>,
) -> CoreResult<String> {
    let base = resolve_azure_ai_api_base(api_base, env_lookup)?;
    Ok(format!(
        "{}/providers/mistral/azure/ocr",
        base.trim_end_matches('/')
    ))
}

pub fn resolve_document_intelligence_api_key(
    api_key: Option<&str>,
    env_lookup: &dyn Fn(&str) -> Option<String>,
) -> CoreResult<String> {
    resolve_value(
        api_key,
        AZURE_DOCUMENT_INTELLIGENCE_API_KEY_ENV,
        env_lookup,
        "Missing Azure Document Intelligence API Key - Set AZURE_DOCUMENT_INTELLIGENCE_API_KEY environment variable or pass api_key parameter",
    )
}

pub fn resolve_document_intelligence_endpoint(
    api_base: Option<&str>,
    env_lookup: &dyn Fn(&str) -> Option<String>,
) -> CoreResult<String> {
    resolve_value(
        api_base,
        AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT_ENV,
        env_lookup,
        "Missing Azure Document Intelligence Endpoint - Set AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT environment variable or pass api_base parameter",
    )
}

fn encode_model_id(model: &str) -> String {
    let model_id = model.rsplit('/').next().unwrap_or(model);
    model_id
        .bytes()
        .flat_map(|byte| match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                vec![byte as char]
            }
            _ => format!("%{byte:02X}").chars().collect(),
        })
        .collect()
}

fn pages_token_is_valid(token: &str) -> bool {
    let mut parts = token.split('-');
    let Some(start) = parts.next() else {
        return false;
    };
    if start.is_empty() || !start.chars().all(|ch| ch.is_ascii_digit()) {
        return false;
    }
    match parts.next() {
        None => true,
        Some(end) => {
            !end.is_empty() && end.chars().all(|ch| ch.is_ascii_digit()) && parts.next().is_none()
        }
    }
}

fn normalize_pages_param(pages: &Value) -> CoreResult<Option<String>> {
    match pages {
        Value::String(value) => {
            let normalized = value
                .split(',')
                .map(str::trim)
                .collect::<Vec<_>>()
                .join(",");
            if normalized.split(',').all(pages_token_is_valid) {
                Ok(Some(normalized))
            } else {
                Err(CoreError::InvalidRequest(
                    "Invalid `pages` string for Azure Document Intelligence. Expected format like '1-3,5,7-9'."
                        .to_string(),
                ))
            }
        }
        Value::Array(values) => {
            if values.is_empty() {
                return Ok(None);
            }
            if values.iter().all(Value::is_i64) {
                let mut pages = BTreeSet::new();
                for value in values {
                    let page = value.as_i64().expect("checked is_i64");
                    if page < 0 {
                        return Err(CoreError::InvalidRequest(
                            "`pages` integers must be >= 0 (Mistral 0-based indices)".to_string(),
                        ));
                    }
                    pages.insert(page + 1);
                }
                return Ok(Some(
                    pages
                        .into_iter()
                        .map(|page| page.to_string())
                        .collect::<Vec<_>>()
                        .join(","),
                ));
            }
            if values.iter().all(Value::is_string) {
                let normalized = values
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .collect::<Vec<_>>()
                    .join(",");
                if normalized.split(',').all(pages_token_is_valid) {
                    return Ok(Some(normalized));
                }
                return Err(CoreError::InvalidRequest(
                    "Invalid `pages` list for Azure Document Intelligence. Expected tokens like '1' or '3-5'."
                        .to_string(),
                ));
            }
            Err(CoreError::InvalidRequest(
                "`pages` must be a list[int] (0-based, Mistral-style) or a string like '1-3,5,7-9'."
                    .to_string(),
            ))
        }
        _ => Err(CoreError::InvalidRequest(
            "`pages` must be a list[int] (0-based, Mistral-style) or a string like '1-3,5,7-9'."
                .to_string(),
        )),
    }
}

fn feature_token_is_valid(token: &str) -> bool {
    token
        .chars()
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic())
        && token.chars().all(|ch| ch.is_ascii_alphanumeric())
}

fn normalize_features_param(features: &Value) -> CoreResult<Option<String>> {
    let invalid = || {
        CoreError::InvalidRequest(
            "Invalid `features` for Azure Document Intelligence. Expected a list of feature names or a comma-separated string like 'keyValuePairs' or 'keyValuePairs,languages'."
                .to_string(),
        )
    };
    let tokens: Vec<String> = match features {
        Value::String(value) => value
            .split(',')
            .map(|token| token.trim().to_string())
            .collect(),
        Value::Array(values) => {
            if values.is_empty() {
                return Ok(None);
            }
            if !values.iter().all(Value::is_string) {
                return Err(invalid());
            }
            values
                .iter()
                .filter_map(Value::as_str)
                .map(|token| token.trim().to_string())
                .collect()
        }
        _ => return Err(invalid()),
    };
    if tokens.iter().all(|token| feature_token_is_valid(token)) {
        Ok(Some(tokens.join(",")))
    } else {
        Err(invalid())
    }
}

pub fn complete_document_intelligence_url(
    api_base: Option<&str>,
    model: &str,
    optional_params: &Map<String, Value>,
    env_lookup: &dyn Fn(&str) -> Option<String>,
) -> CoreResult<String> {
    let endpoint = resolve_document_intelligence_endpoint(api_base, env_lookup)?;
    let mut url = format!(
        "{}/documentintelligence/documentModels/{}:analyze?api-version={}",
        endpoint.trim_end_matches('/'),
        encode_model_id(model),
        AZURE_DOCUMENT_INTELLIGENCE_API_VERSION
    );

    if let Some(pages) = optional_params.get("pages") {
        if let Some(normalized) = normalize_pages_param(pages)? {
            url.push_str("&pages=");
            url.push_str(&normalized);
        }
    }

    if let Some(features) = optional_params.get("features") {
        if let Some(normalized) = normalize_features_param(features)? {
            url.push_str("&features=");
            url.push_str(&normalized);
        }
    }

    Ok(url)
}

fn document_url_from_mistral_document(document: &Value) -> CoreResult<&str> {
    let object = document.as_object().ok_or_else(|| CoreError::InvalidType {
        expected: "object",
        actual: json_type_name(document),
    })?;
    let doc_type = object
        .get("type")
        .and_then(Value::as_str)
        .ok_or(CoreError::MissingField("document.type"))?;
    let field_name = match doc_type {
        "document_url" => "document_url",
        "image_url" => "image_url",
        _ => {
            return Err(CoreError::InvalidRequest(
                "Invalid document type. Must be 'document_url' or 'image_url'".to_string(),
            ))
        }
    };
    object
        .get(field_name)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or(CoreError::MissingField(field_name))
}

fn extract_base64_from_data_uri(data_uri: &str) -> &str {
    data_uri
        .split_once(',')
        .map(|(_, data)| data)
        .unwrap_or(data_uri)
}

fn page_markdown(page: &AzureAnalyzePage) -> String {
    page.lines
        .iter()
        .filter_map(|line| line.content.as_deref())
        .collect::<Vec<_>>()
        .join("\n")
}

fn page_dimensions(page: &AzureAnalyzePage) -> Value {
    let width = page.width.unwrap_or(8.5);
    let height = page.height.unwrap_or(11.0);
    let unit = page.unit.as_deref().unwrap_or("inch");
    let (width, height) = if unit == "inch" {
        (
            (width * AZURE_DOCUMENT_INTELLIGENCE_DEFAULT_DPI as f64) as i64,
            (height * AZURE_DOCUMENT_INTELLIGENCE_DEFAULT_DPI as f64) as i64,
        )
    } else {
        (width as i64, height as i64)
    };
    json!({
        "width": width,
        "height": height,
        "dpi": AZURE_DOCUMENT_INTELLIGENCE_DEFAULT_DPI,
    })
}

impl OcrProviderConfig for AzureAiOcrConfig {
    fn supported_ocr_params(&self) -> &'static [&'static str] {
        MISTRAL_OCR_CONFIG.supported_ocr_params()
    }

    fn transform_ocr_request(
        &self,
        model: &str,
        document: Value,
        optional_params: Map<String, Value>,
    ) -> CoreResult<OcrRequestData> {
        MISTRAL_OCR_CONFIG.transform_ocr_request(model, document, optional_params)
    }

    fn transform_ocr_response(
        &self,
        model: &str,
        response_json: Value,
    ) -> CoreResult<OcrResponseData> {
        MISTRAL_OCR_CONFIG.transform_ocr_response(model, response_json)
    }

    fn complete_url(
        &self,
        api_base: Option<&str>,
        _model: &str,
        _optional_params: &Map<String, Value>,
        env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> CoreResult<String> {
        complete_azure_ai_url(api_base, env_lookup)
    }

    fn resolve_api_key(
        &self,
        api_key: Option<&str>,
        env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> CoreResult<String> {
        resolve_azure_ai_api_key(api_key, env_lookup)
    }

    fn requires_data_uri_document(&self) -> bool {
        true
    }
}

impl OcrProviderConfig for AzureDocumentIntelligenceOcrConfig {
    fn supported_ocr_params(&self) -> &'static [&'static str] {
        AZURE_DOCUMENT_INTELLIGENCE_SUPPORTED_OCR_PARAMS
    }

    fn transform_ocr_request(
        &self,
        _model: &str,
        document: Value,
        _optional_params: Map<String, Value>,
    ) -> CoreResult<OcrRequestData> {
        let document_url = document_url_from_mistral_document(&document)?;
        let mut data = Map::new();
        if document_url.starts_with("data:") {
            data.insert(
                "base64Source".to_string(),
                Value::String(extract_base64_from_data_uri(document_url).to_string()),
            );
        } else {
            data.insert(
                "urlSource".to_string(),
                Value::String(document_url.to_string()),
            );
        }
        Ok(OcrRequestData {
            data: Value::Object(data),
            files: None,
        })
    }

    fn transform_ocr_response(
        &self,
        model: &str,
        response_json: Value,
    ) -> CoreResult<OcrResponseData> {
        let operation: AzureAnalyzeOperation =
            serde_json::from_value(response_json).map_err(|_| {
                CoreError::InvalidResponse(
                    "Azure Document Intelligence returned a malformed response".to_string(),
                )
            })?;
        if operation.status != "succeeded" {
            return Err(CoreError::InvalidResponse(
                "Azure Document Intelligence analysis did not succeed".to_string(),
            ));
        }

        let analyze_result = operation.analyze_result.unwrap_or_default();
        let pages = analyze_result
            .pages
            .iter()
            .map(|page| {
                let page_number = page.page_number.unwrap_or(1);
                json!({
                    "index": page_number - 1,
                    "markdown": page_markdown(page),
                    "dimensions": page_dimensions(page),
                })
            })
            .collect::<Vec<_>>();

        Ok(OcrResponseData {
            usage_info: Some(json!({
                "pages_processed": pages.len(),
                "doc_size_bytes": null,
            })),
            pages,
            model: model.to_string(),
            document_annotation: None,
            object: "ocr".to_string(),
            azure_document_intelligence: Some(AzureDocumentIntelligenceExtras {
                content: analyze_result.content,
                tables: analyze_result.tables,
                key_value_pairs: analyze_result.key_value_pairs,
            }),
        })
    }

    fn complete_url(
        &self,
        api_base: Option<&str>,
        model: &str,
        optional_params: &Map<String, Value>,
        env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> CoreResult<String> {
        complete_document_intelligence_url(api_base, model, optional_params, env_lookup)
    }

    fn resolve_api_key(
        &self,
        api_key: Option<&str>,
        env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> CoreResult<String> {
        resolve_document_intelligence_api_key(api_key, env_lookup)
    }

    fn auth_strategy(&self) -> OcrAuthStrategy {
        OcrAuthStrategy::Header("Ocp-Apim-Subscription-Key")
    }

    fn response_handling(&self) -> OcrResponseHandling {
        OcrResponseHandling::AzureDocumentIntelligencePoll
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn azure_ai_reuses_mistral_body_transform() {
        let body = AZURE_AI_OCR_CONFIG
            .transform_ocr_request(
                "pixtral-12b-2409",
                json!({"type": "document_url", "document_url": "data:application/pdf;base64,abc"}),
                serde_json::Map::from_iter([("include_image_base64".to_string(), json!(true))]),
            )
            .expect("request transforms")
            .data;

        assert_eq!(body["model"], "pixtral-12b-2409");
        assert_eq!(body["include_image_base64"], true);
        assert_eq!(
            body["document"]["document_url"],
            "data:application/pdf;base64,abc"
        );
    }

    #[test]
    fn document_intelligence_url_normalizes_zero_based_pages() {
        let params = serde_json::Map::from_iter([("pages".to_string(), json!([2, 0, 2]))]);
        let url = complete_document_intelligence_url(
            Some("https://example.cognitiveservices.azure.com/"),
            "azure_ai/doc-intelligence/prebuilt-layout",
            &params,
            &|_| None,
        )
        .expect("url builds");

        assert_eq!(
            url,
            "https://example.cognitiveservices.azure.com/documentintelligence/documentModels/prebuilt-layout:analyze?api-version=2024-11-30&pages=1,3"
        );
    }

    #[test]
    fn document_intelligence_request_uses_base64_source_for_data_uri() {
        let body = AZURE_DOCUMENT_INTELLIGENCE_OCR_CONFIG
            .transform_ocr_request(
                "prebuilt-read",
                json!({"type": "document_url", "document_url": "data:application/pdf;base64,abc123"}),
                Map::new(),
            )
            .expect("request transforms")
            .data;

        assert_eq!(body, json!({"base64Source": "abc123"}));
    }

    #[test]
    fn document_intelligence_url_normalizes_single_zero_based_page() {
        let params = serde_json::Map::from_iter([("pages".to_string(), json!([0]))]);
        let url = complete_document_intelligence_url(
            Some("https://example.cognitiveservices.azure.com"),
            "azure_ai/doc-intelligence/prebuilt-read",
            &params,
            &|_| None,
        )
        .expect("url builds");

        assert!(url.ends_with("&pages=1"), "{url}");
    }

    #[test]
    fn document_intelligence_url_rejects_negative_pages() {
        let params = serde_json::Map::from_iter([("pages".to_string(), json!([0, -1]))]);
        let error = complete_document_intelligence_url(
            Some("https://example.cognitiveservices.azure.com"),
            "prebuilt-read",
            &params,
            &|_| None,
        )
        .expect_err("negative page rejected");

        assert!(matches!(error, CoreError::InvalidRequest(message) if message.contains(">= 0")));
    }

    #[test]
    fn document_intelligence_url_rejects_malformed_pages() {
        let params = serde_json::Map::from_iter([("pages".to_string(), json!("1-,foo"))]);
        let error = complete_document_intelligence_url(
            Some("https://example.cognitiveservices.azure.com"),
            "prebuilt-read",
            &params,
            &|_| None,
        )
        .expect_err("malformed page string rejected");

        assert!(matches!(error, CoreError::InvalidRequest(_)));
    }

    #[test]
    fn document_intelligence_url_appends_features() {
        let params = serde_json::Map::from_iter([
            ("pages".to_string(), json!([0])),
            (
                "features".to_string(),
                json!(["keyValuePairs", "languages"]),
            ),
        ]);
        let url = complete_document_intelligence_url(
            Some("https://example.cognitiveservices.azure.com"),
            "prebuilt-layout",
            &params,
            &|_| None,
        )
        .expect("url builds");

        assert!(
            url.ends_with("&pages=1&features=keyValuePairs,languages"),
            "{url}"
        );
    }

    #[test]
    fn document_intelligence_url_rejects_malformed_features() {
        let params = serde_json::Map::from_iter([("features".to_string(), json!(["bad name!"]))]);
        let error = complete_document_intelligence_url(
            Some("https://example.cognitiveservices.azure.com"),
            "prebuilt-layout",
            &params,
            &|_| None,
        )
        .expect_err("malformed feature rejected");

        assert!(matches!(error, CoreError::InvalidRequest(_)));
    }

    #[test]
    fn document_intelligence_features_are_supported_param() {
        assert!(AZURE_DOCUMENT_INTELLIGENCE_OCR_CONFIG
            .supported_ocr_params()
            .contains(&"features"));
    }

    #[test]
    fn document_intelligence_response_normalizes_pages() {
        let response = AZURE_DOCUMENT_INTELLIGENCE_OCR_CONFIG
            .transform_ocr_response(
                "prebuilt-layout",
                json!({
                    "status": "succeeded",
                    "analyzeResult": {
                        "pages": [{
                            "pageNumber": 2,
                            "width": 8.5,
                            "height": 11,
                            "unit": "inch",
                            "lines": [{"content": "hello"}, {"content": "world"}]
                        }]
                    }
                }),
            )
            .expect("response transforms");

        assert_eq!(response.pages[0]["index"], 1);
        assert_eq!(response.pages[0]["markdown"], "hello\nworld");
        assert_eq!(response.pages[0]["dimensions"]["width"], 816);
        assert_eq!(
            response.usage_info,
            Some(json!({"pages_processed": 1, "doc_size_bytes": null}))
        );
    }

    #[test]
    fn document_intelligence_response_preserves_content_tables_and_key_value_pairs() {
        let response = AZURE_DOCUMENT_INTELLIGENCE_OCR_CONFIG
            .transform_ocr_response(
                "prebuilt-layout",
                json!({
                    "status": "succeeded",
                    "analyzeResult": {
                        "content": "full document text",
                        "pages": [{"pageNumber": 1, "lines": [{"content": "hi"}]}],
                        "tables": [{"rowCount": 2, "columnCount": 3}],
                        "keyValuePairs": [{"key": {"content": "Name"}, "value": {"content": "Ada"}}]
                    }
                }),
            )
            .expect("response transforms");

        let extras = response
            .azure_document_intelligence
            .clone()
            .expect("azure extras present");
        assert_eq!(extras.content, Some("full document text".to_string()));
        let tables = extras.tables.expect("tables present");
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0].row_count, 2);
        assert_eq!(tables[0].column_count, 3);
        let pairs = extras.key_value_pairs.expect("key value pairs present");
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].key.content, "Name");
        assert_eq!(
            pairs[0].value.as_ref().map(|value| value.content.as_str()),
            Some("Ada")
        );

        let serialized = response.into_json();
        assert_eq!(serialized["content"], "full document text");
        assert_eq!(serialized["tables"][0]["rowCount"], 2);
        assert_eq!(serialized["tables"][0]["columnCount"], 3);
        assert_eq!(serialized["keyValuePairs"][0]["key"]["content"], "Name");
        assert_eq!(serialized["keyValuePairs"][0]["value"]["content"], "Ada");
    }

    #[test]
    fn document_intelligence_response_preserves_unmodeled_table_and_kvp_fields() {
        let response = AZURE_DOCUMENT_INTELLIGENCE_OCR_CONFIG
            .transform_ocr_response(
                "prebuilt-layout",
                json!({
                    "status": "succeeded",
                    "analyzeResult": {
                        "pages": [],
                        "tables": [{
                            "rowCount": 2,
                            "columnCount": 3,
                            "cells": [{"rowIndex": 0, "content": "H"}],
                            "spans": [{"offset": 0, "length": 4}]
                        }],
                        "keyValuePairs": [{
                            "key": {"content": "Name", "boundingRegions": [{"pageNumber": 1}]},
                            "value": {"content": "Ada"},
                            "confidence": 0.9
                        }]
                    }
                }),
            )
            .expect("response transforms");

        let serialized = response.into_json();
        assert_eq!(serialized["tables"][0]["cells"][0]["content"], "H");
        assert_eq!(serialized["tables"][0]["spans"][0]["length"], 4);
        assert_eq!(
            serialized["keyValuePairs"][0]["key"]["boundingRegions"][0]["pageNumber"],
            1
        );
        assert_eq!(serialized["keyValuePairs"][0]["confidence"], 0.9);
    }

    #[test]
    fn document_intelligence_response_rejects_malformed_table_item_types() {
        let scalar_table_error = AZURE_DOCUMENT_INTELLIGENCE_OCR_CONFIG
            .transform_ocr_response(
                "prebuilt-layout",
                json!({
                    "status": "succeeded",
                    "analyzeResult": {"pages": [], "tables": [12345]}
                }),
            )
            .expect_err("scalar table item rejected");
        assert!(matches!(scalar_table_error, CoreError::InvalidResponse(_)));

        let wrong_field_type_error = AZURE_DOCUMENT_INTELLIGENCE_OCR_CONFIG
            .transform_ocr_response(
                "prebuilt-layout",
                json!({
                    "status": "succeeded",
                    "analyzeResult": {"pages": [], "tables": [{"rowCount": "two", "columnCount": 3}]}
                }),
            )
            .expect_err("non-integer rowCount rejected");
        assert!(matches!(
            wrong_field_type_error,
            CoreError::InvalidResponse(_)
        ));

        let kvp_error = AZURE_DOCUMENT_INTELLIGENCE_OCR_CONFIG
            .transform_ocr_response(
                "prebuilt-layout",
                json!({
                    "status": "succeeded",
                    "analyzeResult": {"pages": [], "keyValuePairs": [{"key": {"content": 7}}]}
                }),
            )
            .expect_err("non-string key content rejected");
        assert!(matches!(kvp_error, CoreError::InvalidResponse(_)));
    }

    #[test]
    fn document_intelligence_response_omits_absent_azure_fields() {
        let response = AZURE_DOCUMENT_INTELLIGENCE_OCR_CONFIG
            .transform_ocr_response(
                "prebuilt-read",
                json!({
                    "status": "succeeded",
                    "analyzeResult": {
                        "pages": [{"pageNumber": 1, "lines": [{"content": "hi"}]}]
                    }
                }),
            )
            .expect("response transforms");

        let extras = response
            .azure_document_intelligence
            .clone()
            .expect("azure extras present");
        assert_eq!(extras.content, None);
        assert_eq!(extras.tables, None);
        assert_eq!(extras.key_value_pairs, None);

        let serialized = response.into_json();
        let object = serialized.as_object().expect("object");
        assert!(!object.contains_key("content"));
        assert!(!object.contains_key("tables"));
        assert!(!object.contains_key("keyValuePairs"));
    }

    #[test]
    fn document_intelligence_response_rejects_wrong_typed_extras() {
        let content_error = AZURE_DOCUMENT_INTELLIGENCE_OCR_CONFIG
            .transform_ocr_response(
                "prebuilt-layout",
                json!({
                    "status": "succeeded",
                    "analyzeResult": {"content": 42, "pages": []}
                }),
            )
            .expect_err("non-string content rejected");
        assert!(matches!(content_error, CoreError::InvalidResponse(_)));

        let tables_error = AZURE_DOCUMENT_INTELLIGENCE_OCR_CONFIG
            .transform_ocr_response(
                "prebuilt-layout",
                json!({
                    "status": "succeeded",
                    "analyzeResult": {"tables": {"rowCount": 2}, "pages": []}
                }),
            )
            .expect_err("non-array tables rejected");
        assert!(matches!(tables_error, CoreError::InvalidResponse(_)));
    }

    #[test]
    fn document_intelligence_malformed_response_error_omits_provider_values() {
        let error = AZURE_DOCUMENT_INTELLIGENCE_OCR_CONFIG
            .transform_ocr_response(
                "prebuilt-layout",
                json!({
                    "status": "succeeded",
                    "analyzeResult": {"content": "s3cr3t-provider-token", "tables": 12345}
                }),
            )
            .expect_err("malformed provider response rejected");
        let CoreError::InvalidResponse(message) = error else {
            panic!("expected InvalidResponse");
        };
        assert!(!message.contains("s3cr3t-provider-token"), "{message}");
        assert!(!message.contains("12345"), "{message}");
    }

    #[test]
    fn document_intelligence_invalid_document_type_error_omits_caller_value() {
        let error = AZURE_DOCUMENT_INTELLIGENCE_OCR_CONFIG
            .transform_ocr_request(
                "prebuilt-layout",
                json!({"type": "secret_caller_marker_value", "document_url": "x"}),
                Map::new(),
            )
            .expect_err("invalid document type rejected");
        let CoreError::InvalidRequest(message) = error else {
            panic!("expected InvalidRequest");
        };
        assert!(!message.contains("secret_caller_marker_value"), "{message}");
    }

    #[test]
    fn document_intelligence_invalid_features_error_omits_caller_input() {
        let params = serde_json::Map::from_iter([(
            "features".to_string(),
            json!(["sensitiveCallerToken!"]),
        )]);
        let error = complete_document_intelligence_url(
            Some("https://example.cognitiveservices.azure.com"),
            "prebuilt-layout",
            &params,
            &|_| None,
        )
        .expect_err("malformed feature rejected");

        let CoreError::InvalidRequest(message) = error else {
            panic!("expected InvalidRequest");
        };
        assert!(!message.contains("sensitiveCallerToken"), "{message}");
    }

    #[test]
    fn document_intelligence_malformed_pages_error_omits_caller_input() {
        let secret_marker = "1-,c2VjcmV0LWJhc2U2NA==?token=s3cr3t";
        let string_params =
            serde_json::Map::from_iter([("pages".to_string(), json!(secret_marker))]);
        let string_error = complete_document_intelligence_url(
            Some("https://example.cognitiveservices.azure.com"),
            "prebuilt-layout",
            &string_params,
            &|_| None,
        )
        .expect_err("malformed page string rejected");
        let CoreError::InvalidRequest(string_message) = string_error else {
            panic!("expected InvalidRequest");
        };
        assert!(!string_message.contains(secret_marker), "{string_message}");
        assert!(!string_message.contains("s3cr3t"), "{string_message}");
        assert!(!string_message.contains("c2VjcmV0"), "{string_message}");

        let list_params =
            serde_json::Map::from_iter([("pages".to_string(), json!([secret_marker]))]);
        let list_error = complete_document_intelligence_url(
            Some("https://example.cognitiveservices.azure.com"),
            "prebuilt-layout",
            &list_params,
            &|_| None,
        )
        .expect_err("malformed page list rejected");
        let CoreError::InvalidRequest(list_message) = list_error else {
            panic!("expected InvalidRequest");
        };
        assert!(!list_message.contains(secret_marker), "{list_message}");
        assert!(!list_message.contains("s3cr3t"), "{list_message}");
        assert!(!list_message.contains("c2VjcmV0"), "{list_message}");
    }
}
