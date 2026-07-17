use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OcrRequestData {
    pub data: Value,
    pub files: Option<Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OcrResponseData {
    pub pages: Vec<Value>,
    pub model: String,
    pub document_annotation: Option<Value>,
    pub usage_info: Option<Value>,
    pub object: String,
    pub azure_document_intelligence: Option<AzureDocumentIntelligenceExtras>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AzureDocumentIntelligenceExtras {
    pub content: Option<String>,
    pub tables: Option<Vec<AzureTable>>,
    pub key_value_pairs: Option<Vec<AzureKeyValuePair>>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AzureTable {
    #[serde(rename = "rowCount")]
    pub row_count: i64,
    #[serde(rename = "columnCount")]
    pub column_count: i64,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AzureKeyValueElement {
    pub content: String,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AzureKeyValuePair {
    pub key: AzureKeyValueElement,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<AzureKeyValueElement>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl AzureDocumentIntelligenceExtras {
    fn into_json_entries(self) -> impl Iterator<Item = (String, Value)> {
        [
            self.content
                .map(|content| ("content".to_string(), Value::String(content))),
            self.tables.map(|tables| {
                (
                    "tables".to_string(),
                    Value::Array(
                        tables
                            .into_iter()
                            .filter_map(|table| serde_json::to_value(table).ok())
                            .collect(),
                    ),
                )
            }),
            self.key_value_pairs.map(|pairs| {
                (
                    "keyValuePairs".to_string(),
                    Value::Array(
                        pairs
                            .into_iter()
                            .filter_map(|pair| serde_json::to_value(pair).ok())
                            .collect(),
                    ),
                )
            }),
        ]
        .into_iter()
        .flatten()
    }
}

impl OcrResponseData {
    pub fn into_json(self) -> Value {
        let base = [
            ("pages".to_string(), Value::Array(self.pages)),
            ("model".to_string(), Value::String(self.model)),
            (
                "document_annotation".to_string(),
                self.document_annotation.unwrap_or(Value::Null),
            ),
            (
                "usage_info".to_string(),
                self.usage_info.unwrap_or(Value::Null),
            ),
            ("object".to_string(), Value::String(self.object)),
        ];
        let extras = self
            .azure_document_intelligence
            .into_iter()
            .flat_map(AzureDocumentIntelligenceExtras::into_json_entries);
        Value::Object(base.into_iter().chain(extras).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn into_json_omits_absent_extras_but_keeps_base_null_fields() {
        let response = OcrResponseData {
            pages: vec![json!({"index": 0})],
            model: "prebuilt-read".to_string(),
            document_annotation: None,
            usage_info: None,
            object: "ocr".to_string(),
            azure_document_intelligence: None,
        };

        let value = response.into_json();
        let object = value.as_object().expect("object");
        assert_eq!(object.get("document_annotation"), Some(&Value::Null));
        assert_eq!(object.get("usage_info"), Some(&Value::Null));
        assert!(!object.contains_key("content"));
        assert!(!object.contains_key("tables"));
        assert!(!object.contains_key("keyValuePairs"));
    }

    #[test]
    fn into_json_omits_absent_azure_extras_when_struct_present_but_empty() {
        let response = OcrResponseData {
            pages: vec![],
            model: "prebuilt-read".to_string(),
            document_annotation: None,
            usage_info: None,
            object: "ocr".to_string(),
            azure_document_intelligence: Some(AzureDocumentIntelligenceExtras {
                content: None,
                tables: None,
                key_value_pairs: None,
            }),
        };

        let value = response.into_json();
        let object = value.as_object().expect("object");
        assert!(!object.contains_key("content"));
        assert!(!object.contains_key("tables"));
        assert!(!object.contains_key("keyValuePairs"));
    }

    #[test]
    fn into_json_includes_present_extras() {
        let response = OcrResponseData {
            pages: vec![],
            model: "prebuilt-layout".to_string(),
            document_annotation: None,
            usage_info: None,
            object: "ocr".to_string(),
            azure_document_intelligence: Some(AzureDocumentIntelligenceExtras {
                content: Some("full text".to_string()),
                tables: Some(vec![AzureTable {
                    row_count: 1,
                    column_count: 2,
                    extra: Map::new(),
                }]),
                key_value_pairs: Some(vec![AzureKeyValuePair {
                    key: AzureKeyValueElement {
                        content: "k".to_string(),
                        extra: Map::new(),
                    },
                    value: None,
                    extra: Map::new(),
                }]),
            }),
        };

        let value = response.into_json();
        assert_eq!(value["content"], "full text");
        assert_eq!(value["tables"][0]["rowCount"], 1);
        assert_eq!(value["tables"][0]["columnCount"], 2);
        assert_eq!(value["keyValuePairs"][0]["key"]["content"], "k");
    }
}
