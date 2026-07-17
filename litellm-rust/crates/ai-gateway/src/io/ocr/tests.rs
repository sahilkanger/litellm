use super::*;
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

async fn read_http_headers(socket: &mut TcpStream) -> String {
    let mut request = Vec::new();
    let mut buffer = [0_u8; 1024];
    loop {
        let n = socket.read(&mut buffer).await.expect("reads request");
        if n == 0 {
            break;
        }
        request.extend_from_slice(&buffer[..n]);
        if request.windows(4).any(|window| window == b"\r\n\r\n") {
            break;
        }
    }
    String::from_utf8(request).expect("request is utf8")
}

async fn serve_http(
    listener: &TcpListener,
    status_line: &str,
    extra_headers: &str,
    body: &str,
) -> String {
    let (mut socket, _) = listener.accept().await.expect("accepts request");
    let request = read_http_headers(&mut socket).await;
    let response = format!(
            "HTTP/1.1 {status_line}\r\n{extra_headers}content-length: {}\r\nconnection: close\r\n\r\n{}",
            body.len(),
            body
        );
    socket
        .write_all(response.as_bytes())
        .await
        .expect("writes response");
    request
}

#[tokio::test]
async fn document_intelligence_normalizes_zero_based_pages_in_analyze_url() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("test listener binds");
    let addr = listener.local_addr().expect("listener has local addr");
    let operation_url = format!("http://{addr}/operations/1");

    let server = tokio::spawn(async move {
        let analyze_request = serve_http(
            &listener,
            "202 Accepted",
            &format!("operation-location: {operation_url}\r\n"),
            "",
        )
        .await;
        serve_http(
                &listener,
                "200 OK",
                "content-type: application/json\r\n",
                r#"{"status":"succeeded","analyzeResult":{"pages":[{"pageNumber":1,"lines":[{"content":"ok"}]}]}}"#,
            )
            .await;
        analyze_request
    });

    let optional_params = json!({"pages": [2, 0, 2]})
        .as_object()
        .expect("object params")
        .clone();

    ocr(OcrRequest {
            model: "prebuilt-layout",
            document: json!({"type": "document_url", "document_url": "data:application/pdf;base64,YWJj"}),
            api_key: Some("di-key"),
            api_base: Some(&format!("http://{addr}")),
            custom_llm_provider: "azure_ai/doc-intelligence",
            extra_headers: None,
            optional_params,
            timeout: Some(Duration::from_secs(5)),
        })
        .await
        .expect("document intelligence request succeeds");

    let analyze_request = server.await.expect("server task completes");
    let request_line = analyze_request.lines().next().unwrap_or_default();
    assert!(
        request_line.contains("pages=1,3") || request_line.contains("pages=1%2C3"),
        "{request_line}"
    );
}

#[tokio::test]
async fn document_intelligence_preserves_content_tables_and_key_value_pairs() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("test listener binds");
    let addr = listener.local_addr().expect("listener has local addr");
    let operation_url = format!("http://{addr}/operations/1");

    tokio::spawn(async move {
        serve_http(
            &listener,
            "202 Accepted",
            &format!("operation-location: {operation_url}\r\n"),
            "",
        )
        .await;
        serve_http(
                &listener,
                "200 OK",
                "content-type: application/json\r\n",
                r#"{"status":"succeeded","analyzeResult":{"content":"full text","pages":[{"pageNumber":1,"lines":[{"content":"ok"}]}],"tables":[{"rowCount":1,"columnCount":2}],"keyValuePairs":[{"key":{"content":"k"},"value":{"content":"v"}}]}}"#,
            )
            .await;
    });

    let response = ocr(OcrRequest {
            model: "prebuilt-layout",
            document: json!({"type": "document_url", "document_url": "data:application/pdf;base64,YWJj"}),
            api_key: Some("di-key"),
            api_base: Some(&format!("http://{addr}")),
            custom_llm_provider: "azure_ai/doc-intelligence",
            extra_headers: None,
            optional_params: Map::new(),
            timeout: Some(Duration::from_secs(5)),
        })
        .await
        .expect("document intelligence request succeeds");

    assert_eq!(response["content"], "full text");
    assert_eq!(response["tables"][0]["rowCount"], 1);
    assert_eq!(response["keyValuePairs"][0]["value"]["content"], "v");
}

#[tokio::test]
async fn document_intelligence_polls_until_succeeded() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("test listener binds");
    let addr = listener.local_addr().expect("listener has local addr");
    let operation_url = format!("http://{addr}/operations/1");

    tokio::spawn(async move {
        serve_http(
            &listener,
            "202 Accepted",
            &format!("operation-location: {operation_url}\r\n"),
            "",
        )
        .await;
        serve_http(
            &listener,
            "200 OK",
            "content-type: application/json\r\nretry-after: 0\r\n",
            r#"{"status":"running"}"#,
        )
        .await;
        serve_http(
                &listener,
                "200 OK",
                "content-type: application/json\r\n",
                r#"{"status":"succeeded","analyzeResult":{"pages":[{"pageNumber":1,"lines":[{"content":"done"}]}]}}"#,
            )
            .await;
    });

    let response = ocr(OcrRequest {
            model: "prebuilt-read",
            document: json!({"type": "document_url", "document_url": "data:application/pdf;base64,YWJj"}),
            api_key: Some("di-key"),
            api_base: Some(&format!("http://{addr}")),
            custom_llm_provider: "azure_ai/doc-intelligence",
            extra_headers: None,
            optional_params: Map::new(),
            timeout: Some(Duration::from_secs(5)),
        })
        .await
        .expect("delayed completion succeeds");

    assert_eq!(response["pages"][0]["markdown"], "done");
}

#[tokio::test]
async fn document_intelligence_polling_times_out_when_never_succeeds() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("test listener binds");
    let addr = listener.local_addr().expect("listener has local addr");
    let operation_url = format!("http://{addr}/operations/1");

    let server = tokio::spawn(async move {
        serve_http(
            &listener,
            "202 Accepted",
            &format!("operation-location: {operation_url}\r\n"),
            "",
        )
        .await;
        loop {
            serve_http(
                &listener,
                "200 OK",
                "content-type: application/json\r\nretry-after: 0\r\n",
                r#"{"status":"running"}"#,
            )
            .await;
        }
    });

    let error = ocr(OcrRequest {
            model: "prebuilt-read",
            document: json!({"type": "document_url", "document_url": "data:application/pdf;base64,YWJj"}),
            api_key: Some("di-key"),
            api_base: Some(&format!("http://{addr}")),
            custom_llm_provider: "azure_ai/doc-intelligence",
            extra_headers: None,
            optional_params: Map::new(),
            timeout: Some(Duration::from_secs(1)),
        })
        .await
        .expect_err("endless polling times out");

    server.abort();
    assert_eq!(error, CoreError::Timeout, "{error:?}");
}

#[tokio::test]
async fn document_intelligence_deadline_covers_slow_initial_post() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("test listener binds");
    let addr = listener.local_addr().expect("listener has local addr");
    let operation_url = format!("http://{addr}/operations/1");

    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.expect("accepts analyze request");
        read_http_headers(&mut socket).await;
        tokio::time::sleep(Duration::from_millis(400)).await;
        let response = format!(
            "HTTP/1.1 202 Accepted\r\noperation-location: {operation_url}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
        );
        socket
            .write_all(response.as_bytes())
            .await
            .expect("writes analyze response");
        loop {
            serve_http(
                &listener,
                "200 OK",
                "content-type: application/json\r\nretry-after: 0\r\n",
                r#"{"status":"running"}"#,
            )
            .await;
        }
    });

    let started = Instant::now();
    let error = ocr(OcrRequest {
            model: "prebuilt-read",
            document: json!({"type": "document_url", "document_url": "data:application/pdf;base64,YWJj"}),
            api_key: Some("di-key"),
            api_base: Some(&format!("http://{addr}")),
            custom_llm_provider: "azure_ai/doc-intelligence",
            extra_headers: None,
            optional_params: Map::new(),
            timeout: Some(Duration::from_millis(500)),
        })
        .await
        .expect_err("slow POST consumes the shared deadline");
    let elapsed = started.elapsed();

    server.abort();
    assert_eq!(error, CoreError::Timeout, "{error:?}");
    assert!(
        elapsed < Duration::from_millis(900),
        "deadline restarted after POST: {elapsed:?}"
    );
}

#[tokio::test]
async fn document_intelligence_rejects_foreign_origin_operation_location() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("test listener binds");
    let addr = listener.local_addr().expect("listener has local addr");

    tokio::spawn(async move {
        serve_http(
            &listener,
            "202 Accepted",
            "operation-location: https://169.254.169.254/operations/1\r\n",
            "",
        )
        .await;
    });

    let error = ocr(OcrRequest {
            model: "prebuilt-read",
            document: json!({"type": "document_url", "document_url": "data:application/pdf;base64,YWJj"}),
            api_key: Some("di-key"),
            api_base: Some(&format!("http://{addr}")),
            custom_llm_provider: "azure_ai/doc-intelligence",
            extra_headers: None,
            optional_params: Map::new(),
            timeout: Some(Duration::from_secs(5)),
        })
        .await
        .expect_err("foreign-origin operation-location rejected");

    assert!(
        matches!(&error, CoreError::InvalidRequest(message) if message.contains("cross-origin")),
        "{error:?}"
    );
}

#[tokio::test]
async fn document_intelligence_preserves_provider_error_status() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("test listener binds");
    let addr = listener.local_addr().expect("listener has local addr");

    tokio::spawn(async move {
        serve_http(
            &listener,
            "404 Not Found",
            "content-type: application/json\r\n",
            r#"{"error":{"code":"NotFound","message":"model not found"}}"#,
        )
        .await;
    });

    let error = ocr(OcrRequest {
            model: "prebuilt-read",
            document: json!({"type": "document_url", "document_url": "data:application/pdf;base64,YWJj"}),
            api_key: Some("di-key"),
            api_base: Some(&format!("http://{addr}")),
            custom_llm_provider: "azure_ai/doc-intelligence",
            extra_headers: None,
            optional_params: Map::new(),
            timeout: Some(Duration::from_secs(5)),
        })
        .await
        .expect_err("provider 404 preserved");

    assert!(
        matches!(error, CoreError::Http { status: 404, .. }),
        "{error:?}"
    );
}

#[test]
fn truncate_error_body_passes_short_strings_through() {
    let body = "Unauthorized";
    assert_eq!(truncate_error_body(body), "Unauthorized");
}

#[test]
fn truncate_error_body_caps_long_payloads() {
    let body = "x".repeat(306);
    let truncated = truncate_error_body(&body);

    assert!(truncated.ends_with("... (truncated)"));
    let prefix_chars = truncated
        .strip_suffix("... (truncated)")
        .expect("truncated marker present")
        .chars()
        .count();
    assert_eq!(prefix_chars, 256);
}

#[test]
fn truncate_error_body_does_not_split_multibyte_chars() {
    let body = "é".repeat(266);
    let truncated = truncate_error_body(&body);
    assert!(truncated.is_char_boundary(truncated.len()));
}

#[test]
fn ocr_dispatch_supports_migrated_providers() {
    assert!(ocr_provider_config("mistral", "mistral-ocr-latest").is_some());
    assert!(ocr_provider_config("azure_ai", "pixtral-12b-2409")
        .expect("azure ai config resolves")
        .requires_data_uri_document());
    assert_eq!(
        ocr_provider_config("azure_ai", "doc-intelligence/prebuilt-read")
            .expect("document intelligence config resolves")
            .response_handling(),
        OcrResponseHandling::AzureDocumentIntelligencePoll
    );
    assert!(ocr_provider_config("vertex_ai", "deepseek-ocr-maas")
        .expect("vertex deepseek config resolves")
        .supported_ocr_params()
        .contains(&"temperature"));
    assert!(ocr_provider_config("reducto", "parse-v3").is_some());
    assert!(ocr_provider_config("reducto", "parse-legacy").is_some());
    assert!(ocr_provider_config("openai", "gpt-4o").is_none());
}

#[test]
fn string_headers_accepts_string_values() {
    let headers = json!({
        "x-trace-id": "trace-1"
    })
    .as_object()
    .unwrap()
    .clone();

    assert_eq!(
        string_headers(Some(headers)).expect("string headers accepted"),
        vec![("x-trace-id".to_string(), "trace-1".to_string())]
    );
}

#[test]
fn auth_header_detection_is_case_insensitive() {
    let headers = vec![
        ("x-trace-id".to_string(), "trace-1".to_string()),
        ("authorization".to_string(), "Bearer sk-test".to_string()),
    ];

    assert!(has_header(&headers, "authorization"));

    let headers = vec![("Authorization".to_string(), "Bearer sk-test".to_string())];
    assert!(has_header(&headers, "authorization"));

    let headers = vec![("x-trace-id".to_string(), "trace-1".to_string())];
    assert!(!has_header(&headers, "authorization"));
}

#[tokio::test]
async fn ocr_does_not_duplicate_authorization_header_when_header_is_supplied() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("test listener binds");
    let addr = listener.local_addr().expect("listener has local addr");

    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.expect("accepts one request");
        let request = read_http_headers(&mut socket).await;

        let response_body = r#"{"pages":[{"index":0,"markdown":"ok"}],"model":"mistral-ocr-latest","usage_info":{"pages_processed":1}}"#;
        let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                response_body.len(),
                response_body
            );
        socket
            .write_all(response.as_bytes())
            .await
            .expect("writes response");
        request
    });

    let mut headers = Map::new();
    headers.insert(
        "Authorization".to_string(),
        Value::String("Bearer sk-from-python".to_string()),
    );
    headers.insert(
        "x-trace-id".to_string(),
        Value::String("trace-1".to_string()),
    );

    let response = ocr(OcrRequest {
        model: "mistral-ocr-latest",
        document: json!({
            "type": "document_url",
            "document_url": "https://example.com/doc.pdf"
        }),
        api_key: Some("sk-for-rust-fallback"),
        api_base: Some(&format!("http://{addr}")),
        custom_llm_provider: "mistral",
        extra_headers: Some(headers),
        optional_params: Map::new(),
        timeout: Some(Duration::from_secs(5)),
    })
    .await
    .expect("ocr request succeeds");

    assert_eq!(response["pages"][0]["markdown"], "ok");

    let request = server.await.expect("server task completes");
    let authorization_count = request
        .lines()
        .filter(|line| line.to_ascii_lowercase().starts_with("authorization:"))
        .count();
    assert_eq!(authorization_count, 1, "{request}");
    assert!(
        request.contains("authorization: Bearer sk-from-python")
            || request.contains("Authorization: Bearer sk-from-python"),
        "{request}"
    );
}

#[tokio::test]
async fn document_intelligence_poll_uses_resolved_subscription_key() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("test listener binds");
    let addr = listener.local_addr().expect("listener has local addr");
    let operation_url = format!("http://{addr}/operations/1");

    let server = tokio::spawn(async move {
        let (mut post_socket, _) = listener.accept().await.expect("accepts post request");
        let post_request = read_http_headers(&mut post_socket).await;
        let post_response = format!(
                "HTTP/1.1 202 Accepted\r\noperation-location: {operation_url}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
            );
        post_socket
            .write_all(post_response.as_bytes())
            .await
            .expect("writes post response");

        let (mut poll_socket, _) = listener.accept().await.expect("accepts poll request");
        let poll_request = read_http_headers(&mut poll_socket).await;
        let response_body = r#"{"status":"succeeded","analyzeResult":{"pages":[{"pageNumber":1,"lines":[{"content":"ok"}]}]}}"#;
        let poll_response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                response_body.len(),
                response_body
            );
        poll_socket
            .write_all(poll_response.as_bytes())
            .await
            .expect("writes poll response");
        (post_request, poll_request)
    });

    let response = ocr(OcrRequest {
        model: "prebuilt-read",
        document: json!({
            "type": "document_url",
            "document_url": "https://example.com/doc.pdf"
        }),
        api_key: Some("di-key"),
        api_base: Some(&format!("http://{addr}")),
        custom_llm_provider: "azure_ai/doc-intelligence",
        extra_headers: None,
        optional_params: Map::new(),
        timeout: Some(Duration::from_secs(5)),
    })
    .await
    .expect("document intelligence request succeeds");

    assert_eq!(response["pages"][0]["markdown"], "ok");

    let (post_request, poll_request) = server.await.expect("server task completes");
    assert!(
        post_request
            .to_ascii_lowercase()
            .contains("ocp-apim-subscription-key: di-key"),
        "{post_request}"
    );
    assert!(
        poll_request
            .to_ascii_lowercase()
            .contains("ocp-apim-subscription-key: di-key"),
        "{poll_request}"
    );
}

#[test]
fn string_headers_rejects_non_string_values() {
    let headers = json!({
        "x-retry-count": 3
    })
    .as_object()
    .unwrap()
    .clone();

    let err = string_headers(Some(headers)).expect_err("non-string header rejected");
    assert_eq!(
        err,
        CoreError::InvalidRequest(
            "OCR extra_headers.x-retry-count must be a string, got number".to_string()
        )
    );
}

async fn respond_once(status_line: &'static str, body: String) -> String {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("test listener binds");
    let addr = listener.local_addr().expect("listener has local addr");
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.expect("accepts one request");
        let _ = read_http_headers(&mut socket).await;
        let response = format!(
                "HTTP/1.1 {status_line}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                body.len(),
                body
            );
        socket
            .write_all(response.as_bytes())
            .await
            .expect("writes response");
    });
    format!("http://{addr}")
}

async fn run_mistral_ocr(api_base: String, timeout: Duration) -> CoreResult<Value> {
    ocr(OcrRequest {
        model: "mistral-ocr-latest",
        document: json!({
            "type": "document_url",
            "document_url": "https://example.com/doc.pdf"
        }),
        api_key: Some("sk-test"),
        api_base: Some(&api_base),
        custom_llm_provider: "mistral",
        extra_headers: None,
        optional_params: Map::new(),
        timeout: Some(timeout),
    })
    .await
}

#[tokio::test]
async fn ocr_preserves_upstream_error_status() {
    for status in [
        "401 Unauthorized",
        "404 Not Found",
        "500 Internal Server Error",
    ] {
        let base = respond_once(status, r#"{"error":"nope"}"#.to_string()).await;
        let err = run_mistral_ocr(base, Duration::from_secs(5))
            .await
            .expect_err("upstream error surfaces");
        let expected = status[..3].parse::<u16>().expect("status prefix parses");
        match err {
            CoreError::Http { status: got, .. } => assert_eq!(got, expected),
            other => panic!("expected Http error, got {other:?}"),
        }
        assert_eq!(err.public_status_code(), Some(expected));
    }
}

#[tokio::test]
async fn ocr_bounds_oversized_error_body() {
    let base = respond_once("500 Internal Server Error", "x".repeat(6000)).await;
    let err = run_mistral_ocr(base, Duration::from_secs(5))
        .await
        .expect_err("oversized error surfaces");
    match err {
        CoreError::Http { body, .. } => {
            assert!(body.ends_with("... (truncated)"));
            assert!(
                body.chars().count() < 300,
                "body not bounded: {} chars",
                body.chars().count()
            );
        }
        other => panic!("expected Http error, got {other:?}"),
    }
}

#[tokio::test]
async fn ocr_rejects_invalid_json_success_body() {
    let base = respond_once("200 OK", "not json".to_string()).await;
    let err = run_mistral_ocr(base, Duration::from_secs(5))
        .await
        .expect_err("invalid JSON surfaces");
    assert!(matches!(err, CoreError::InvalidResponse(_)));
    assert_eq!(err.public_status_code(), Some(500));
}

#[tokio::test]
async fn ocr_rejects_empty_success_body() {
    let base = respond_once("200 OK", "   ".to_string()).await;
    let err = run_mistral_ocr(base, Duration::from_secs(5))
        .await
        .expect_err("empty success surfaces");
    match err {
        CoreError::InvalidResponse(message) => assert!(message.contains("empty")),
        other => panic!("expected InvalidResponse, got {other:?}"),
    }
}

#[tokio::test]
async fn ocr_classifies_per_request_timeout() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("test listener binds");
    let addr = listener.local_addr().expect("listener has local addr");
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.expect("accepts one request");
        let _ = read_http_headers(&mut socket).await;
        tokio::time::sleep(Duration::from_secs(3)).await;
        let _ = socket.write_all(b"HTTP/1.1 200 OK\r\n\r\n").await;
    });
    let err = run_mistral_ocr(format!("http://{addr}"), Duration::from_millis(200))
        .await
        .expect_err("timeout surfaces");
    assert_eq!(err, CoreError::Timeout);
    assert_eq!(err.public_status_code(), Some(408));
}
